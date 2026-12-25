"""Isolated CPU-only GPU S1 step worker invoked via ``python -I -B worker.py job.json result.json``.

Pure Python standard library only. Mirrors ``_mindie_sim.py`` so InferRSI can run
step-table generation inside a bounded, device-free child process without importing
vLLM, PyTorch, or top-level InferRSI packages.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _PARENT = str(Path(__file__).resolve().parent.parent)
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from gpu_s1.anchor_calibrator import load_calibration
    from gpu_s1.contracts import (
        CalibrationProfile,
        DeploymentSpec,
        OpDeltaOverlay,
        StepSpec,
        is_positive_finite,
        normalize_dtype,
    )
    from gpu_s1.step_oracle import StepCostOracle
else:
    from .anchor_calibrator import load_calibration
    from .contracts import (
        CalibrationProfile,
        DeploymentSpec,
        OpDeltaOverlay,
        StepSpec,
        is_positive_finite,
        normalize_dtype,
    )
    from .step_oracle import StepCostOracle

_ALLOWED_GPU_RUNTIMES = frozenset({"vllm", "vllm_cuda", "vllm-cuda", "cuda", "gpu"})
_FLOATS = frozenset({"bf16", "fp16", "fp32"})
_QUANT_METHODS = frozenset(
    {
        "fp8",
        "w8a8",
        "w8a8_dynamic",
        "w8a8_static",
        "w4a8",
        "w4a8_dynamic",
        "w4a8c8",
        "w8a8c8",
        "w4a16",
        "awq",
        "gptq",
        "nvfp4",
        "int8",
        "int4",
    }
)
_C8_RECIPES = frozenset({"w4a8c8", "w8a8c8"})
_KV_DTYPES = frozenset({"auto", "bf16", "fp16", "fp32", "fp8", "int8"})
_QUANT_MODEL_SUFFIXES = (
    "-w4a8c8",
    "-w8a8c8",
    "-w4a8_dynamic",
    "-w8a8_dynamic",
    "-w8a8_static",
    "-w4a8",
    "-w8a8",
    "-w4a16",
    "-nvfp4",
    "-fp8",
    "-awq",
    "-gptq",
)


def _canonical_sku_token(sku: str) -> str:
    cleaned = re.sub(r"^(nvidia|geforce|tesla|rtx[\s_-]*pro)\b[\s_-]*", "", sku.strip().casefold())
    return re.sub(r"[\s_-]+", "", cleaned)


def _strip_model_name(name: str, recipe: str | None = None) -> str:
    base = name.rsplit("/", 1)[-1].strip().casefold()
    if recipe and recipe not in ("none", "") and base.endswith("-" + recipe):
        base = base[: -(len(recipe) + 1)]
    for suffix in _QUANT_MODEL_SUFFIXES:
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base


def _require_pos_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def parse_deployment(identity: dict[str, Any]) -> DeploymentSpec:
    """Validate and parse an InferRSI GPU ``identity`` mapping into ``DeploymentSpec``."""
    if not isinstance(identity, dict):
        raise ValueError("identity must be a mapping")

    raw_model = identity.get("model")
    raw_sku = identity.get("sku")
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise ValueError("identity.model must be a non-empty string")
    if not isinstance(raw_sku, str) or not raw_sku.strip():
        raise ValueError("identity.sku must be a non-empty string")
    if raw_sku.strip().casefold().startswith("ascend"):
        raise ValueError(f"Unsupported non-GPU SKU for GPU S1 estimator: {raw_sku!r}")

    conditions = identity.get("conditions")
    if conditions is None:
        runtime = str(identity.get("runtime", "vllm_cuda")).strip().casefold()
        if runtime not in _ALLOWED_GPU_RUNTIMES:
            raise ValueError(f"Unsupported GPU runtime: {runtime!r}")
        precision = normalize_dtype(identity.get("precision", "bf16"), "bf16")
        if precision not in _FLOATS:
            raise ValueError(f"Unsupported precision: {precision!r}")
        raw_quant = identity.get("quantization", "none")
        quantization = normalize_dtype(raw_quant, "none") if raw_quant is not None else "none"
        if quantization == precision:
            quantization = "none"
        if quantization != "none" and quantization not in _QUANT_METHODS:
            raise ValueError(f"Unsupported quantization: {raw_quant!r}")
        raw_kv = identity.get("kv_cache_dtype", "auto")
        kv_dtype = (
            "int8"
            if (raw_kv in (None, "", "auto") and quantization in _C8_RECIPES)
            else ("auto" if raw_kv in (None, "", "auto") else normalize_dtype(str(raw_kv), precision))
        )
        if kv_dtype not in _KV_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype: {raw_kv!r}")
        if quantization in _C8_RECIPES and kv_dtype != "int8":
            raise ValueError(f"Quantization {quantization!r} requires int8 kv_cache_dtype")
        return DeploymentSpec(
            model=raw_model.strip(),
            sku=raw_sku.strip(),
            tp=_require_pos_int(identity.get("tp", 1), "tp"),
            pp=_require_pos_int(identity.get("pp", 1), "pp"),
            dp=_require_pos_int(identity.get("dp", 1), "dp"),
            ep=_require_pos_int(identity.get("ep", 1), "ep"),
            precision=precision,
            quantization=quantization,
            kv_cache_dtype=kv_dtype,
            cuda_graph=bool(identity.get("cuda_graph", True)),
            block_size=_require_pos_int(identity.get("block_size", 16), "block_size"),
            gpu_memory_utilization=float(identity.get("gpu_memory_utilization", 0.90)),
            runtime="vllm_cuda" if runtime == "vllm-cuda" else runtime,
        )

    if not isinstance(conditions, dict):
        raise ValueError("identity.conditions must be a mapping")
    runtime = str(conditions.get("runtime", "")).strip().casefold()
    if runtime not in _ALLOWED_GPU_RUNTIMES:
        raise ValueError(f"Unsupported GPU runtime in conditions: {runtime!r}")
    config = conditions.get("effective_config")
    if not isinstance(config, dict):
        raise ValueError("conditions.effective_config must be a mapping")
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict):
        raise ValueError("effective_config.hardware_profile must be a mapping")
    parallel = profile.get("parallelism", {})
    if not isinstance(parallel, dict):
        raise ValueError("hardware_profile.parallelism must be a mapping")

    raw_prec = conditions.get("precision")
    if not isinstance(raw_prec, str) or not raw_prec.strip():
        raise ValueError("conditions.precision must be a non-empty string")
    prec_norm = normalize_dtype(raw_prec, "")
    raw_quant = config.get("quantization")
    quant_norm = (
        normalize_dtype(raw_quant, "none")
        if isinstance(raw_quant, str) and raw_quant.strip()
        else ("none" if raw_quant is None else "__invalid__")
    )
    if quant_norm == "__invalid__":
        raise ValueError(f"Invalid quantization value: {raw_quant!r}")

    if prec_norm in _QUANT_METHODS:
        if raw_quant is not None and quant_norm not in ("none", prec_norm):
            raise ValueError(f"Conflicting precision ({raw_prec!r}) and quantization ({raw_quant!r})")
        quantization = prec_norm
        precision = "bf16"
    elif prec_norm in _FLOATS:
        precision = prec_norm
        if quant_norm in ("none", precision):
            quantization = "none"
        elif quant_norm in _QUANT_METHODS:
            quantization = quant_norm
        else:
            raise ValueError(f"Unsupported quantization: {raw_quant!r}")
    else:
        raise ValueError(f"Unsupported precision: {raw_prec!r}")

    raw_kv = config.get("kv_cache_dtype")
    if raw_kv is None or (isinstance(raw_kv, str) and raw_kv.strip().casefold() in ("", "auto")):
        kv_cache_dtype = "int8" if quantization in _C8_RECIPES else "auto"
    elif isinstance(raw_kv, str):
        kv_cache_dtype = normalize_dtype(raw_kv, precision)
        if kv_cache_dtype not in _KV_DTYPES:
            raise ValueError(f"Unsupported kv_cache_dtype: {raw_kv!r}")
        if quantization in _C8_RECIPES and kv_cache_dtype != "int8":
            raise ValueError(f"Quantization {quantization!r} requires int8 kv_cache_dtype")
    else:
        raise ValueError(f"Invalid kv_cache_dtype: {raw_kv!r}")

    cond_model = profile.get("model", conditions.get("model"))
    if not isinstance(cond_model, str) or not cond_model.strip():
        raise ValueError("conditions.model must be a non-empty string")
    if _strip_model_name(raw_model, quantization) != _strip_model_name(cond_model, quantization):
        raise ValueError(f"Model mismatch between identity ({raw_model!r}) and conditions ({cond_model!r})")

    config_sku = (
        config.get("gpu_sku")
        or config.get("sku")
        or config.get("soc")
        or profile.get("sku")
        or profile.get("gpu")
    )
    if config_sku is not None:
        if not isinstance(config_sku, str) or not config_sku.strip():
            raise ValueError(f"Invalid GPU SKU in effective_config: {config_sku!r}")
        if config_sku.strip().casefold().startswith("ascend"):
            raise ValueError(f"Unsupported non-GPU SKU in effective_config: {config_sku!r}")
        if _canonical_sku_token(config_sku) != _canonical_sku_token(raw_sku):
            raise ValueError(f"GPU SKU mismatch between identity ({raw_sku!r}) and config ({config_sku!r})")

    id_tp = _require_pos_int(identity.get("tp", parallel.get("tp", 1)), "identity.tp")
    tp = _require_pos_int(parallel.get("tp", id_tp), "parallelism.tp")
    if tp != id_tp:
        raise ValueError(f"TP mismatch between identity ({id_tp}) and parallelism ({tp})")
    pp = _require_pos_int(parallel.get("pp", identity.get("pp", 1)), "parallelism.pp")
    dp = _require_pos_int(parallel.get("dp", identity.get("dp", 1)), "parallelism.dp")

    raw_ep = parallel.get("ep", identity.get("ep"))
    expert_parallel = parallel.get("expert_parallel", False)
    if raw_ep is not None:
        ep = _require_pos_int(raw_ep, "parallelism.ep")
    elif isinstance(expert_parallel, bool):
        ep = (tp * dp) if expert_parallel else 1
    elif type(expert_parallel) is int and expert_parallel >= 1:
        ep = expert_parallel
    else:
        raise ValueError(f"Invalid expert_parallel value: {expert_parallel!r}")

    for name, val in (("pp", pp), ("dp", dp), ("ep", ep)):
        if name in identity and identity[name] != val:
            raise ValueError(f"{name.upper()} mismatch between identity ({identity[name]}) and parallelism ({val})")

    expected_devices = tp * pp * dp
    if "devices" in profile:
        devices = _require_pos_int(profile["devices"], "hardware_profile.devices")
        if devices != expected_devices:
            raise ValueError(f"hardware_profile.devices ({devices}) != tp*pp*dp ({expected_devices})")

    enforce_eager = config.get("enforce_eager", False)
    if not isinstance(enforce_eager, bool):
        raise ValueError(f"enforce_eager must be bool, got {enforce_eager!r}")
    cuda_graph_cfg = config.get("cuda_graph", not enforce_eager)
    if not isinstance(cuda_graph_cfg, bool):
        raise ValueError(f"cuda_graph must be bool, got {cuda_graph_cfg!r}")
    cuda_graph = cuda_graph_cfg and not enforce_eager

    raw_capture_sizes = config.get("cudagraph_capture_sizes")
    if raw_capture_sizes is not None:
        if not isinstance(raw_capture_sizes, list) or not all(type(x) is int and x > 0 for x in raw_capture_sizes):
            raise ValueError("cudagraph_capture_sizes must be a list of positive ints")
        capture_sizes = tuple(raw_capture_sizes)
    else:
        capture_sizes = DeploymentSpec.cudagraph_capture_sizes

    block_size = _require_pos_int(config.get("block_size", 16), "block_size")
    gpu_mem_util = float(config.get("gpu_memory_utilization", 0.90))
    if not is_positive_finite(gpu_mem_util) or gpu_mem_util > 1.0:
        raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {gpu_mem_util!r}")

    return DeploymentSpec(
        model=raw_model.strip(),
        sku=raw_sku.strip(),
        tp=tp,
        pp=pp,
        dp=dp,
        ep=ep,
        precision=precision,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        cuda_graph=cuda_graph,
        cudagraph_capture_sizes=capture_sizes,
        block_size=block_size,
        gpu_memory_utilization=gpu_mem_util,
        runtime="vllm_cuda" if runtime == "vllm-cuda" else runtime,
        framework_version=str(config.get("vllm_version", "any")),
    )


def compatible(conditions: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Boolean deployment compatibility check mirroring ``_mindie_sim.compatible``."""
    try:
        parse_deployment(dict(identity, conditions=conditions))
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _load_calibration(raw: Any) -> CalibrationProfile | None:
    if raw is None:
        return None
    if isinstance(raw, CalibrationProfile):
        return raw
    if isinstance(raw, dict):
        return CalibrationProfile.from_dict(raw)
    if isinstance(raw, (str, Path)):
        return load_calibration(Path(raw))
    raise ValueError(f"Unsupported calibration type: {type(raw).__name__}")


def _load_overlay(raw: Any) -> OpDeltaOverlay | None:
    if raw is None:
        return None
    if isinstance(raw, OpDeltaOverlay):
        return raw
    if isinstance(raw, dict):
        return OpDeltaOverlay.from_dict(raw)
    raise ValueError(f"Unsupported overlay type: {type(raw).__name__}")


def predict_job(case: dict[str, Any]) -> dict[str, Any]:
    """Execute one isolated GPU S1 step-table job and return ``{"table", "cpu_seconds"}``."""
    started = time.process_time()
    identity = case["identity"]
    raw_steps = case.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("Job payload requires a non-empty 'steps' list")

    deployment = parse_deployment(identity)
    steps = [StepSpec.from_dict(s) for s in raw_steps]
    calibration = _load_calibration(case.get("calibration"))
    overlay = _load_overlay(case.get("overlay"))
    custom_hw_path = Path(case["custom_hw_path"]) if case.get("custom_hw_path") else None
    hf_config_path = Path(case["hf_config_path"]) if case.get("hf_config_path") else None

    oracle = StepCostOracle(
        deployment,
        calibration=calibration,
        custom_hw_path=custom_hw_path,
        hf_config_path=hf_config_path,
    )
    if oracle.kv_capacity_blocks() <= 0:
        raise ValueError("vram_oom_cliff")
    rows = oracle.predict_table(steps, overlay=overlay)
    table = [row.to_inferrsi_row() for row in rows]
    for row in table:
        if not is_positive_finite(row["ms"]):
            raise ValueError(f"Non-positive or non-finite predicted latency: {row!r}")
    return {"table": table, "cpu_seconds": max(0.0, time.process_time() - started)}


if __name__ == "__main__":
    job_file, out_file = map(Path, sys.argv[1:3])
    result = predict_job(json.loads(job_file.read_bytes()))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
