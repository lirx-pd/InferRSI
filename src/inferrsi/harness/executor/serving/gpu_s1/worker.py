"""Parse one frozen GPU deployment and prepare CPU-only step costs."""

from __future__ import annotations

import time
from pathlib import Path

from ..hardware import launch_parallelism
from .contracts import (
    CalibrationProfile,
    DeploymentSpec,
    StepSpec,
    is_positive_finite,
    normalize_dtype,
)
from .specs import get_hardware_spec
from .step_oracle import StepCostOracle

GPU_RUNTIMES = {"vllm", "vllm_cuda", "vllm-cuda", "cuda", "gpu"}
_QUANT = {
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


def configured_sku(conditions):
    config = conditions.get("effective_config", {})
    profile = config.get("hardware_profile", {})
    for source in (config, profile, conditions, conditions.get("topology")):
        if isinstance(source, dict):
            for key in ("gpu_sku", "sku", "soc", "gpu"):
                if source.get(key):
                    return source[key]
    return None


def _launch_options(profile):
    args = profile.get("serve_args", [])
    options = launch_parallelism(args)
    argv = iter(args)
    for arg in argv:
        flag, sep, value = arg.partition("=")
        key = flag.removeprefix("--").replace("-", "_")
        if key in ("enforce_eager", "no_enforce_eager"):
            options["enforce_eager"] = key == "enforce_eager"
        elif key in (
            "gpu_memory_utilization",
            "block_size",
            "quantization",
            "kv_cache_dtype",
        ):
            value = value if sep else next(argv, "")
            if key == "block_size":
                value = int(value)
            options[key] = value
    return options


def _model_key(name):
    key = name.rsplit("/", 1)[-1].strip().casefold()
    for suffix in _QUANT:
        if key.endswith("-" + suffix):
            return key[: -len(suffix) - 1]
    return key


def parse_deployment(identity, *, phase="prefill", custom_hw_path=None):
    """A PD plan has two independent parallel groups. Never infer TP from total devices."""
    conditions = identity.get("conditions", identity)
    runtime = conditions.get("runtime", "vllm_cuda" if conditions is identity else "").casefold()
    if runtime not in GPU_RUNTIMES:
        raise ValueError("Unsupported GPU runtime")
    config = conditions.get("effective_config", {} if conditions is not identity else identity)
    profile = config.get("hardware_profile", {})
    model, sku = identity["model"], identity["sku"]
    if not model.strip() or not sku.strip() or sku.casefold().startswith("ascend"):
        raise ValueError("Invalid GPU model or SKU")
    if _model_key(model) != _model_key(profile.get("model", conditions.get("model", model))):
        raise ValueError("Model mismatch")
    expected_sku = configured_sku(conditions)
    if expected_sku and expected_sku != sku:
        actual = get_hardware_spec(sku, custom_path=custom_hw_path)
        if actual.sku != get_hardware_spec(expected_sku, custom_path=custom_hw_path).sku:
            raise ValueError("SKU mismatch")
    pd = "prefill" in profile or "decode" in profile
    if pd:
        if phase not in ("prefill", "decode"):
            raise ValueError("Mixed PD steps require a single role")
        if profile["devices"] != profile["prefill"]["devices"] + profile["decode"]["devices"]:
            raise ValueError("PD device count mismatch")
        profile = profile[phase]
    launch = _launch_options(profile)
    config = {**launch, **config}
    parallel = profile.get("parallelism", {})
    sizes = {}
    for k, name in (("tp", "tensor"), ("pp", "pipeline"), ("dp", "data")):
        setting = name + "_parallel_size"
        val = parallel.get(k, config.get(setting, identity.get(k, 1)))
        if (
            type(val) is not int
            or val < 1
            or config.get(setting, val) != val
            or launch.get(setting, val) != val
        ):
            raise ValueError("Invalid parallelism")
        if type(identity.get(k, val)) is not int or (
            (not pd or phase == "prefill") and identity.get(k, val) != val
        ):
            raise ValueError("Parallelism mismatch")
        sizes[k] = val
    expert = parallel.get("expert_parallel", config.get("enable_expert_parallel"))
    ep = expert
    if type(expert) is bool:
        ep = sizes["tp"] * sizes["dp"] if expert else 1
    default_ep = 1 if pd else identity.get("ep", 1)
    sizes["ep"] = parallel.get("ep", default_ep if ep is None else ep)
    if (
        type(sizes["ep"]) is not int
        or type(identity.get("ep", 1)) is not int
        or sizes["ep"] < 1
        or (ep is not None and sizes["ep"] != ep)
        or config.get("enable_expert_parallel", expert) != expert
        or launch.get("enable_expert_parallel", expert) != expert
        or ((not pd or phase == "prefill") and identity.get("ep", sizes["ep"]) != sizes["ep"])
    ):
        raise ValueError("Invalid expert parallelism")
    expected = sizes["tp"] * sizes["pp"] * sizes["dp"]
    if (
        type(profile.get("devices", expected)) is not int
        or profile.get("devices", expected) != expected
    ):
        raise ValueError("Hardware profile device count mismatch")

    precision = normalize_dtype(conditions.get("precision", "bf16"), "bf16")
    quant = normalize_dtype(config.get("quantization"), "none")
    if precision in _QUANT:
        if quant not in ("none", precision):
            raise ValueError("Conflicting precision and quantization")
        precision, quant = "bf16", precision
    if quant == precision:
        quant = "none"
    if precision not in ("bf16", "fp16", "fp32") or quant not in _QUANT | {"none"}:
        raise ValueError("Unsupported GPU precision or quantization")
    c8 = quant in ("w4a8c8", "w8a8c8")
    kv = normalize_dtype(config.get("kv_cache_dtype") or None, "int8" if c8 else "auto")
    if kv not in ("auto", "fp16", "bf16", "fp32", "fp8", "int8") or (c8 and kv != "int8"):
        raise ValueError("Unsupported KV dtype")
    eager, graph = config.get("enforce_eager", False), config.get("cuda_graph", True)
    captures = config.get("cudagraph_capture_sizes", DeploymentSpec.cudagraph_capture_sizes)
    block = config.get("block_size", 16)
    util = float(config.get("gpu_memory_utilization", 0.90))
    if (
        type(eager) is not bool
        or type(graph) is not bool
        or not 0 < util <= 1
        or type(block) is not int
        or block < 1
        or not all(type(n) is int and n > 0 for n in captures)
    ):
        raise ValueError("Invalid GPU launch settings")
    return DeploymentSpec(
        model=model,
        sku=sku,
        **sizes,
        precision=precision,
        quantization=quant,
        kv_cache_dtype=kv,
        cuda_graph=graph and not eager,
        cudagraph_capture_sizes=tuple(captures),
        block_size=block,
        gpu_memory_utilization=util,
        runtime=runtime.replace("-", "_"),
        framework_version=str(config.get("vllm_version", "any")),
    )


def is_pd(identity):
    return "prefill" in identity["conditions"]["effective_config"].get("hardware_profile", {})


def predict_job(case):
    start = time.process_time()
    identity = case["identity"]
    hw = Path(case["custom_hw_path"]) if case.get("custom_hw_path") else None
    cache = Path(case["physics_cache_path"]) if case.get("physics_cache_path") else None
    rows = []
    oracles = {}
    for raw in case["steps"]:
        step = StepSpec.from_dict(raw)
        if step.phase not in oracles:
            dep = parse_deployment(identity, phase=step.phase, custom_hw_path=hw)
            oracle = StepCostOracle(
                dep,
                calibration=CalibrationProfile.from_dict(case.get("calibration") or {}),
                custom_hw_path=hw,
                hf_config_path=Path(case["hf_config_path"]) if case.get("hf_config_path") else None,
                cache_path=cache,
            )
            if dep.sku != "generic" and oracle.kv_capacity_blocks() <= 0:
                raise ValueError("vram_oom_cliff")
            oracles[step.phase] = oracle
        oracle = oracles[step.phase]
        row = oracle.predict_step(step).to_inferrsi_row()
        if not is_positive_finite(row["ms"]):
            raise ValueError("Invalid GPU step latency")
        rows.append(row)
        if time.monotonic() >= case.get("deadline", float("inf")):
            raise TimeoutError("GPU preparation budget exhausted")
    return {"table": rows, "cpu_seconds": time.process_time() - start}
