"""Task-private, adaptive CPU-only GPU S1 screening and closed-loop online calibration.

Mirrors ``_mindie.py``'s advisory isolation and cleanup boundaries while extending
the lifecycle to:
1. Start from the repository's generic base GPU S1 physics model (zero hardcoded
   device-specific calibration files).
2. Auto-calibrate the base physics model from baseline measurements (and optional
   baseline Kineto hotspot shares) when the baseline attempt completes.
3. Produce code-aware per-round predictions (C1 config, C2 sandboxed scheduler,
   C3 AST graph diff, C4 kernel artifact audit) through the 4-layer
   ``AdaptiveS1Engine``.
4. Feed every measured S3/S4 candidate outcome and parent promotion back into
   ``.private/gpu_s1/adaptive/<scope>.json`` so S1 becomes progressively more
   accurate throughout an RSI campaign.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from bisect import insort
from contextlib import suppress
from pathlib import Path
from statistics import median
from typing import Any

from ...records import service_io as io
from ...records.atomic_json import atomic_write_json, durable_write_json
from .gpu_s1 import worker as _gpu_worker
from .gpu_s1.adaptive import AdaptiveS1Engine
from .gpu_s1.anchor_calibrator import extract_anchors_from_metrics, extract_kineto_hotspots
from .gpu_s1.contracts import (
    AnchorSample,
    CalibrationProfile,
    OpDeltaOverlay,
    StepSpec,
    is_finite_number,
    is_positive_finite,
)
from .gpu_s1.graph_diff import diff_graph_sources
from .gpu_s1.pipeline import S1Estimator
from .gpu_s1.specs import get_hardware_spec, get_model_spec
from .gpu_s1.step_oracle import StepCostOracle

_MAX_DIFF_FILES = 4
_MAX_SOURCE_BYTES = 65536
_DEFAULT_AUTO_STEPS: tuple[dict[str, Any], ...] = (
    {"phase": "prefill", "lengths": [512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512, 512, 512], "prefix": 0},
)
_GPU_RUNTIMES = frozenset({"vllm", "vllm_cuda", "vllm-cuda", "cuda", "gpu"})


def _extract_sku_from_conditions(conditions: dict[str, Any]) -> str | None:
    config = conditions.get("effective_config")
    config = config if isinstance(config, dict) else {}
    profile = config.get("hardware_profile")
    profile = profile if isinstance(profile, dict) else {}
    topo = conditions.get("topology")
    topo = topo if isinstance(topo, dict) else {}
    for candidate in (
        config.get("gpu_sku"),
        config.get("sku"),
        config.get("soc"),
        profile.get("gpu_sku"),
        profile.get("sku"),
        profile.get("gpu"),
        conditions.get("gpu_sku"),
        conditions.get("sku"),
        topo.get("gpu_sku"),
        topo.get("sku"),
        topo.get("gpu"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _extract_parallelism(conditions: dict[str, Any]) -> dict[str, int]:
    config = conditions.get("effective_config")
    config = config if isinstance(config, dict) else {}
    profile = config.get("hardware_profile")
    profile = profile if isinstance(profile, dict) else {}
    topo = conditions.get("topology")
    topo = topo if isinstance(topo, dict) else {}
    parallel = profile.get("parallelism") or topo.get("parallelism") or {}
    if not isinstance(parallel, dict):
        parallel = {}
    tp = parallel.get("tp", config.get("tensor_parallel_size", 1))
    pp = parallel.get("pp", config.get("pipeline_parallel_size", 1))
    dp = parallel.get("dp", 1)
    raw_ep = parallel.get("ep")
    ep_flag = parallel.get("expert_parallel", False)
    if type(raw_ep) is int and raw_ep >= 1:
        ep = raw_ep
    elif ep_flag is True:
        ep = int(tp) * int(dp)
    elif type(ep_flag) is int and ep_flag >= 1:
        ep = ep_flag
    else:
        ep = 1
    out: dict[str, int] = {}
    for name, val in (("tp", tp), ("pp", pp), ("dp", dp), ("ep", ep)):
        out[name] = val if type(val) is int and val >= 1 else 1
    return out


def resolve_policy(
    settings: dict[str, Any] | None,
    *,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve an active GPU S1 policy automatically from ``evaluation_settings``.

    Requires zero manual ``prepare.py`` invocation for standard GPU/CUDA vLLM
    campaigns: derives identity, default representative steps, and generic base
    model directly from ``settings["conditions"]`` and auto-calibrates on baseline.

    Explicitly disabled when ``settings["gpu_screening"]`` sets ``{"enabled": False}``.
    Silently inactive (returns ``None``) on non-GPU / Ascend tasks or unresolvable
    models unless ``gpu_screening`` was explicitly provided.
    """
    if not isinstance(settings, dict):
        return None
    raw = settings.get("gpu_screening")
    if isinstance(raw, dict) and raw.get("enabled") is False:
        return None
    if raw is None and "mindie_screening" in settings:
        return None

    conditions = settings.get("conditions")
    if not isinstance(conditions, dict):
        return None
    runtime = str(conditions.get("runtime", "")).strip().casefold()
    if raw is None and runtime not in _GPU_RUNTIMES:
        return None

    override = raw if isinstance(raw, dict) else {}
    protocol_id = settings.get("protocol_id")
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        return None

    # If a full prepared policy with identity already exists, normalize defaults cleanly.
    if isinstance(override.get("identity"), dict):
        policy = dict(override)
        policy.setdefault("steps", list(policy.get("table") or _DEFAULT_AUTO_STEPS))
        policy.setdefault("table", [])
        policy.setdefault("calibration", CalibrationProfile().to_dict())
        policy.setdefault("calibrate_on_baseline", True)
        policy.setdefault("skip_hot_switch", False)
        policy.setdefault("reuse", max(1, int((plan or {}).get("round_limit", 10))))
        policy.setdefault("history", {})
        policy.setdefault("noise", 0.03)
        policy.setdefault("preparation_seconds", 0.0)
        return policy

    # Auto-resolve identity directly from frozen service conditions (zero manual prep)
    config = conditions.get("effective_config")
    config = config if isinstance(config, dict) else {}
    profile = config.get("hardware_profile")
    profile = profile if isinstance(profile, dict) else {}

    sku = override.get("sku") or _extract_sku_from_conditions(conditions)
    model = override.get("model") or profile.get("model") or conditions.get("model")
    if not isinstance(sku, str) or not sku.strip() or sku.strip().casefold().startswith("ascend"):
        return None
    if not isinstance(model, str) or not model.strip():
        return None

    par = _extract_parallelism(conditions)
    identity: dict[str, Any] = {
        "model": model.strip(),
        "sku": sku.strip(),
        "tp": int(override.get("tp", par["tp"])),
        "pp": int(override.get("pp", par["pp"])),
        "dp": int(override.get("dp", par["dp"])),
        "ep": int(override.get("ep", par["ep"])),
        "schema": 2,
        "conditions": conditions,
        "protocol_id": protocol_id,
        "version": "inferrsi-gpu-s1/auto",
    }

    # Verify deployment, hardware SKU, and model geometry resolve cleanly on CPU
    hw_path = Path(override["custom_hw_path"]) if override.get("custom_hw_path") else None
    hf_path = Path(override["hf_config_path"]) if override.get("hf_config_path") else None
    try:
        dep = _gpu_worker.parse_deployment(identity)
        get_hardware_spec(dep.sku, custom_path=hw_path)
        get_model_spec(dep.model, hf_config_path=hf_path)
    except (OSError, ValueError, KeyError, TypeError):
        return None

    steps = list(override.get("steps") or _DEFAULT_AUTO_STEPS)
    policy = {
        **override,
        "identity": identity,
        "steps": steps,
        "table": list(override.get("table") or []),
        "calibration": override.get("calibration") or CalibrationProfile().to_dict(),
        "calibrate_on_baseline": bool(override.get("calibrate_on_baseline", True)),
        "skip_hot_switch": bool(override.get("skip_hot_switch", False)),
        "reuse": int(override.get("reuse", max(1, int((plan or {}).get("round_limit", 10))))),
        "history": dict(override.get("history") or {}),
        "noise": float(override.get("noise", 0.03)),
        "preparation_seconds": float(override.get("preparation_seconds", 0.0)),
        "auto_resolved": True,
    }
    return policy


def is_active(settings: dict[str, Any] | None, *, plan: dict[str, Any] | None = None) -> bool:
    """Return True when GPU S1 screening applies to this campaign (auto or explicit)."""
    return resolve_policy(settings, plan=plan) is not None


def _path(root: Path, attempt: dict[str, Any], name: str) -> Path:
    return io.safe_path(root, f".private/gpu_s1/{attempt['attempt_id']}/{name}.json")


def _write(root: Path, attempt: dict[str, Any], name: str, data: dict[str, Any], *, started: float | None = None) -> None:
    path = _path(root, attempt, name)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(path, {"attempt_id": attempt["attempt_id"], **data}, exclusive=True)
    if started is not None:
        atomic_write_json(path.with_suffix(".time.json"), {"seconds": time.monotonic() - started})


def _scope_dict(pending: dict[str, Any]) -> dict[str, Any]:
    return {k: pending.get(k) for k in ("stage_id", "protocol_id", "conditions")}


def _scope_digest(scope: dict[str, Any]) -> str:
    payload = json.dumps(scope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _adaptive_path(root: Path, pending: dict[str, Any]) -> Path:
    return io.safe_path(root, f".private/gpu_s1/adaptive/{_scope_digest(_scope_dict(pending))}.json")


def startup(root: Path, box: bool) -> str:
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if (
            session_zygote_cleanup_pending(root)
            and not session_zygote_cleanup_pending(root, allow_active=True)
        ):
            return "warm"
    return "cold"


def _series(root: Path, pending: dict[str, Any]) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    path = io.safe_path(root, ".private/gpu_s1/history.json")
    groups = io.read(path)["groups"] if path.exists() else []
    scope = _scope_dict(pending)
    for group in groups:
        if group["scope"] == scope:
            return path, groups, group
    group: dict[str, Any] = dict(scope=scope, cold=[], warm=[], steady=[], attempts=[])
    groups.append(group)
    return path, groups, group


def _load_or_create_engine(root: Path, pending: dict[str, Any], policy: dict[str, Any]) -> AdaptiveS1Engine:
    state_path = _adaptive_path(root, pending)
    if state_path.is_file():
        return AdaptiveS1Engine.load(state_path)
    base_cal = (
        CalibrationProfile.from_dict(policy["calibration"])
        if isinstance(policy.get("calibration"), dict)
        else CalibrationProfile()
    )
    adaptive_cfg = policy.get("adaptive") if isinstance(policy.get("adaptive"), dict) else {}
    return AdaptiveS1Engine(
        base_calibration=base_cal,
        noise=float(policy.get("noise", 0.03)),
        aci_alpha=float(adaptive_cfg.get("aci_alpha", 0.05)),
        aci_step=float(adaptive_cfg.get("aci_step", 0.015)),
        lcb_z=float(adaptive_cfg.get("lcb_z", 1.0)),
        audit_rate=float(adaptive_cfg.get("audit_rate", 0.08)),
        recency_decay=float(adaptive_cfg.get("recency_decay", 0.94)),
        lineage_decay=float(adaptive_cfg.get("lineage_decay", 0.85)),
        epoch_decay=float(adaptive_cfg.get("epoch_decay", 0.80)),
    )


def _save_engine(root: Path, pending: dict[str, Any], engine: AdaptiveS1Engine) -> None:
    state_path = _adaptive_path(root, pending)
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_write_json(state_path, engine.to_dict())


def _resolve_paths_from_policy(policy: dict[str, Any]) -> tuple[Path | None, Path | None]:
    hw = Path(policy["custom_hw_path"]) if policy.get("custom_hw_path") else None
    hf = Path(policy["hf_config_path"]) if policy.get("hf_config_path") else None
    return hw, hf


def _policy_steps(policy: dict[str, Any]) -> list[StepSpec]:
    raw = policy.get("steps") or policy.get("table") or []
    steps: list[StepSpec] = []
    for item in raw:
        if isinstance(item, dict) and "phase" in item:
            with suppress(ValueError, KeyError, TypeError):
                steps.append(StepSpec.from_dict(item))
    if not steps and isinstance(policy.get("window"), dict):
        win = policy["window"]
        phase = win.get("phase")
        prefix = int(win.get("prefix", 0))
        reqs = win.get("requests") or []
        seen: set[tuple[int, ...]] = set()
        for batch in win.get("parent_batches", []):
            lengths = tuple(int(reqs[i]["length"]) for i in batch if 0 <= i < len(reqs))
            if lengths and lengths not in seen:
                seen.add(lengths)
                steps.append(StepSpec(phase=phase, lengths=lengths, prefix=prefix))
        for req in reqs:
            lengths = (int(req["length"]),)
            if lengths not in seen:
                seen.add(lengths)
                steps.append(StepSpec(phase=phase, lengths=lengths, prefix=prefix))
    return steps


def _extract_kineto_from_record(root: Path, record: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(record, dict):
        return None
    profile = record.get("profile")
    if not isinstance(profile, dict):
        return None
    for key in ("kineto_summary", "summary", "kineto"):
        cand = profile.get(key)
        if isinstance(cand, dict):
            shares = extract_kineto_hotspots(cand)
            if any(v > 0.0 for v in shares.values()):
                return shares
    for path_key in ("summary_path", "kineto_summary_path", "path"):
        rel = profile.get(path_key)
        if isinstance(rel, str) and rel.strip():
            with suppress(OSError, ValueError):
                p = Path(rel) if Path(rel).is_absolute() else io.safe_path(root, rel)
                if p.is_file():
                    data = json.loads(p.read_bytes())
                    shares = extract_kineto_hotspots(data)
                    if any(v > 0.0 for v in shares.values()):
                        return shares
    return None


def _extract_anchors_from_record(
    record: dict[str, Any] | None,
    policy: dict[str, Any],
    settings: dict[str, Any],
) -> list[AnchorSample]:
    """Extract empirical step anchors from InferRSI service measurements."""
    if not isinstance(record, dict):
        return []
    measurements = record.get("measurements")
    if not isinstance(measurements, dict):
        return []

    anchors: list[AnchorSample] = []

    # 1. Explicit step anchors emitted by the benchmark/measure script
    for key in ("step_anchors", "anchors"):
        raw = measurements.get(key)
        if isinstance(raw, list) and raw:
            for item in raw:
                if isinstance(item, dict) and "step" in item:
                    with suppress(ValueError, KeyError, TypeError):
                        anchors.append(AnchorSample.from_dict(item))
            if not anchors:
                anchors.extend(extract_anchors_from_metrics(raw))
            if anchors:
                return anchors

    # 2. S4 bucket E2E latencies paired with configured bucket_steps
    bucket_steps = policy.get("bucket_steps")
    s4_e2e = measurements.get("s4_e2e_ms")
    if isinstance(bucket_steps, dict) and isinstance(s4_e2e, dict):
        for bucket, step_dict in bucket_steps.items():
            obs = s4_e2e.get(bucket)
            if is_positive_finite(obs) and isinstance(step_dict, dict):
                with suppress(ValueError, KeyError, TypeError):
                    anchors.append(
                        AnchorSample(
                            step=StepSpec.from_dict(step_dict),
                            observed_ms=float(obs),
                            source=f"s4_bucket:{bucket}",
                        )
                    )
        if anchors:
            return anchors

    # 3. TTFT / TPOT / named anchor metrics from measurements["values"]
    values = measurements.get("values")
    if not isinstance(values, dict) or not values:
        return []

    steps = _policy_steps(policy)
    prefill_step = next((s for s in steps if s.phase == "prefill"), None)
    decode_step = next((s for s in steps if s.phase == "decode"), None)

    obj_by_id = {
        obj["id"]: obj
        for obj in settings.get("objectives", [])
        if isinstance(obj, dict) and isinstance(obj.get("id"), str)
    }

    def _to_ms(metric_id: str, val: float) -> float | None:
        if not is_positive_finite(val):
            return None
        unit = str(obj_by_id.get(metric_id, {}).get("unit", "")).strip().casefold()
        if unit in ("s", "sec", "second", "seconds"):
            return float(val) * 1000.0
        if unit in ("us", "usec", "microsecond", "microseconds"):
            return float(val) / 1000.0
        if unit in ("ms", "msec", "millisecond", "milliseconds", ""):
            return float(val)
        return None

    # Explicit metric-to-step map in policy if supplied
    metric_steps = policy.get("metric_steps")
    if isinstance(metric_steps, dict):
        for metric_id, step_dict in metric_steps.items():
            if metric_id in values and isinstance(step_dict, dict):
                ms = _to_ms(metric_id, values[metric_id])
                if ms is not None:
                    with suppress(ValueError, KeyError, TypeError):
                        anchors.append(
                            AnchorSample(
                                step=StepSpec.from_dict(step_dict),
                                observed_ms=ms,
                                source=f"metric:{metric_id}",
                            )
                        )
        if anchors:
            return anchors

    # Standard TTFT / TPOT metric keys
    for key in ("ttft_ms", "ttft", "prefill_ms", "prefill_latency_ms"):
        if key in values and prefill_step is not None:
            ms = _to_ms(key, values[key])
            if ms is not None:
                anchors.append(AnchorSample(step=prefill_step, observed_ms=ms, source=f"baseline:{key}"))
                break
    for key in ("tpot_ms", "tpot", "itl_ms", "decode_ms", "decode_latency_ms"):
        if key in values and decode_step is not None:
            ms = _to_ms(key, values[key])
            if ms is not None:
                anchors.append(AnchorSample(step=decode_step, observed_ms=ms, source=f"baseline:{key}"))
                break
    if anchors:
        return anchors

    # Fallback: single latency-like primary ranking objective paired with first representative step
    ranking = settings.get("ranking") or []
    if ranking and steps:
        primary_id = ranking[0]
        obj = obj_by_id.get(primary_id, {})
        if obj.get("direction") == "minimize" and primary_id in values:
            ms = _to_ms(primary_id, values[primary_id])
            if ms is not None:
                anchors.append(
                    AnchorSample(step=steps[0], observed_ms=ms, source=f"primary:{primary_id}")
                )
    return anchors


def _actual_relative_change(
    settings: dict[str, Any],
    candidate_measurements: dict[str, Any] | None,
    parent_measurements: dict[str, Any] | None,
) -> float | None:
    """Compute latency-convention relative change (negative = faster) from InferRSI measurements."""
    if not isinstance(candidate_measurements, dict) or not isinstance(parent_measurements, dict):
        return None
    cand_vals = candidate_measurements.get("values")
    parent_vals = parent_measurements.get("values")
    if not isinstance(cand_vals, dict) or not isinstance(parent_vals, dict):
        return None

    ranking = settings.get("ranking") or []
    obj_by_id = {
        obj["id"]: obj
        for obj in settings.get("objectives", [])
        if isinstance(obj, dict) and isinstance(obj.get("id"), str)
    }

    target_id: str | None = None
    direction = "minimize"
    if ranking and ranking[0] in cand_vals and ranking[0] in parent_vals:
        target_id = ranking[0]
        direction = str(obj_by_id.get(target_id, {}).get("direction", "minimize"))
    else:
        for key in ("step_ms", "latency_ms", "e2e_ms", "tpot_ms", "ttft_ms", "compute"):
            if key in cand_vals and key in parent_vals:
                target_id = key
                direction = "minimize"
                break

    if target_id is None:
        return None
    c_val = cand_vals.get(target_id)
    p_val = parent_vals.get(target_id)
    if not (is_positive_finite(c_val) and is_positive_finite(p_val)):
        return None

    if direction == "maximize":
        # Throughput / rate: higher is better -> equivalent latency ratio is parent / candidate
        change = float(p_val) / float(c_val) - 1.0
    else:
        change = float(c_val) / float(p_val) - 1.0
    return change if is_finite_number(change) else None


def _prepare_missing(
    root: Path,
    pending: dict[str, Any],
    policy: dict[str, Any],
    calibration: CalibrationProfile,
    seconds: float,
    deadline: float,
) -> dict[str, Any]:
    """Run one bounded CPU-only isolated worker after baseline calibration."""
    from ..launch_records import LaunchRecord
    from ..local_process import execute_command

    spec = policy["deferred"]
    started = time.monotonic()
    allowance = seconds * policy["reuse"] / 10 - policy["preparation_seconds"]
    limit = started + min(allowance, deadline - time.time()) - 0.05
    if limit - started <= spec["estimate_seconds"]:
        return {"unavailable": "insufficient_preparation_budget"}
    directory = _path(root, pending, "reference").parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    job = directory / "simulation.json"
    trial = directory / "simulation"
    steps = spec["steps"]
    if spec["estimate_seconds"]:
        steps = steps[: int((limit - started) / spec["estimate_seconds"])]
    job_payload: dict[str, Any] = {
        "identity": policy["identity"],
        "steps": steps,
        "calibration": calibration.to_dict(),
    }
    if policy.get("custom_hw_path"):
        job_payload["custom_hw_path"] = policy["custom_hw_path"]
    if policy.get("hf_config_path"):
        job_payload["hf_config_path"] = policy["hf_config_path"]
    atomic_write_json(job, job_payload)
    command = (spec["python"], "-I", "-B", _gpu_worker.__file__, str(job), "{result}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="")
    launch = LaunchRecord(directory / "launch-simulation.json", command, fingerprint=False)
    run = execute_command(
        command,
        directory,
        trial,
        limit,
        environment=env,
        include_cleanup=True,
        record_launch=lambda _: launch,
    )
    if run.get("cleanup_verified") is not True:
        return {"unavailable": "preparation_cleanup_unverified"}
    if run["status"] != "completed":
        return {"unavailable": "simulation_" + run["status"]}
    return io.read(trial / "result.json")


def record_full_run(
    root: Path,
    pending: dict[str, Any],
    mode: str,
    seconds: float,
    steady: float,
    *,
    policy: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> None:
    """Record full-run timing and perform initial baseline calibration on baseline completion."""
    if not (io.positive_number(steady) and steady <= seconds and mode in ("cold", "warm", "hot")):
        return
    path, groups, group = _series(root, pending)
    if pending["attempt_id"] in group["attempts"]:
        return

    reference: dict[str, Any] = {"startup": mode, "seconds": seconds, "steady": steady}
    if isinstance(record, dict) and isinstance(record.get("measurements"), dict):
        reference["values"] = record["measurements"].get("values", {})
    _write(root, pending, "reference", reference)

    if policy and "preparation_seconds" not in group:
        group["protocol_id"] = policy["identity"]["protocol_id"]
        group["preparation_seconds"] = policy["preparation_seconds"]
        group["cpu_seconds"] = policy.get("cpu_seconds", 0.0)

    # Initial baseline calibration of the generic base GPU S1 model (idempotent with calibrate_from_baseline)
    if (
        policy
        and pending.get("kind") == "baseline"
        and _gpu_worker.compatible(pending["conditions"], policy["identity"])
    ):
        engine = _load_or_create_engine(root, pending, policy)
        hw_path, hf_path = _resolve_paths_from_policy(policy)
        deployment = _gpu_worker.parse_deployment(policy["identity"])
        base_oracle = StepCostOracle(deployment, custom_hw_path=hw_path, hf_config_path=hf_path)
        anchors = _extract_anchors_from_record(record, policy, settings or {})
        hotspots = _extract_kineto_from_record(root, record)
        if policy.get("calibrate_on_baseline", True) and (anchors or hotspots):
            cal = engine.calibrate_baseline(
                base_oracle,
                anchors,
                baseline_attempt_id=pending["attempt_id"],
                kineto_hotspots=hotspots,
                auto_eager_floor=True,
            )
            group["baseline_calibration"] = {
                "attempt_id": str(pending["attempt_id"]),
                "kind": "baseline",
                "status": cal.status,
                "anchor_count": cal.anchor_count,
                "fit_mape": cal.fit_mape,
                "loo_mape": cal.loo_mape,
                "eager_baseline_floor_ms": cal.eager_baseline_floor_ms,
                "has_kineto_hotspots": bool(cal.hotspot_shares),
                "regime_epoch": engine.regime_epoch,
            }
        else:
            engine.calibrate_baseline(
                base_oracle,
                [],
                baseline_attempt_id=pending["attempt_id"],
                kineto_hotspots=hotspots,
            )
        _save_engine(root, pending, engine)

        if policy.get("deferred") and "prepared" not in group and deadline is not None:
            start = time.monotonic()
            try:
                prepared = _prepare_missing(
                    root, pending, policy, engine.live_calibration, seconds, deadline
                )
            except (OSError, ValueError):
                prepared = {"unavailable": "preparation_error"}
            group["preparation_seconds"] = group.get("preparation_seconds", 0.0) + (
                time.monotonic() - start
            )
            group["cpu_seconds"] = group.get("cpu_seconds", 0.0) + prepared.get("cpu_seconds", 0.0)
            group["prepared"] = prepared

    group["attempts"].append(pending["attempt_id"])
    if mode in ("cold", "warm"):
        insort(group[mode], seconds)
    insort(group["steady"], steady)
    durable_write_json(path, {"groups": groups})


def calibrate_from_baseline(
    root: Path,
    plan: dict[str, Any],
    record: dict[str, Any],
) -> dict[str, Any] | None:
    """Calibrate the generic GPU S1 base model directly inside ``session baseline`` / ``refresh``.

    Idempotent across crash/recovery replays: calibrates only once per settled ``PASS``
    baseline or reference refresh attempt and persists the live adaptive state under
    ``.private/gpu_s1/adaptive/<scope>.json``.
    """
    settings = plan.get("evaluation_settings", {})
    policy = resolve_policy(settings, plan=plan)
    if policy is None:
        return None
    if record.get("kind") not in ("baseline", "refresh"):
        return None
    if (record.get("assessment") or {}).get("verdict") != "PASS":
        return None

    with suppress(OSError, ValueError, KeyError, TypeError):
        conditions = record.get("conditions")
        if not isinstance(conditions, dict) or not _gpu_worker.compatible(conditions, policy["identity"]):
            return None

        path, groups, group = _series(root, record)
        attempt_id = str(record["attempt_id"])
        existing_cal = group.get("baseline_calibration")
        if isinstance(existing_cal, dict) and existing_cal.get("attempt_id") == attempt_id:
            return dict(existing_cal)

        execution = record.get("execution") if isinstance(record.get("execution"), dict) else record
        # For `refresh`, use the refreshed parent/baseline run execution when present.
        source_exec = execution
        if record.get("kind") == "refresh":
            runs = execution.get("runs")
            if isinstance(runs, list) and runs and isinstance(runs[-1], dict):
                source_exec = runs[-1]

        engine = _load_or_create_engine(root, record, policy)
        hw_path, hf_path = _resolve_paths_from_policy(policy)
        deployment = _gpu_worker.parse_deployment(policy["identity"])
        base_oracle = StepCostOracle(deployment, custom_hw_path=hw_path, hf_config_path=hf_path)

        anchors = _extract_anchors_from_record(source_exec, policy, settings)
        hotspots = _extract_kineto_from_record(root, source_exec)

        if record.get("kind") == "refresh" and engine.baseline_calibration.anchor_count > 0:
            cal = engine.promote_parent(
                attempt_id,
                measured_anchors=anchors or None,
                kineto_hotspots=hotspots,
                base_oracle=base_oracle,
            )
        elif policy.get("calibrate_on_baseline", True) and (anchors or hotspots):
            cal = engine.calibrate_baseline(
                base_oracle,
                anchors,
                baseline_attempt_id=attempt_id,
                kineto_hotspots=hotspots,
                auto_eager_floor=True,
            )
        else:
            cal = engine.calibrate_baseline(
                base_oracle,
                [],
                baseline_attempt_id=attempt_id,
                kineto_hotspots=hotspots,
            )

        _save_engine(root, record, engine)

        summary = {
            "attempt_id": attempt_id,
            "kind": record["kind"],
            "status": cal.status,
            "anchor_count": cal.anchor_count,
            "fit_mape": cal.fit_mape,
            "loo_mape": cal.loo_mape,
            "eager_baseline_floor_ms": cal.eager_baseline_floor_ms,
            "has_kineto_hotspots": bool(cal.hotspot_shares),
            "regime_epoch": engine.regime_epoch,
        }
        group.setdefault("protocol_id", policy["identity"]["protocol_id"])
        group.setdefault("preparation_seconds", float(policy.get("preparation_seconds", 0.0)))
        group.setdefault("cpu_seconds", float(policy.get("cpu_seconds", 0.0)))
        group["baseline_calibration"] = summary

        # Ensure budget history has at least the settled baseline elapsed time if not yet recorded
        elapsed = record.get("elapsed_seconds") or execution.get("elapsed_seconds")
        if attempt_id not in group["attempts"] and io.positive_number(elapsed):
            group["attempts"].append(attempt_id)
            insort(group["cold"], float(elapsed))
            insort(group["steady"], float(elapsed))

        durable_write_json(path, {"groups": groups})
        return summary
    return None


def _budget(
    root: Path,
    pending: dict[str, Any],
    policy: dict[str, Any],
    mode: str,
    group: dict[str, Any] | None = None,
) -> float:
    if group is None:
        _, _, group = _series(root, pending)
    samples = (group.get(mode, []) if mode in ("cold", "warm") else []) + policy.get("history", {}).get(mode, [])
    costs = samples or group.get("steady", []) or policy.get("history", {}).get("cold", [])
    if not costs or not all(map(io.positive_number, costs)):
        # Auto-resolved pure-Python GPU S1 has zero offline prep cost; cap to a small CPU budget
        # until baseline timing populates history.
        return 2.0 if policy.get("auto_resolved") and policy.get("preparation_seconds", 0.0) == 0.0 else 0.0
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _window_ms(window: dict[str, Any], table: list[dict[str, Any]], batches: list[list[int]]) -> float | None:
    remaining = dict(enumerate(window["requests"]))
    if any(
        type(r["length"]) is not int
        or r["length"] < 1
        or not io.finite_number(r.get("arrival_ms", 0))
        or r.get("arrival_ms", 0) < 0
        for r in remaining.values()
    ):
        raise ValueError("Invalid request window")
    now = 0.0
    for batch in batches:
        if not isinstance(batch, list) or not batch or not all(
            type(i) is int and i in remaining for i in batch
        ):
            raise ValueError("Invalid batch")
        rows = [remaining.pop(i) for i in batch]
        lengths = [r["length"] for r in rows]
        start = max(now, max(r.get("arrival_ms", 0) for r in rows))
        cost = next(
            (
                row["ms"]
                for row in table
                if row["phase"] == window["phase"]
                and row["prefix"] == window.get("prefix", 0)
                and row["lengths"] == lengths
            ),
            None,
        )
        if cost is None:
            return None
        now = start + cost
    if remaining or not io.positive_number(now):
        raise ValueError("Incomplete window")
    return now


def _read_parent_file(root: Path, plan: dict[str, Any], parent: dict[str, Any], rel_path: str) -> str | None:
    """Safely read parent file contents from retained workspace or frozen git revision."""
    parent_rel = parent.get("path")
    if isinstance(parent_rel, str) and parent_rel:
        with suppress(OSError, ValueError):
            cand_dir = io.safe_path(io.safe_path(root, parent_rel), plan["candidate_name"])
            target = io.safe_path(cand_dir, rel_path)
            if target.is_file() and target.stat().st_size <= _MAX_SOURCE_BYTES:
                return target.read_text(encoding="utf-8", errors="replace")

    repo = parent.get("source_repo")
    rev = parent.get("revision")
    if isinstance(repo, str) and isinstance(rev, str) and repo and rev:
        with suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                ["git", "-C", repo, "show", f"{rev}:{rel_path}"],
                capture_output=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) <= _MAX_SOURCE_BYTES:
                return proc.stdout.decode("utf-8", errors="replace")
    return None


def _discover_changed_py_files(
    root: Path,
    plan: dict[str, Any],
    parent: dict[str, Any],
    pending: dict[str, Any],
    candidate_dir: Path,
) -> list[str]:
    """Automatically find changed Python files between parent and candidate on CPU."""
    # 1. Fast git diff when parent/candidate share a source repo with distinct revisions
    repo = pending.get("source_repo") or parent.get("source_repo")
    p_rev = parent.get("revision")
    c_rev = pending.get("revision")
    if isinstance(repo, str) and isinstance(p_rev, str) and isinstance(c_rev, str) and repo and p_rev and c_rev and p_rev != c_rev:
        with suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                ["git", "-C", repo, "diff", "--name-only", p_rev, c_rev],
                capture_output=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                changed = [
                    line.strip()
                    for line in proc.stdout.decode("utf-8", errors="replace").splitlines()
                    if line.strip().endswith(".py")
                ]
                if changed:
                    return changed[:_MAX_DIFF_FILES]

    # 2. Direct bounded workspace scan against retained parent candidate directory
    parent_rel = parent.get("path")
    if isinstance(parent_rel, str) and parent_rel:
        with suppress(OSError, ValueError):
            parent_dir = io.safe_path(io.safe_path(root, parent_rel), plan["candidate_name"])
            if parent_dir.is_dir() and candidate_dir.is_dir():
                changed: list[str] = []
                scanned = 0
                for cand_file in sorted(candidate_dir.rglob("*.py")):
                    scanned += 1
                    if scanned > 128:
                        break
                    rel = cand_file.relative_to(candidate_dir).as_posix()
                    if rel.startswith(".") or "__pycache__" in rel:
                        continue
                    p_file = parent_dir / rel
                    if not p_file.is_file():
                        continue
                    if cand_file.stat().st_size > _MAX_SOURCE_BYTES or p_file.stat().st_size > _MAX_SOURCE_BYTES:
                        continue
                    if cand_file.read_bytes() != p_file.read_bytes():
                        changed.append(rel)
                        if len(changed) >= _MAX_DIFF_FILES:
                            break
                return changed
    return []


def _collect_graph_diff_overlay(
    root: Path,
    plan: dict[str, Any],
    pending: dict[str, Any],
    policy: dict[str, Any],
    file_buckets: dict[str, list[str]],
    *,
    hidden_size: int,
    dtype_bytes: int,
) -> tuple[OpDeltaOverlay | None, dict[str, Any] | None]:
    """Compare changed Python model/graph files between parent and candidate via AST only."""
    parent = pending.get("parent")
    if not isinstance(parent, dict):
        return None, None
    directory = io.safe_path(root, pending["path"])
    candidate_dir = io.safe_path(directory, plan["candidate_name"])

    graph_cfg = policy.get("graph") if isinstance(policy.get("graph"), dict) else {}
    target_files: list[str] = []
    if isinstance(graph_cfg.get("entry"), str) and graph_cfg["entry"].strip():
        target_files.append(graph_cfg["entry"].strip())
    elif isinstance(graph_cfg.get("entries"), list):
        target_files.extend(str(x).strip() for x in graph_cfg["entries"] if isinstance(x, str) and x.strip())
    else:
        for rel, roles in sorted(file_buckets.items()):
            if rel.endswith(".py") and any(r in ("R3_model_graph", "R1_kernel") for r in roles):
                target_files.append(rel)
        if not target_files:
            target_files = _discover_changed_py_files(root, plan, parent, pending, candidate_dir)

    target_files = target_files[:_MAX_DIFF_FILES]
    if not target_files:
        return None, None

    merged: OpDeltaOverlay | None = None
    reports: list[dict[str, Any]] = []
    contiguous_noop = bool(graph_cfg.get("contiguous_is_noop", False))

    for rel in target_files:
        with suppress(OSError, ValueError):
            cand_file = io.safe_path(candidate_dir, rel)
            if not cand_file.is_file() or cand_file.stat().st_size > _MAX_SOURCE_BYTES:
                continue
            cand_src = cand_file.read_text(encoding="utf-8", errors="replace")
            parent_src = graph_cfg.get("parent_source") if len(target_files) == 1 else None
            if not isinstance(parent_src, str):
                parent_src = _read_parent_file(root, plan, parent, rel)
            if parent_src is None or parent_src == cand_src:
                continue
            diff = diff_graph_sources(
                parent_src,
                cand_src,
                hidden_size=hidden_size,
                dtype_bytes=dtype_bytes,
                try_torch=False,
                contiguous_is_noop=contiguous_noop,
            )
            reports.append({"file": rel, "tier": diff.tier, "advice": diff.advice, "reason": diff.reason})
            merged = diff.overlay if merged is None else merged.merge(diff.overlay)

    if merged is None:
        return None, None
    return merged, {"files": reports, "overlay": merged.to_dict()}


def _prediction(
    root: Path,
    plan: dict[str, Any],
    pending: dict[str, Any],
    policy: dict[str, Any],
    engine: AdaptiveS1Engine,
    buckets: list[str],
    file_buckets: dict[str, list[str]],
    deadline: float,
) -> dict[str, Any]:
    hw_path, hf_path = _resolve_paths_from_policy(policy)
    deployment = _gpu_worker.parse_deployment(policy["identity"])
    live_cal = engine.live_calibration
    steps = _policy_steps(policy)
    estimator = S1Estimator(custom_hw_path=hw_path, hf_config_path=hf_path)
    oracle = StepCostOracle(deployment, calibration=live_cal, custom_hw_path=hw_path, hf_config_path=hf_path)

    # Refresh step table from the live adaptive calibration (milliseconds on CPU)
    live_table = (
        [r.to_inferrsi_row() for r in oracle.predict_table(steps)]
        if steps
        else list(policy.get("table", []))
    )

    result: dict[str, Any] = {
        "status": "completed",
        "advice": "unknown",
        "buckets": list(buckets),
        "calibration_status": live_cal.status,
        "regime_epoch": engine.regime_epoch,
        "active_expert": engine.active_expert,
    }

    # --- Track C2: Sandboxed Scheduler Window Replay ---
    if ("R2_scheduler" in buckets or not buckets) and isinstance(policy.get("window"), dict):
        window = policy["window"]
        from .. import artifact_sandbox

        directory = io.safe_path(root, pending["path"])
        candidate = io.safe_path(directory, plan["candidate_name"])
        entry_path = io.safe_path(candidate, window["entry"])
        if entry_path.is_file():
            source = artifact_sandbox.read_regular(entry_path, _MAX_SOURCE_BYTES)
            try:
                (batches,) = artifact_sandbox.replay(
                    source, [[window["requests"], live_table]], deadline=deadline
                )
            except artifact_sandbox.SandboxUnavailable:
                return dict(result, status="inconclusive", reason="cpu_isolation_unavailable")
            if not isinstance(batches, list):
                return dict(result, status="inconclusive", reason="missing_decisions")
            current = _window_ms(window, live_table, batches)
            parent = pending["parent"]
            if parent["kind"] == "baseline":
                baseline = _window_ms(window, live_table, window["parent_batches"])
            else:
                prev = _path(root, parent, "s1")
                baseline = io.read(prev)["s1"].get("window_ms") if prev.is_file() else None
            if current is None or not io.positive_number(baseline):
                return dict(result, reason="uncovered_window", window_ms=current)
            phys_rel = current / baseline - 1.0
            feats = {
                "phys_relative_change": float(phys_rel),
                "window_num_batches": float(len(batches)),
                "window_num_requests": float(len(window["requests"])),
            }
            ap = engine.predict(
                phys_delta=phys_rel,
                track="scheduler",
                features=feats,
                parent_ms=baseline,
                exec_mode="prefill" if window["phase"] == "prefill" else "eager_decode",
                regime=live_table[0]["bottleneck"] if live_table else "unknown",
                edit_signature="scheduler_window",
                attempt_id=pending["attempt_id"],
            )
            result.update(
                track="scheduler",
                tier="tier_b_coarse",
                reason="ok",
                window_ms=current,
                parent_ms=baseline,
                candidate_ms=baseline * (1.0 + ap.relative_change),
                phys_relative_change=phys_rel,
                relative_change=ap.relative_change,
                uncertainty=ap.uncertainty,
                lower_bound=ap.lower_bound,
                upper_bound=ap.upper_bound,
                aci_quantile=ap.aci_quantile,
                active_expert=ap.active_expert,
                advice=ap.advice,
                audit_sampled=ap.audit_sampled,
                audit_propensity=ap.audit_propensity,
                features=feats,
                exec_mode="prefill" if window["phase"] == "prefill" else "eager_decode",
                regime=live_table[0]["bottleneck"] if live_table else "unknown",
                edit_signature="scheduler_window",
            )
            return result

    # --- Track C3 (+ C1/C4): Code-Aware Graph Diff + Calibrated Step Oracle + Adaptive Engine ---
    dtype_bytes = 4 if deployment.precision == "fp32" else (1 if deployment.precision in ("fp8", "int8") else 2)
    overlay, graph_info = _collect_graph_diff_overlay(
        root,
        plan,
        pending,
        policy,
        file_buckets,
        hidden_size=oracle.model.hidden_size,
        dtype_bytes=dtype_bytes,
    )

    if overlay is not None and steps:
        report = estimator.evaluate_round(
            parent_deployment=deployment,
            steps=steps,
            overlay=overlay,
            calibration=live_cal,
            adaptive_engine=engine,
            attempt_id=pending["attempt_id"],
            noise=float(policy["noise"]),
        )
        ap_dict = report.details.get("adaptive") or {}
        result.update(
            status=report.status,
            advice=report.advice,
            tier=report.tier,
            track=report.track,
            reason=report.reason,
            parent_ms=report.parent_ms,
            candidate_ms=report.candidate_ms,
            phys_relative_change=ap_dict.get("phys_relative_change", report.relative_change),
            relative_change=report.relative_change,
            uncertainty=report.uncertainty,
            lower_bound=ap_dict.get("lower_bound"),
            upper_bound=ap_dict.get("upper_bound"),
            aci_quantile=ap_dict.get("aci_quantile", engine.aci_quantile),
            active_expert=ap_dict.get("active_expert", engine.active_expert),
            audit_sampled=bool(ap_dict.get("audit_sampled", False)),
            audit_propensity=ap_dict.get("audit_propensity"),
            features=report.details.get("features", {}),
            layer_edits=dict(overlay.layer_edits),
            exec_mode=report.details.get("exec_mode", "prefill"),
            regime=report.details.get("regime", "unknown"),
            edit_signature=report.details.get("edit_signature", "graph"),
            graph_diff=graph_info,
        )
        return result

    if live_table:
        result["step"] = live_table[0]
    if "R1_kernel" in buckets:
        result["reason"] = "kernel_implementation_unmodeled"
        result["track"] = "kernel"
        result["tier"] = "tier_c_microarch"
    else:
        result["reason"] = "no_comparable_change"
        result["track"] = "config"
        result["tier"] = "unclassified"
    return result


def predict(root: Path, plan: dict[str, Any], pending: dict[str, Any], *, box: bool = False) -> None:
    """Read committed L0/L1 admission (if present) and produce advisory GPU S1 prediction."""
    from ...evaluator import _l1_timing

    admission = _l1_timing.read_evidence(root, pending["attempt_id"], "admission", optional=True)
    if admission is not None:
        l1_plan = admission.get("l1_plan") or {}
        buckets = list(l1_plan.get("matched_buckets") or [])
        file_buckets = dict(l1_plan.get("file_buckets") or {})
        begin(root, plan, pending, buckets, file_buckets=file_buckets, box=box)
    elif plan.get("candidate_pre_check") != "multistage":
        begin(root, plan, pending, [], file_buckets={}, box=box)


def begin(
    root: Path,
    plan: dict[str, Any],
    pending: dict[str, Any],
    buckets: list[str],
    *,
    file_buckets: dict[str, list[str]] | None = None,
    box: bool = False,
    hot: bool = False,
) -> None:
    """Run CPU-only GPU S1 screening idempotently and persist `.private/gpu_s1/<attempt>/s1.json`."""
    start = time.monotonic()
    path = _path(root, pending, "s1")
    if path.exists():
        return
    settings = plan["evaluation_settings"]
    policy = resolve_policy(settings, plan=plan)
    if policy is None:
        return
    if hot and policy.get("skip_hot_switch", False):
        _write(root, pending, "s1", {"startup": "hot", "s1": _skip("hot_switch")})
        return
    mode = "hot" if hot else startup(root, box)
    parent = pending.get("parent")
    if not parent or not parent.get("attempt_id"):
        return

    budget = 0.0
    try:
        conditions = pending["conditions"]
        if (
            conditions != settings["conditions"]
            or conditions != parent["conditions"]
            or policy["identity"]["conditions"] != conditions
            or not _gpu_worker.compatible(conditions, policy["identity"])
        ):
            result = _skip("deployment_changed")
        else:
            _, _, group = _series(root, pending)
            prepared = group.get("prepared", {})
            eff_policy = dict(
                policy,
                table=list(policy.get("table", [])) + list(prepared.get("table", [])),
                preparation_seconds=group.get("preparation_seconds", policy["preparation_seconds"]),
            )
            budget = _budget(root, pending, eff_policy, mode, group)
            available = min(budget, pending["evaluation_deadline"] - time.time())
            deadline = start + available - min(0.05, available * 0.1)
            if not (eff_policy.get("table") or eff_policy.get("steps") or eff_policy.get("window")):
                result = _skip(prepared.get("unavailable", eff_policy.get("unavailable", "no_table")))
            elif time.monotonic() >= deadline:
                result = _skip("insufficient_budget")
            else:
                engine = _load_or_create_engine(root, pending, eff_policy)
                result = _prediction(
                    root, plan, pending, eff_policy, engine, list(buckets), dict(file_buckets or {}), deadline
                )
                if time.monotonic() >= deadline:
                    result = {"status": "inconclusive", "reason": "deadline", "advice": "unknown"}
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError, IndexError, AttributeError):
        result = {"status": "inconclusive", "reason": "unavailable_input", "advice": "unknown"}

    with suppress(OSError):
        _write(
            root,
            pending,
            "s1",
            {
                "startup": mode,
                "snapshot_id": (pending.get("pre_check") or {}).get("snapshot_id"),
                "stage_id": pending.get("stage_id"),
                "protocol_id": settings["protocol_id"],
                "parent_id": parent["attempt_id"],
                "budget_seconds": budget,
                "preparation_seconds": policy["preparation_seconds"],
                "charge_seconds": policy["preparation_seconds"] / policy["reuse"],
                "elapsed_seconds": time.monotonic() - start,
                "s1": result,
            },
            started=start,
        )


def _skip(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "reason": reason}


def record_round_feedback(
    root: Path,
    plan: dict[str, Any],
    pending: dict[str, Any],
    record: dict[str, Any],
    *,
    promoted: bool = False,
) -> dict[str, Any] | None:
    """Ingest real S3/S4 measurements for a completed round into AdaptiveS1Engine."""
    settings = plan["evaluation_settings"]
    policy = resolve_policy(settings, plan=plan)
    if policy is None or pending.get("kind") != "round":
        return None
    if not _gpu_worker.compatible(pending["conditions"], policy["identity"]):
        return None

    parent = pending.get("parent")
    if not isinstance(parent, dict) or not parent.get("attempt_id"):
        return None

    s1_path = _path(root, pending, "s1")
    s1_doc = io.read(s1_path) if s1_path.is_file() else {}
    s1 = s1_doc.get("s1") if isinstance(s1_doc, dict) else {}
    if not isinstance(s1, dict):
        s1 = {}

    engine = _load_or_create_engine(root, pending, policy)
    hw_path, hf_path = _resolve_paths_from_policy(policy)
    deployment = _gpu_worker.parse_deployment(policy["identity"])
    base_oracle = StepCostOracle(deployment, custom_hw_path=hw_path, hf_config_path=hf_path)

    phys_rel = s1.get("phys_relative_change")
    if not is_finite_number(phys_rel):
        phys_rel = s1.get("relative_change")

    track = str(s1.get("track", "config"))
    features = dict(s1.get("features") or {})
    layer_edits = dict(s1.get("layer_edits") or {})
    exec_mode = str(s1.get("exec_mode", "prefill"))
    regime = str(s1.get("regime", "unknown"))
    edit_sig = str(s1.get("edit_signature", ""))
    parent_ms = s1.get("parent_ms")
    is_cliff = s1.get("tier") == "tier_a_cliff" and s1.get("advice") == "regression"
    audit_propensity = s1.get("audit_propensity") if s1.get("audit_sampled") else None

    measured_anchors = _extract_anchors_from_record(record, policy, settings)
    kineto_hotspots = _extract_kineto_from_record(root, record)

    updates: list[dict[str, Any]] = []

    # 1. Optional S3 preview observation (multi-fidelity feedback)
    screening_rec = record.get("screening")
    if isinstance(screening_rec, dict) and isinstance(screening_rec.get("measurements"), dict):
        s3_actual = _actual_relative_change(
            settings, screening_rec["measurements"], parent.get("measurements")
        )
        if s3_actual is not None and is_finite_number(phys_rel):
            updates.append(
                engine.observe(
                    attempt_id=pending["attempt_id"],
                    parent_id=parent["attempt_id"],
                    track=track,
                    phys_delta=float(phys_rel),
                    actual_delta=s3_actual,
                    features=features,
                    fidelity="s3",
                    parent_ms=parent_ms,
                    exec_mode=exec_mode,
                    layer_edits=layer_edits,
                    num_layers=base_oracle.model.num_hidden_layers,
                    regime=regime,
                    edit_signature=edit_sig,
                    is_cliff=is_cliff,
                    promoted=False,
                    audit_propensity=audit_propensity,
                )
            )

    # 2. Formal S4 (or s4_early_stop partial) measurement observation
    actual_rel = _actual_relative_change(
        settings, record.get("measurements"), parent.get("measurements")
    )
    assessment_reason = (record.get("assessment") or {}).get("reason")
    fidelity = "s3" if assessment_reason == "s4_early_stop" else "s4"

    if actual_rel is not None and is_finite_number(phys_rel):
        updates.append(
            engine.observe(
                attempt_id=pending["attempt_id"],
                parent_id=parent["attempt_id"],
                track=track,
                phys_delta=float(phys_rel),
                actual_delta=actual_rel,
                features=features,
                fidelity=fidelity,
                parent_ms=parent_ms,
                exec_mode=exec_mode,
                layer_edits=layer_edits,
                num_layers=base_oracle.model.num_hidden_layers,
                regime=regime,
                edit_signature=edit_sig,
                is_cliff=is_cliff,
                promoted=promoted,
                audit_propensity=audit_propensity,
                measured_anchors=measured_anchors,
                kineto_hotspots=kineto_hotspots,
                base_oracle=base_oracle,
            )
        )
    elif promoted:
        engine.promote_parent(
            pending["attempt_id"],
            measured_anchors=measured_anchors,
            kineto_hotspots=kineto_hotspots,
            base_oracle=base_oracle,
        )

    if not updates and not promoted:
        return None

    _save_engine(root, pending, engine)
    fb_path = _path(root, pending, "feedback")
    fb_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    summary = {
        "attempt_id": pending["attempt_id"],
        "parent_id": parent["attempt_id"],
        "promoted": bool(promoted),
        "updates": updates,
        "calibration_status": engine.live_calibration.status,
        "regime_epoch": engine.regime_epoch,
        "active_expert": engine.active_expert,
        "aci_quantile": engine.aci_quantile,
    }
    atomic_write_json(fb_path, summary)
    return summary


def record_settlement(root: Path, plan: dict[str, Any], record: dict[str, Any]) -> None:
    """Propagate round selection / parent promotion into the adaptive GPU S1 engine."""
    settings = plan.get("evaluation_settings", {})
    policy = resolve_policy(settings, plan=plan)
    if policy is None or record.get("kind") != "round":
        return
    if record.get("selected") is not True or (record.get("assessment") or {}).get("verdict") != "PASS":
        return
    with suppress(OSError, ValueError, KeyError, TypeError):
        if not _gpu_worker.compatible(record["conditions"], policy["identity"]):
            return
        engine = _load_or_create_engine(root, record, policy)
        hw_path, hf_path = _resolve_paths_from_policy(policy)
        deployment = _gpu_worker.parse_deployment(policy["identity"])
        base_oracle = StepCostOracle(deployment, custom_hw_path=hw_path, hf_config_path=hf_path)
        execution = record.get("execution") if isinstance(record.get("execution"), dict) else record
        measured_anchors = _extract_anchors_from_record(execution, policy, settings)
        kineto_hotspots = _extract_kineto_from_record(root, execution)
        engine.promote_parent(
            record["attempt_id"],
            measured_anchors=measured_anchors,
            kineto_hotspots=kineto_hotspots,
            base_oracle=base_oracle,
        )
        _save_engine(root, record, engine)
        fb_path = _path(root, record, "feedback")
        if fb_path.is_file():
            fb = io.read(fb_path)
            fb.update(
                promoted=True,
                regime_epoch=engine.regime_epoch,
                aci_quantile=engine.aci_quantile,
                calibration_status=engine.live_calibration.status,
            )
            atomic_write_json(fb_path, fb)


class Attempt:
    """Advisory lifecycle wrapper attached to InferRSI service attempts."""

    def __init__(self, root: Path, plan: dict[str, Any], pending: dict[str, Any], managed: Any) -> None:
        self.root, self.plan, self.pending = root, plan, pending
        self.mode = (
            "hot"
            if managed is not None and managed.reused
            else startup(root, managed is not None)
        )
        self.service: float | None = None
        self.ready: float | None = None
        self.cleaned: float | None = None
        if pending["kind"] == "round":
            if self.mode == "hot":
                begin(root, plan, pending, [], hot=True)
            elif (
                plan.get("box_round")
                or (pending.get("pre_check") or {}).get("s2") == "device"
                or plan.get("candidate_pre_check") != "multistage"
            ):
                predict(root, plan, pending, box=managed is not None)

    def prechecked(self, passed: bool, leased: bool, deadline: float, environment: Any, cancellation: Any, record: dict[str, Any]) -> None:
        # Pure CPU-only S1 does not claim a device lease after precheck.
        return

    def finish(self, record: dict[str, Any], deadline: float) -> None:
        if record.get("cleanup_verified") is not True:
            return
        with suppress(OSError, ValueError, KeyError, TypeError):
            settings = self.plan["evaluation_settings"]
            policy = resolve_policy(settings, plan=self.plan)
            if policy is None:
                return
            if self.pending["kind"] == "baseline":
                if self.cleaned and self.ready and self.service is not None and record.get("measurements"):
                    finished = self.cleaned - record.get("capture", {}).get("elapsed_seconds", 0)
                    record_full_run(
                        self.root,
                        self.pending,
                        self.mode,
                        finished - self.service,
                        finished - self.ready,
                        policy=policy,
                        settings=settings,
                        record=record,
                        deadline=deadline,
                    )
                return

            # Candidate round: feed real measurements (S3 preview & S4) back to AdaptiveS1Engine
            record_round_feedback(self.root, self.plan, self.pending, record, promoted=False)
            if self.mode != "hot" and self.cleaned and self.ready and self.service is not None and record.get("measurements"):
                finished = self.cleaned - record.get("capture", {}).get("elapsed_seconds", 0)
                record_full_run(
                    self.root,
                    self.pending,
                    self.mode,
                    finished - self.service,
                    finished - self.ready,
                    policy=policy,
                    settings=settings,
                    record=record,
                    deadline=deadline,
                )
