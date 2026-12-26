"""Private, CPU-only GPU screening. Shared writes belong to locked service settlement."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from bisect import insort
from contextlib import suppress
from pathlib import Path
from statistics import median
from typing import Any

from ...records import service_io as io
from ...records.atomic_json import durable_write_json
from .. import artifact_sandbox
from ._screening_window import window_ms
from .gpu_s1 import worker as _gpu_worker
from .gpu_s1.adaptive import AdaptiveS1Engine
from .gpu_s1.anchor_calibrator import extract_kineto_hotspots
from .gpu_s1.base_model import BackendUnavailableError, backend_available
from .gpu_s1.compiler_audit import compare_artifacts
from .gpu_s1.contracts import (
    AnchorSample,
    CalibrationProfile,
    StepSpec,
    is_finite_number,
    is_positive_finite,
)
from .gpu_s1.graph_diff import diff_graph_sources
from .gpu_s1.pipeline import S1Estimator
from .gpu_s1.specs import get_hardware_spec, get_model_spec
from .gpu_s1.step_oracle import StepCostOracle
from .gpu_s1.workload import cost_features, matrix_steps, scheduler_latency, window_costs

_MAX_SOURCE_BYTES = 2 << 20
_DEFAULT_AUTO_STEPS: tuple[dict[str, Any], ...] = (
    {"phase": "prefill", "lengths": [512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512, 512, 512], "prefix": 0},
)

_LOG = logging.getLogger(__name__)
_INPUT_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    ArithmeticError,
    IndexError,
    AttributeError,
    RecursionError,
)


def resolve_policy(settings, *, plan=None):
    if not isinstance(settings, dict) or "mindie_screening" in settings:
        return None
    raw = settings.get("gpu_screening", {})
    if not isinstance(raw, dict) or raw.get("enabled") is False:
        return None
    conditions = settings.get("conditions") or {}
    runtime = str(conditions.get("runtime", "")).casefold()
    if runtime not in _gpu_worker.GPU_RUNTIMES or not settings.get("protocol_id"):
        return None
    config = conditions.get("effective_config", {})
    if not isinstance(config, dict):
        return None
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict):
        return None
    vllm = (
        runtime.startswith("vllm")
        or "vllm" in config
        or "vllm_version" in config
        or ("model" in profile and ("serve_args" in profile or "prefill" in profile))
    )
    if not vllm and "gpu_screening" not in settings:
        return None
    identity = raw.get("identity")
    if identity is None:
        identity = {
            "model": raw.get("model") or profile.get("model") or conditions.get("model"),
            "sku": raw.get("sku") or _gpu_worker.configured_sku(conditions) or "generic",
            "conditions": conditions,
            "protocol_id": settings["protocol_id"],
            "schema": 2,
            "version": "inferrsi-gpu-s1/auto",
            **{k: raw[k] for k in ("tp", "pp", "dp", "ep") if k in raw},
        }
    try:
        policy = dict(raw, auto_resolved="identity" not in raw)
        if not raw.get("hf_config_path") and config.get("model_path"):
            config_path = Path(config["model_path"]) / "config.json"
            if config_path.is_absolute() and config_path.is_file():
                policy["hf_config_path"] = str(config_path)
        hw, hf = _resolve_paths_from_policy(policy)
        dep = _gpu_worker.parse_deployment(identity, custom_hw_path=hw)
        if _gpu_worker.is_pd(identity):
            _gpu_worker.parse_deployment(identity, phase="decode", custom_hw_path=hw)
        identity = {**identity, **{k: getattr(dep, k) for k in ("tp", "pp", "dp", "ep")}}
        policy["identity"] = identity
        get_hardware_spec(dep.sku, custom_path=hw)
        if hf is not None or backend_available():
            get_model_spec(dep.model, hf_config_path=hf)
        policy.setdefault("history", {})
        policy.setdefault("preparation_seconds", 0.0)
        policy.setdefault("noise", 0.03)
        policy.setdefault("reuse", max(1, (plan or {}).get("round_limit") or 10))
        policy.setdefault("table", [])
        policy.pop("_matrix", None)
        if "steps" not in raw and not policy["table"] and not policy.get("window"):
            config = settings.get("sampling", {}).get("s4", {})
            workload = matrix_steps(config)
            if workload:
                policy["_matrix"] = config
                policy["steps"] = [
                    step.to_dict()
                    for step in dict.fromkeys(s for group in workload.values() for s in group)
                ]
        policy.setdefault(
            "steps",
            policy["table"] or ([] if policy.get("window") else list(_DEFAULT_AUTO_STEPS)),
        )
        policy.setdefault("calibrate_on_baseline", True)
        return policy
    except _INPUT_ERRORS:
        return None


def is_active(settings, *, plan=None):
    return resolve_policy(settings, plan=plan) is not None


def _settings(plan, row):
    settings = plan["evaluation_settings"]
    if row.get("kind") != "refresh" and not row.get("reference_epoch"):
        return settings
    if settings["conditions"] == row["conditions"]:
        return settings
    # Recheck frozen deployment constraints against the refreshed conditions.
    settings = dict(settings, conditions=row["conditions"])
    raw = settings.get("gpu_screening", {})
    if "identity" in raw:
        settings["gpu_screening"] = dict(
            raw,
            identity=dict(raw["identity"], conditions=row["conditions"]),
            table=[],
            history={},
            preparation_seconds=0.0,
            cpu_seconds=0.0,
        )
    return settings


def _path(root: Path, attempt: dict[str, Any], name: str) -> Path:
    return io.safe_path(root, f".private/gpu_s1/{attempt['attempt_id']}/{name}.json")


def _scope_dict(pending: dict[str, Any]) -> dict[str, Any]:
    return {k: pending.get(k) for k in ("stage_id", "protocol_id", "conditions")}


def _scope_digest(scope: dict[str, Any]) -> str:
    payload = json.dumps(scope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _adaptive_path(root: Path, pending: dict[str, Any]) -> Path:
    return io.safe_path(
        root, f".private/gpu_s1/adaptive/{_scope_digest(_scope_dict(pending))}.json"
    )


def _physics_cache_path(root: Path, pending: dict[str, Any]) -> Path:
    return io.safe_path(root, f".private/gpu_s1/physics/{_scope_digest(_scope_dict(pending))}.json")


def startup(root: Path, box: bool) -> str:
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if session_zygote_cleanup_pending(root) and not session_zygote_cleanup_pending(
            root, allow_active=True
        ):
            return "warm"
    return "cold"


def _series(
    root: Path, pending: dict[str, Any]
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    path = io.safe_path(root, ".private/gpu_s1/history.json")
    groups = io.read(path)["groups"] if path.exists() else []
    scope = _scope_dict(pending)
    for group in groups:
        if group["scope"] == scope:
            return path, groups, group
    group: dict[str, Any] = dict(scope=scope, cold=[], warm=[], steady=[], attempts=[])
    groups.append(group)
    return path, groups, group


def _load_or_create_engine(
    root: Path, pending: dict[str, Any], policy: dict[str, Any]
) -> AdaptiveS1Engine:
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
        recency_decay=float(adaptive_cfg.get("recency_decay", 0.94)),
        lineage_decay=float(adaptive_cfg.get("lineage_decay", 0.85)),
        epoch_decay=float(adaptive_cfg.get("epoch_decay", 0.80)),
    )


def _resolve_paths_from_policy(policy: dict[str, Any]) -> tuple[Path | None, Path | None]:
    hw = Path(policy["custom_hw_path"]) if policy.get("custom_hw_path") else None
    hf = Path(policy["hf_config_path"]) if policy.get("hf_config_path") else None
    for path in (hw, hf):
        if path is not None and (not path.is_absolute() or ".." in path.parts):
            raise ValueError("GPU spec paths must be absolute and normalized")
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


def _hotspots(root, execution, reference):
    from ...profiler import decode_profile
    from ...records.profile_evidence import (
        DecoderVersion,
        load_profile_receipt,
        read_retained_profile,
    )

    profile = execution.get("profile") or {}
    capture = profile.get("profile_evidence", {}).get("capture_id")
    if not capture:
        return None
    try:
        receipt = load_profile_receipt(root, capture)
        if (
            receipt.attempt_id != reference["attempt_id"]
            or profile["binding"] != execution["binding"]
            or receipt.revision != execution["binding"]["revision"]
            or receipt.service_id != execution["binding"]["service_id"]
            or profile["conditions"] != reference["conditions"]
            or receipt.decoder_version
            not in (DecoderVersion.KINETO_SUMMARY, DecoderVersion.KINETO_DIRECTORY)
        ):
            return None
        summary = decode_profile(read_retained_profile(root, receipt), receipt)
        traces = [r["summary"] for r in summary["traces"]] if "traces" in summary else [summary]
        operators = [
            op
            for trace in traces
            for op in trace.get("operators", [])
            if op.get("kind") == "device"
        ]
        if operators:
            return extract_kineto_hotspots({"operators": operators})
    except _INPUT_ERRORS:
        _LOG.warning("GPU S1 skipped invalid retained profile")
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

    # The evaluator aggregates objective values. Explicit step samples remain in
    # the original bound measurement receipts, outside the ranking protocol.
    docs = [measurements]
    for stage in record.get("steps", []):
        if stage["id"].startswith("measure-") and stage["status"] == "completed":
            result = stage.get("result")
            if isinstance(result, dict) and result.get("binding") == record.get("binding"):
                docs.append(result)
    for doc in docs:
        for item in doc.get("step_anchors", doc.get("anchors", [])):
            if len(anchors) == 64:
                break
            if isinstance(item, dict) and "step" in item:
                with suppress(ValueError, KeyError, TypeError):
                    anchor = AnchorSample.from_dict(item)
                    if is_positive_finite(anchor.weight):
                        anchors.append(anchor)
    if anchors:
        return anchors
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

    # S4 text buckets retain TTFT/TPOT in milliseconds under the verified matrix protocol.
    profile = settings.get("sampling", {}).get("s4", {}).get("profile")
    if record.get("s4_mode") == "matrix" and profile in ("short", "mixed", "long"):
        from ...evaluator._s4_matrix import matrix

        requests = {request.kind: request for request in matrix(profile)}
        workload = matrix_steps(settings["sampling"]["s4"])
        scenario = settings["scenarios"][0]["id"]
        for kind, request in requests.items():
            rows = [
                doc["scenarios"][scenario][kind]
                for doc in docs[1:]
                if doc.get("s4", {}).get("complete")
            ]
            if not rows:
                continue
            length = request.input_tokens
            prefix = request.prefix_tokens if kind == "P" else 0
            # The protocol retains a bucket TPOT, not the individual device steps.
            group = workload[kind]
            decode = max((s for s in group if s.phase == "decode"), key=group.get)
            for key, step in (
                ("ttft", StepSpec("prefill", (length,), prefix=prefix)),
                ("tpot", decode),
            ):
                observed = median(r[key] for r in rows)
                if is_positive_finite(observed):
                    anchors.append(AnchorSample(step, observed, source=f"s4:{kind}:{key}"))
        if anchors:
            return anchors

    values = measurements.get("values")
    if not isinstance(values, dict) or not values:
        return []
    obj_by_id = {obj["id"]: obj for obj in settings.get("objectives", [])}

    def _to_ms(metric_id, val):
        if not is_positive_finite(val):
            return None
        unit = str(obj_by_id.get(metric_id, {}).get("unit", "")).strip().casefold()
        if unit in ("s", "sec", "second", "seconds"):
            return float(val) * 1000.0
        if unit in ("us", "usec", "microsecond", "microseconds"):
            return float(val) / 1000.0
        if unit in ("ms", "msec", "millisecond", "milliseconds"):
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

    steps = _policy_steps(policy)
    for phase, names in (
        ("prefill", ("ttft_ms", "ttft", "prefill_ms", "prefill_latency_ms")),
        ("decode", ("tpot_ms", "tpot", "itl_ms", "decode_ms", "decode_latency_ms")),
    ):
        step = next((step for step in steps if step.phase == phase), None)
        for key, obj in obj_by_id.items():
            if step and (key in names or obj.get("key") in names):
                ms = _to_ms(key, values.get(key))
                if ms is not None:
                    anchors.append(AnchorSample(step, ms, source=f"baseline:{key}"))
                    break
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

    target_id = settings["ranking"][0]
    direction = {obj["id"]: obj["direction"] for obj in settings["objectives"]}[target_id]
    c_val, p_val = cand_vals.get(target_id), parent_vals.get(target_id)
    if not (is_positive_finite(c_val) and is_positive_finite(p_val)):
        return None

    if direction == "maximize":
        # Throughput / rate: higher is better -> equivalent latency ratio is parent / candidate
        change = float(p_val) / float(c_val) - 1.0
    else:
        change = float(c_val) / float(p_val) - 1.0
    return change if is_finite_number(change) else None


def _budget(
    root: Path,
    pending: dict[str, Any],
    policy: dict[str, Any],
    mode: str,
    group: dict[str, Any] | None = None,
) -> float:
    if group is None:
        _, _, group = _series(root, pending)
    samples = (group.get(mode, []) if mode in ("cold", "warm") else []) + policy.get(
        "history", {}
    ).get(mode, [])
    costs = samples or group.get("steady", []) or policy.get("history", {}).get("cold", [])
    if not costs or not all(map(io.positive_number, costs)):
        # Auto-resolved pure-Python GPU S1 has zero offline prep cost; cap to a small CPU budget
        # until baseline timing populates history.
        return (
            2.0
            if policy.get("auto_resolved") and policy.get("preparation_seconds", 0.0) == 0.0
            else 0.0
        )
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _read(directory, rel, limit=_MAX_SOURCE_BYTES):
    return artifact_sandbox.read_regular(io.safe_path(directory, rel), limit)


def _python_files(directory, deadline):
    for path, dirs, names in os.walk(directory, followlinks=False):
        if time.monotonic() >= deadline:
            raise TimeoutError
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".py"):
                yield (Path(path) / name).relative_to(directory).as_posix()


def _graph(parent, candidate, policy, file_buckets, oracle, deadline, *, baseline):
    graph = policy.get("graph", {})
    explicit = [graph["entry"]] if graph.get("entry") else graph.get("entries")
    # L0 paths and frozen source are relative to the original baseline only.
    paths = explicit or [name for name in file_buckets if name.endswith(".py")]
    frozen = graph.get("parent_source") if baseline and explicit and len(explicit) == 1 else None
    merged, reports = None, []
    for rel in paths or _python_files(candidate, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError
        if frozen is None and not io.safe_path(parent, rel).is_file():
            continue
        if not io.safe_path(candidate, rel).is_file():
            continue
        before = _read(parent, rel) if frozen is None else frozen.encode()
        after = _read(candidate, rel)
        if before == after:
            continue
        if len(before) > _MAX_SOURCE_BYTES:
            raise ValueError("Oversized parent source")
        diff = diff_graph_sources(
            before.decode(),
            after.decode(),
            hidden_size=oracle.model.hidden_size,
            dtype_bytes=oracle.activation_bytes,
            entrypoint=graph.get("entrypoint"),
            deadline=deadline,
            contiguous_is_noop=graph.get("contiguous_is_noop") is True,
        )
        if diff.tier == "unclassified":
            raise ValueError(diff.reason)
        reports.append(dict(file=rel, tier=diff.tier, reason=diff.reason))
        merged = diff.overlay if merged is None else merged.merge(diff.overlay)
    return merged, reports


def _deployment_override(directory, entry, identity):
    # Only model deployment knobs, never follow a path or run a launcher from candidate JSON.
    data = json.loads(_read(directory, entry))
    keys = {
        "block_size",
        "gpu_memory_utilization",
        "kv_cache_dtype",
        "cuda_graph",
        "enforce_eager",
        "cudagraph_capture_sizes",
        "quantization",
    }
    if not isinstance(data, dict) or not keys.intersection(data):
        raise ValueError("No supported deployment settings")
    conditions = identity["conditions"]
    config = {**conditions["effective_config"], **{k: data[k] for k in keys.intersection(data)}}
    return dict(identity, conditions=dict(conditions, effective_config=config))


def _prediction(root, plan, pending, policy, engine, buckets, file_buckets, deadline):
    parent = pending["parent"]
    parent_dir = io.safe_path(root, parent["path"])
    candidate = io.safe_path(io.safe_path(root, pending["path"]), plan["candidate_name"])
    identity = policy["identity"]
    hw, hf = _resolve_paths_from_policy(policy)
    cache_path = _physics_cache_path(root, pending)
    steps = _policy_steps(policy)
    cal = engine.live_calibration
    result = dict(
        status="completed",
        advice="unknown",
        buckets=buckets,
        calibration_status=cal.status,
        regime_epoch=engine.regime_epoch,
        hardware=identity["sku"],
    )
    parent_id = candidate_id = identity
    entry = (policy.get("deployment") or {}).get("entry")
    if entry:
        parent_id = _deployment_override(parent_dir, entry, identity)
        candidate_id = _deployment_override(candidate, entry, identity)
    window = policy.get("window")
    if window and ("R2_scheduler" in buckets or not buckets):

        def price(deployment, shapes):
            return _gpu_worker.predict_job(
                dict(
                    policy,
                    identity=deployment,
                    steps=[step.to_dict() for step in shapes],
                    calibration=cal.to_dict(),
                    physics_cache_path=str(cache_path),
                    deadline=deadline,
                )
            )["table"]

        def table_for(deployment):
            prepared = policy.get("table")
            if (
                prepared
                and not hw
                and not hf
                and deployment == identity
                and CalibrationProfile.from_dict(policy.get("calibration", {})) == cal
                and {StepSpec.from_dict(row) for row in prepared} == set(steps)
            ):
                return prepared
            return price(deployment, steps)

        source = _read(candidate, window["entry"], 65536)
        table = table_for(candidate_id)
        old_table = table if candidate_id == parent_id else table_for(parent_id)
        (batches,) = artifact_sandbox.replay(
            source, [[window["requests"], table]], deadline=deadline
        )
        if parent.get("kind") == "baseline":
            previous = window["parent_batches"]
        else:
            # A promoted scheduler may make different decisions after recalibration.
            source = _read(parent_dir, window["entry"], 65536)
            (previous,) = artifact_sandbox.replay(
                source, [[window["requests"], old_table]], deadline=deadline
            )
        new_events, old_events = [], []
        current = window_ms(window, table, batches, timeline=new_events)
        baseline = window_ms(window, old_table, previous, timeline=old_events)
        if current is None or not io.positive_number(baseline):
            return dict(result, reason="uncovered_window", track="scheduler")
        result["window_ms"] = current
        config = _settings(plan, pending).get("sampling", {}).get("s4", {})
        workload = matrix_steps(config) if window["phase"] == "prefill" else {}
        if workload and "prompt" in window["requests"][0]:
            decode = {s for group in workload.values() for s in group if s.phase == "decode"}

            def decode_costs(deployment):
                costs = {StepSpec.from_dict(r): r["ms"] for r in price(deployment, decode)}
                return {
                    k: sum(n * costs[s] for s, n in group.items() if s in costs)
                    for k, group in workload.items()
                }

            old_decode = decode_costs(parent_id)
            new_decode = old_decode if parent_id == candidate_id else decode_costs(candidate_id)
            a = scheduler_latency(config, window, old_events, old_decode)
            b = scheduler_latency(config, window, new_events, new_decode)
            if a and b:
                baseline, current = a, b
        features = cost_features(
            window_costs(window, old_events, baseline), window_costs(window, new_events, current)
        )
        ap = engine.predict(
            phys_delta=current / baseline - 1,
            track="scheduler",
            parent_ms=baseline,
            cost_features=features,
        )
        result.update(ap.to_dict())
        return dict(
            result,
            track="scheduler",
            tier="tier_b_coarse",
            reason="ok",
            batches=batches,
            parent_ms=baseline,
            candidate_ms=baseline * (1 + ap.relative_change),
        )

    kernel = (policy.get("kernel") or {}).get("entry")
    kernel = kernel or next((p for p in file_buckets if p.endswith(".ptxas")), None)
    if kernel:
        result.update(
            compare_artifacts(_read(parent_dir, kernel).decode(), _read(candidate, kernel).decode())
        )
        return result

    before = _gpu_worker.parse_deployment(parent_id, custom_hw_path=hw)
    after = _gpu_worker.parse_deployment(candidate_id, custom_hw_path=hw)
    pd = _gpu_worker.is_pd(identity)
    oracle = StepCostOracle(
        before, calibration=cal, custom_hw_path=hw, hf_config_path=hf, cache_path=cache_path
    )
    overlay, reports = _graph(
        parent_dir,
        candidate,
        policy,
        file_buckets,
        oracle,
        deadline,
        baseline=parent.get("kind") == "baseline",
    )
    if overlay is None and before == after:
        if "R1_kernel" in buckets:
            return dict(
                result, track="kernel", tier="tier_c_microarch", reason="missing_kernel_artifacts"
            )
        return dict(result, track="config", tier="unclassified", reason="no_comparable_change")

    report = S1Estimator(
        custom_hw_path=hw, hf_config_path=hf, cache_path=cache_path
    ).evaluate_round(
        parent_deployment=before,
        candidate_deployment=after,
        steps=steps,
        workload=matrix_steps(policy.get("_matrix", {})),
        decode_deployment=_gpu_worker.parse_deployment(parent_id, phase="decode", custom_hw_path=hw)
        if pd
        else None,
        candidate_decode=_gpu_worker.parse_deployment(
            candidate_id, phase="decode", custom_hw_path=hw
        )
        if pd
        else None,
        overlay=overlay,
        calibration=cal,
        adaptive_engine=engine,
        attempt_id=pending["attempt_id"],
        noise=policy["noise"],
    )
    result.update(report.details.get("adaptive", {}))
    result.update(
        status=report.status,
        advice=report.advice,
        tier=report.tier,
        track=report.track,
        reason=report.reason,
        parent_ms=report.parent_ms,
        candidate_ms=report.candidate_ms,
        exec_mode=report.details.get("exec_mode"),
        layer_edits=report.details.get("layer_edits", {}),
        graph_diff={"files": reports} if reports else None,
    )
    if report.track == "graph" and all(r["tier"] == "tier_c_microarch" for r in reports):
        result.update(tier="tier_c_microarch", advice="unknown")
    return result


def predict(root, plan, pending, *, deadline=None, box=False, hot=False):
    from ...evaluator import _l1_timing

    if pending["kind"] != "round":
        return
    try:
        start = time.monotonic()
        settings = _settings(plan, pending)
        policy = resolve_policy(settings, plan=plan)
        if not policy:
            return
        aid = pending["attempt_id"]
        admission = _l1_timing.read_evidence(root, aid, "admission", optional=True) or {}
        if not admission and plan.get("candidate_pre_check") == "multistage":
            return
        receipt = _l1_timing.read_evidence(root, aid, "l0", optional=True) or {}
        handoff = receipt.get("handoff", {})
        if handoff and (
            handoff["attempt_id"] != aid or handoff["snapshot_id"] != admission.get("snapshot_id")
        ):
            raise ValueError("GPU screening receipt mismatch")
        files = handoff.get("route", {}).get("file_buckets")
        parent = pending.get("parent") or {}
        if files and parent.get("kind") != "baseline":
            # The union includes edits reverted to baseline since the parent was promoted.
            prior = _l1_timing.read_evidence(root, parent["attempt_id"], "l0", optional=True) or {}
            old = prior.get("handoff", {})
            prior_files = old.get("route", {}).get("file_buckets")
            if (
                old.get("attempt_id") == parent["attempt_id"]
                and handoff.get("baseline_id")
                and old.get("baseline_id") == handoff.get("baseline_id")
                and isinstance(prior_files, dict)
            ):
                files = list(files) + [
                    p for p in prior_files if p.endswith(".py") and p not in files
                ]
            else:
                files = None
        buckets = admission.get("l1_plan", {}).get("matched_buckets", [])
        begin(
            root,
            plan,
            pending,
            buckets,
            file_buckets=files,
            deadline=deadline,
            box=box,
            hot=hot,
            policy=policy,
            start=start,
        )
    except _INPUT_ERRORS as exc:
        _LOG.warning("GPU S1 prediction unavailable (%s)", type(exc).__name__)


def begin(
    root,
    plan,
    pending,
    buckets,
    *,
    file_buckets=None,
    deadline=None,
    box=False,
    hot=False,
    policy=None,
    start=None,
):
    if start is None:
        start = time.monotonic()
    parent = pending.get("parent")
    if not parent or not parent.get("attempt_id"):
        return
    path = _path(root, pending, "s1")
    fallback_cost = 0.0
    if path.exists():
        previous = io.read(path)
        if hot or previous.get("startup") != "hot":
            return
        # A failed hot switch and its cold retry share an attempt ID.
        fallback_cost = previous.get("elapsed_seconds", 0.0)
    settings = _settings(plan, pending)
    policy = policy or resolve_policy(settings, plan=plan)
    if not policy:
        return
    mode = "hot" if hot else startup(root, box)
    _, _, group = _series(root, pending)
    prep = group.get("preparation_seconds", policy["preparation_seconds"])
    policy = dict(policy, preparation_seconds=prep)
    budget = _budget(root, pending, policy, mode, group)
    available = budget - fallback_cost
    for limit in (pending.get("evaluation_deadline"), deadline):
        if limit is not None:
            available = min(available, limit - time.time())
    stop = start + available - min(0.05, available * 0.1)
    conditions = pending["conditions"]
    if not backend_available():
        result = _skip("missing_gpu_s1_extra")
    elif hot and policy.get("skip_hot_switch"):
        result = _skip("hot_switch")
    elif (
        conditions != settings["conditions"]
        or conditions != parent["conditions"]
        or conditions != policy["identity"]["conditions"]
    ):
        result = _skip("deployment_changed")
    elif time.monotonic() >= stop:
        result = _skip("insufficient_budget")
    else:
        try:
            engine = _load_or_create_engine(root, pending, policy)
            result = _prediction(
                root, plan, pending, policy, engine, list(buckets), file_buckets or {}, stop
            )
            if time.monotonic() >= stop:
                raise TimeoutError
        except BackendUnavailableError:
            result = _skip("missing_gpu_s1_extra")
        except artifact_sandbox.SandboxUnavailable:
            result = dict(
                status="inconclusive", reason="cpu_isolation_unavailable", advice="unknown"
            )
        except TimeoutError:
            result = dict(status="inconclusive", reason="deadline", advice="unknown")
        except _INPUT_ERRORS as exc:
            result = dict(
                status="inconclusive",
                reason="unavailable_input",
                advice="unknown",
                error=type(exc).__name__,
            )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(
        path,
        dict(
            attempt_id=pending["attempt_id"],
            stage_id=pending.get("stage_id"),
            protocol_id=settings["protocol_id"],
            scope=_scope_digest(_scope_dict(pending)),
            startup=mode,
            budget_seconds=budget,
            preparation_seconds=prep,
            charge_seconds=prep / policy["reuse"],
            elapsed_seconds=time.monotonic() - start + fallback_cost,
            s1=result,
        ),
    )


def _skip(reason):
    return {"status": "skipped", "reason": reason}


def _timing(execution, mode):
    elapsed = execution.get("elapsed_seconds")
    if not io.positive_number(elapsed):
        return {}
    stages = {s["id"]: s for s in execution.get("steps", [])}
    start = stages.get("service", {}).get("started_at")
    ready = stages.get("ready", {}).get("ended_at")
    end = stages.get("service", {}).get("ended_at")
    timing = {"startup": mode, "seconds": elapsed}
    if all(map(io.positive_number, (start, ready, end))) and start <= ready < end:
        capture = (execution.get("capture") or {}).get("elapsed_seconds", 0)
        if end - ready > capture:
            timing.update(seconds=end - start - capture, steady=end - ready - capture)
    return timing


def _feedback(record, settings, engine, oracle, anchors, hotspots, s1):
    aid = record["attempt_id"]
    parent = record["parent"]
    execution = record["execution"]
    promoted = record.get("selected") is True
    preview = _actual_relative_change(
        settings, (execution.get("screening") or {}).get("measurements"), parent.get("measurements")
    )
    actual = _actual_relative_change(
        settings, execution.get("measurements"), parent.get("measurements")
    )
    updates = []
    if (
        actual is not None
        and s1.get("status") == "completed"
        and is_finite_number(s1.get("phys_relative_change"))
    ):
        updates.append(
            engine.observe(
                attempt_id=aid,
                parent_id=parent["attempt_id"],
                track=s1["track"],
                phys_delta=s1["phys_relative_change"],
                actual_delta=actual,
                snapshot=s1,
                preview=preview,
                exec_mode=s1.get("exec_mode", "mixed"),
                layer_edits=s1.get("layer_edits"),
                parent_ms=s1.get("parent_ms"),
                num_layers=oracle.model.num_hidden_layers,
                is_cliff=s1.get("tier") == "tier_a_cliff",
                promoted=promoted,
                measured_anchors=anchors,
                kineto_hotspots=hotspots,
                base_oracle=oracle,
            )
        )
    elif promoted:
        engine.promote_parent(
            aid, measured_anchors=anchors, kineto_hotspots=hotspots, base_oracle=oracle
        )
    return dict(
        attempt_id=aid,
        parent_id=parent["attempt_id"],
        promoted=promoted,
        updates=updates,
        calibration_status=engine.live_calibration.status,
        regime_epoch=engine.regime_epoch,
        active_expert=engine.active_expert,
        aci_quantile=engine.aci_quantile,
    )


def _apply(root, record, settings, policy, engine, candidate_name):
    aid = record["attempt_id"]
    execution = record["execution"]
    reference = record
    if record["kind"] == "refresh":
        reference = execution["references"][-1]
        execution = execution["runs"][-1]
    hw, hf = _resolve_paths_from_policy(policy)
    cache_path = _physics_cache_path(root, record)
    identity = policy["identity"]
    entry = (policy.get("deployment") or {}).get("entry")
    if entry:
        directory = io.safe_path(root, reference["path"])
        if record["kind"] != "refresh":
            directory = io.safe_path(directory, candidate_name)
        identity = _deployment_override(directory, entry, identity)
    oracle = StepCostOracle(
        _gpu_worker.parse_deployment(identity, custom_hw_path=hw),
        custom_hw_path=hw,
        hf_config_path=hf,
        cache_path=cache_path,
    )
    if _gpu_worker.is_pd(identity):
        oracle.decode_oracle = StepCostOracle(
            _gpu_worker.parse_deployment(identity, phase="decode", custom_hw_path=hw),
            custom_hw_path=hw,
            hf_config_path=hf,
            cache_path=cache_path,
        )
    if record["kind"] != "round":
        # Charge the initial shape evaluation to baseline or refresh settlement.
        for step in _policy_steps(policy):
            oracle.predict_step_components(step)
        if oracle.hardware.sku != "generic":
            oracle.kv_capacity_blocks()
            if oracle.decode_oracle is not None:
                oracle.decode_oracle.kv_capacity_blocks()
    anchors = _extract_anchors_from_record(execution, policy, settings)
    hotspots = _hotspots(root, execution, reference)
    mode = "cold"
    entry = {"attempt_id": aid}
    if record["kind"] == "round":
        path = _path(root, record, "s1")
        doc = io.read(path) if path.is_file() else {}
        mode = doc.get("startup", "cold")
        entry["feedback"] = _feedback(
            record, settings, engine, oracle, anchors, hotspots, doc.get("s1", {})
        )
    else:
        head = reference["attempt_id"]
        if not policy["calibrate_on_baseline"]:
            anchors, hotspots = [], None
        if engine.lineage_head_id:
            cal = engine.promote_parent(
                head, measured_anchors=anchors, kineto_hotspots=hotspots, base_oracle=oracle
            )
        else:
            cal = engine.calibrate_baseline(
                oracle, anchors, baseline_attempt_id=head, kineto_hotspots=hotspots
            )
        entry["baseline_calibration"] = dict(
            attempt_id=aid,
            reference_id=head,
            kind=record["kind"],
            status=cal.status,
            anchor_count=cal.anchor_count,
            fit_mape=cal.fit_mape,
            loo_mape=cal.loo_mape,
            eager_baseline_floor_ms=cal.eager_baseline_floor_ms,
            has_kineto_hotspots=bool(cal.hotspot_shares),
            regime_epoch=engine.regime_epoch,
        )
    entry["timing"] = _timing(execution, mode)
    return entry


def _settle(root, plan, record):
    settings = _settings(plan, record)
    policy = resolve_policy(settings, plan=plan)
    if policy is None or policy["identity"]["conditions"] != record["conditions"]:
        return
    history, groups, group = _series(root, record)
    aid = record["attempt_id"]
    if aid in group["attempts"]:
        return
    engine = _load_or_create_engine(root, record, policy)
    group.setdefault("protocol_id", settings["protocol_id"])
    group["scope_key"] = _scope_digest(group["scope"])
    group.setdefault("preparation_seconds", policy["preparation_seconds"])
    group.setdefault("cpu_seconds", policy.get("cpu_seconds", 0.0))
    previous = engine.last_settlement
    if previous and previous["attempt_id"] not in group["attempts"]:
        # A later round must finish the prior publication before replacing the checkpoint.
        _publish(root, history, groups, group, previous)
        if previous["attempt_id"] == aid:
            return
    entry = _apply(root, record, settings, policy, engine, plan["candidate_name"])
    engine.last_settlement = entry
    state = _adaptive_path(root, record)
    state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(state, engine.to_dict())
    _publish(root, history, groups, group, entry)


def _publish(root, history, groups, group, entry):
    aid = entry["attempt_id"]
    timing = entry["timing"]
    if "baseline_calibration" in entry:
        group["baseline_calibration"] = entry["baseline_calibration"]
    if timing:
        mode = timing["startup"]
        if mode in ("cold", "warm"):
            insort(group[mode], timing["seconds"])
        if timing.get("steady"):
            insort(group["steady"], timing["steady"])
        path = _path(root, entry, "reference")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        durable_write_json(path, dict(attempt_id=aid, **timing))
    if "feedback" in entry:
        path = _path(root, entry, "feedback")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        durable_write_json(path, entry["feedback"])
    group["attempts"].append(aid)
    durable_write_json(history, {"groups": groups})


def record_settlement(root, plan, record):
    """Called once the manager has revalidated measurements and selected a parent under lock."""
    if record.get("kind") not in ("baseline", "refresh", "round"):
        return
    if not backend_available():
        return
    assessment = record["assessment"]
    verdict = assessment["verdict"]
    if record["execution"].get("cleanup_verified") is not True:
        return
    if assessment.get("quality_passed") is False or verdict == "INCONCLUSIVE":
        return
    if verdict != "PASS" and not (
        verdict == "FAIL"
        and record["kind"] == "round"
        and assessment.get("quality_passed") is True
        and (assessment.get("performance") or {}).get("passed") is False
    ):
        return
    try:
        try:
            _settle(root, plan, record)
        except InterruptedError:
            # The last round may have no later settlement to replay its checkpoint.
            _settle(root, plan, record)
    except _INPUT_ERRORS as exc:
        _LOG.warning("GPU S1 settlement unavailable (%s)", type(exc).__name__)
