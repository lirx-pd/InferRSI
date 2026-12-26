"""Prepare CPU-only generic GPU S1 screening settings before freezing an InferRSI campaign."""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from typing import Any


def _inferrsi_version() -> str:
    try:
        return version("inferrsi")
    except PackageNotFoundError:
        return "dev"


def predict(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate the supplied shapes in-process using the same CPU oracle as session rounds."""
    from inferrsi.harness.executor.serving.gpu_s1 import predict_job

    try:
        result = predict_job(dict(case, deadline=time.monotonic() + case["budget_seconds"]))
    except TimeoutError:
        case["unavailable"] = "preparation_timeout"
        return []
    return result["table"]


def prepare(
    settings: dict[str, Any],
    case: dict[str, Any],
    *,
    calibration: dict[str, Any] | None = None,
    kineto_summary: dict[str, Any] | None = None,
    cached: dict[str, Any] | None = None,
    custom_hw_path: Path | None = None,
    hf_config_path: Path | None = None,
) -> dict[str, Any]:
    """Build a portable ``gpu_screening`` extension backed by the generic base GPU S1 model.

    Optional helper: standard GPU/CUDA vLLM campaigns auto-resolve GPU S1 directly from
    ``evaluation.json`` with zero manual preparation. Use this CLI only when freezing an
    external calibration profile, custom hardware spec, or precomputed step table.
    """
    from inferrsi.harness.executor.serving._gpu_s1 import resolve_policy
    from inferrsi.harness.executor.serving.gpu_s1 import (
        CalibrationProfile,
        StepSpec,
        backend_available,
        extract_kineto_hotspots,
    )

    started = time.monotonic()
    cpu = time.process_time()
    target: dict[str, Any] = {key: case[key] for key in ("model", "sku", "tp")}
    for extra in ("pp", "dp", "ep"):
        if extra in case:
            target[extra] = case[extra]
    if (
        not isinstance(target["sku"], str)
        or not target["sku"].strip()
        or target["sku"].strip().casefold().startswith("ascend")
        or not case.get("steps")
        or type(case.get("reuse")) is not int
        or case["reuse"] < 1
    ):
        raise ValueError("Expected a non-Ascend GPU target, at least one step, and positive reuse")

    paths = {}
    for key, path in (("custom_hw_path", custom_hw_path), ("hf_config_path", hf_config_path)):
        if path or case.get(key):
            paths[key] = str(Path(path or case[key]).absolute())
    policy = resolve_policy(dict(settings, gpu_screening={**target, **paths}))
    if policy is None:
        raise ValueError("Incompatible GPU deployment or model configuration")
    identity = dict(policy["identity"], version=f"inferrsi-gpu-s1/{_inferrsi_version()}")

    cal_profile = (
        CalibrationProfile.from_dict(calibration)
        if isinstance(calibration, dict)
        else (
            CalibrationProfile.from_dict(case["calibration"])
            if isinstance(case.get("calibration"), dict)
            else CalibrationProfile()
        )
    )
    if kineto_summary is not None:
        shares = extract_kineto_hotspots(kineto_summary)
        if any(v > 0.0 for v in shares.values()):
            cal_profile = CalibrationProfile.from_dict(
                {**cal_profile.to_dict(), "hotspot_shares": shares}
            )
    cal_dict = cal_profile.to_dict()
    shapes = dict.fromkeys(map(StepSpec.from_dict, case["steps"]))
    rows = {}
    if (
        isinstance(cached, dict)
        and not any(k in policy or k in cached for k in ("hf_config_path", "custom_hw_path"))
        and cached.get("identity") == identity
        and cached.get("calibration") == cal_dict
    ):
        rows = {StepSpec.from_dict(row): row for row in cached.get("table", [])}

    history = case.get("history", {})
    times = [median(values) for values in history.values() if values]
    missing = [step.to_dict() for step in shapes if step not in rows]
    estimate = float(case.get("estimate_seconds", 0.0))

    prepared: dict[str, Any] = {
        "identity": identity,
        **paths,
        "steps": [step.to_dict() for step in shapes],
        "calibration": cal_dict,
        "calibrate_on_baseline": bool(case.get("calibrate_on_baseline", True)),
        "skip_hot_switch": bool(case.get("skip_hot_switch", False)),
        "reuse": case["reuse"],
        "history": history,
        "noise": float(case.get("noise", 0.03)),
    }

    # Without timing history, retain the shapes. A round prices them within its
    # own deadline, using the latest calibration without launching a second worker.
    if missing and times:
        if not backend_available():
            prepared["unavailable"] = "missing_gpu_s1_extra"
        else:
            limit = min(times) * case["reuse"] / 10.0 - (time.monotonic() - started)
            if estimate < limit:
                job = dict(
                    policy,
                    identity=identity,
                    steps=missing,
                    calibration=cal_dict,
                    budget_seconds=limit,
                )
                if estimate > 0:
                    job["steps"] = missing[: int(limit / estimate)]
                for row in predict(job):
                    rows[StepSpec.from_dict(row)] = row
                if "unavailable" in job:
                    prepared["unavailable"] = job["unavailable"]

    prepared["table"] = [rows[k] for k in shapes if k in rows]
    if times and not prepared["table"] and "unavailable" not in prepared:
        raise ValueError("No prepared step fits the budget. Reuse a compatible table.")

    for optional_key in (
        "window",
        "graph",
        "adaptive",
        "bucket_steps",
        "metric_steps",
        "deployment",
        "kernel",
    ):
        if optional_key in case:
            prepared[optional_key] = case[optional_key]

    prepared["preparation_seconds"] = max(0.0, time.monotonic() - started)
    prepared["cpu_seconds"] = time.process_time() - cpu
    return prepared


def main() -> None:
    from inferrsi.harness.executor.serving._plan import validate_service_settings

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calibration", type=Path, help="Optional initial CalibrationProfile JSON")
    parser.add_argument("--kineto", type=Path, help="Optional baseline Kineto summary JSON")
    parser.add_argument("--custom-hw", type=Path, help="Optional custom GPU hardware spec JSON")
    parser.add_argument("--hf-config", type=Path, help="Optional HuggingFace config.json")
    parser.add_argument("--reuse", type=Path, help="Previously prepared evaluation settings")
    args = parser.parse_args()

    settings = json.loads(args.evaluation.read_bytes())
    plan = prepare(
        settings,
        json.loads(args.case.read_bytes()),
        calibration=json.loads(args.calibration.read_bytes()) if args.calibration else None,
        kineto_summary=json.loads(args.kineto.read_bytes()) if args.kineto else None,
        cached=json.loads(args.reuse.read_bytes())["gpu_screening"] if args.reuse else None,
        custom_hw_path=args.custom_hw,
        hf_config_path=args.hf_config,
    )
    settings["gpu_screening"] = plan
    validate_service_settings(settings)
    args.output.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
