"""Prepare CPU-only generic GPU S1 screening settings before freezing an InferRSI campaign."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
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
    """Run the isolated GPU S1 worker under a single wall-clock budget with no device access."""
    deadline = time.monotonic() + case["budget_seconds"]
    from inferrsi.harness.executor.local_process import execute_command
    from inferrsi.harness.executor.serving.gpu_s1 import worker as gpu_worker

    with tempfile.TemporaryDirectory() as work:
        job = Path(work) / "job.json"
        job.write_text(json.dumps(case, allow_nan=False), encoding="utf-8")
        command = (sys.executable, "-I", "-B", gpu_worker.__file__, str(job), "{result}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="")
        run = execute_command(
            command,
            Path(work),
            Path(work) / "simulation",
            deadline,
            environment=env,
            include_cleanup=True,
        )
        if run.get("cleanup_verified") is not True:
            raise RuntimeError("Verify GPU S1 worker cleanup before preparing a campaign")
        if run["status"] != "completed":
            case["unavailable"] = (
                "preparation_timeout" if run["status"] == "timeout" else "simulation_unavailable"
            )
            return []
        result = json.loads(Path(run["result_path"]).read_bytes())
        case["cpu_seconds"] = result["cpu_seconds"]
        return result["table"]


def _key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["phase"],
        tuple(row.get("lengths") or ()),
        int(row.get("prefix", 0)),
        tuple(row.get("prefill_tokens") or ()),
        tuple(row.get("decode_contexts") or ()),
    )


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
    from inferrsi.harness.executor.serving.gpu_s1 import (
        CalibrationProfile,
        StepSpec,
        extract_kineto_hotspots,
        parse_deployment,
    )

    started = time.monotonic()
    cpu = time.process_time()
    conditions = settings["conditions"]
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

    identity: dict[str, Any] = {
        **target,
        "schema": 2,
        "conditions": conditions,
        "protocol_id": settings["protocol_id"],
        "version": f"inferrsi-gpu-s1/{_inferrsi_version()}",
    }
    parse_deployment(identity)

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

    shapes: dict[tuple[Any, ...], dict[str, Any]] = {}
    for raw_step in case["steps"]:
        step = StepSpec.from_dict(raw_step).to_dict()
        shapes[_key(step)] = step

    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    if (
        isinstance(cached, dict)
        and cached.get("identity") == identity
        and cached.get("calibration", CalibrationProfile().to_dict()) == cal_dict
    ):
        rows = {_key(row): row for row in cached.get("table", []) if _key(row) in shapes}

    history = case.get("history", {})
    times = [median(values) for values in history.values() if values]
    missing = [shape for key, shape in shapes.items() if key not in rows]
    estimate = float(case.get("estimate_seconds", 0.0))

    prepared: dict[str, Any] = {
        "identity": identity,
        "steps": list(shapes.values()),
        "calibration": cal_dict,
        "calibrate_on_baseline": bool(case.get("calibrate_on_baseline", True)),
        "skip_hot_switch": bool(case.get("skip_hot_switch", False)),
        "reuse": case["reuse"],
        "history": history,
        "noise": float(case.get("noise", 0.03)),
    }
    if custom_hw_path is not None:
        prepared["custom_hw_path"] = str(Path(custom_hw_path).resolve())
    elif case.get("custom_hw_path"):
        prepared["custom_hw_path"] = str(Path(case["custom_hw_path"]).resolve())
    if hf_config_path is not None:
        prepared["hf_config_path"] = str(Path(hf_config_path).resolve())
    elif case.get("hf_config_path"):
        prepared["hf_config_path"] = str(Path(case["hf_config_path"]).resolve())

    job: dict[str, Any] = {
        "identity": identity,
        "steps": missing,
        "calibration": cal_dict,
    }
    if "custom_hw_path" in prepared:
        job["custom_hw_path"] = prepared["custom_hw_path"]
    if "hf_config_path" in prepared:
        job["hf_config_path"] = prepared["hf_config_path"]

    if missing and not times:
        prepared["deferred"] = {
            "python": sys.executable,
            "steps": missing,
            "estimate_seconds": estimate,
        }
    elif missing:
        limit = min(times) * case["reuse"] / 10.0 - (time.monotonic() - started)
        if estimate < limit:
            job["budget_seconds"] = limit
            if estimate > 0:
                job["steps"] = missing[: int(limit / estimate)]
            for row in predict(job):
                rows[_key(row)] = row
            if "unavailable" in job:
                prepared["unavailable"] = job["unavailable"]

    prepared["table"] = [rows[k] for k in shapes if k in rows]
    if not prepared["table"] and "deferred" not in prepared and "unavailable" not in prepared:
        raise ValueError("No prepared step fits the budget. Reuse a compatible table.")

    for optional_key in ("window", "graph", "adaptive", "bucket_steps", "metric_steps"):
        if optional_key in case:
            prepared[optional_key] = case[optional_key]

    prepared["preparation_seconds"] = max(0.0, time.monotonic() - started)
    prepared["cpu_seconds"] = max(0.0, time.process_time() - cpu + job.get("cpu_seconds", 0.0))
    return prepared


def main() -> None:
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
    args.output.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
