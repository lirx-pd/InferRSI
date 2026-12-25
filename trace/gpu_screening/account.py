"""Read private GPU S1 screening costs and adaptive accuracy trajectory after a campaign."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from inferrsi.harness.executor.serving.gpu_s1.adaptive import AdaptiveS1Engine
from inferrsi.harness.records import service_io as io


def report(root: Path) -> dict[str, Any]:
    """Summarize per-attempt GPU S1 predictions, feedback accuracy, and online learning curves."""
    rows: list[dict[str, Any]] = []
    uses: Counter[tuple] = Counter()
    directory = io.safe_path(root, ".private/gpu_s1")
    history_path = io.safe_path(directory, "history.json")
    totals: dict[tuple, float] = {}
    baseline_cals: list[dict[str, Any]] = []

    if history_path.is_file():
        for group in io.read(history_path).get("groups", []):
            key = (group["scope"].get("stage_id"), group.get("protocol_id"), group.get("scope_key"))
            if "preparation_seconds" in group:
                totals[key] = float(group["preparation_seconds"])
            if "baseline_calibration" in group:
                baseline_cals.append({"scope": group["scope"], **group["baseline_calibration"]})

    if directory.is_dir():
        for path in sorted(directory.glob("*/s1.json")):
            attempt = io.safe_path(directory, path.parent.name)
            first = io.read(path)
            key = (first.get("stage_id"), first.get("protocol_id"), first.get("scope"))
            if "preparation_seconds" in first:
                totals.setdefault(key, float(first["preparation_seconds"]))
            s1 = first.get("s1", {})
            if s1.get("status") == "skipped":
                continue
            fb_path = io.safe_path(attempt, "feedback.json")
            fb = io.read(fb_path) if fb_path.is_file() else {}
            last_upd = fb.get("updates", [{}])[-1] if fb.get("updates") else {}
            uses[key] += 1
            rows.append(
                {
                    "scope": first.get("scope"),
                    "stage_id": first.get("stage_id"),
                    "protocol_id": first.get("protocol_id"),
                    "attempt_id": first["attempt_id"],
                    "startup": first.get("startup"),
                    "s1": s1.get("status"),
                    "track": s1.get("track"),
                    "tier": s1.get("tier"),
                    "s1_advice": s1.get("advice"),
                    "s1_reason": s1.get("reason"),
                    "active_expert": s1.get("active_expert"),
                    "s1_phys_relative_change": s1.get("phys_relative_change"),
                    "s1_relative_change": s1.get("relative_change"),
                    "s1_uncertainty": s1.get("uncertainty"),
                    "aci_quantile": s1.get("aci_quantile"),
                    "s3_relative_change": last_upd.get("s3_relative_change"),
                    "actual_relative_change": last_upd.get("actual_relative_change"),
                    "abs_error": last_upd.get("abs_error"),
                    "prior_abs_error": last_upd.get("prior_abs_error"),
                    "promoted": fb.get("promoted", False),
                    "s1_seconds": float(first.get("elapsed_seconds", 0.0)),
                    "preparation_seconds": float(first.get("preparation_seconds", 0.0)),
                    "limit_seconds": float(first.get("budget_seconds", 0.0))
                    + float(first.get("charge_seconds", 0.0)),
                }
            )

    for row in rows:
        key = (row["stage_id"], row["protocol_id"], row["scope"])
        count = uses[key]
        share = totals.get(key, 0.0) / count
        total = share + row["s1_seconds"]
        row.update(
            consumers=count,
            actual_share_seconds=share,
            total_seconds=total,
            over_budget=total > row["limit_seconds"],
        )

    for (stage, protocol, scope), seconds in totals.items():
        if not uses[stage, protocol, scope] and seconds:
            rows.append(
                {
                    "scope": scope,
                    "stage_id": stage,
                    "protocol_id": protocol,
                    "consumers": 0,
                    "unamortized_seconds": seconds,
                    "total_seconds": seconds,
                    "over_budget": True,
                }
            )

    # Load persisted AdaptiveS1Engine progress summaries across deployment scopes
    adaptive_summaries: list[dict[str, Any]] = []
    adaptive_dir = io.safe_path(directory, "adaptive")
    if adaptive_dir.is_dir():
        for state_file in sorted(adaptive_dir.glob("*.json")):
            engine = AdaptiveS1Engine.load(state_file)
            adaptive_summaries.append({"scope_file": state_file.name, **engine.progress_summary()})

    return {
        "attempts": rows,
        "baseline_calibrations": baseline_cals,
        "adaptive_progress": adaptive_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(json.dumps(report(parser.parse_args().session), indent=2))


if __name__ == "__main__":
    main()
