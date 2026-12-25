"""Static estimates for explicit tensor operations in changed Python methods."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass

from . import _graph_worker
from ._graph_worker import _COSTS
from .contracts import OpDeltaOverlay, graph_cliffs


@dataclass(frozen=True)
class GraphDiffReport:
    overlay: OpDeltaOverlay
    tier: str
    advice: str
    reason: str


def _edits(delta):
    ops = delta.copy()
    edits = {}
    for fused, first, second, name in (
        ("silu_and_mul", "silu", "mul", "split_silu"),
        ("fused_add_rms_norm", "add", "rms_norm", "split_norm"),
    ):
        if count := -ops.pop(fused, 0):
            edits[name] = count
            ops[first] -= count
            ops[second] -= count
    for key in ("item", "synchronize", "clone", "copy_", "contiguous", "graph_break"):
        if count := ops.pop(key, 0):
            edits["copy_into" if key == "copy_" else key] = count
    return {} if any(ops.values()) else edits


def _changed_ops(args, deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError
    if deadline is None or sum(map(len, args[:2])) <= 4096:
        return _graph_worker.changed_ops(*args)
    # ast.parse cannot be interrupted in process. Bound large files by the same round deadline.
    payload = json.dumps(args, ensure_ascii=False).encode()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", _graph_worker.__file__],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=remaining,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("GPU graph analysis failed") from exc
    data = json.loads(result.stdout)
    return data if isinstance(data, str) else Counter(data)


def diff_graph_sources(
    parent_source,
    candidate_source,
    *,
    hidden_size=4096,
    num_tokens=1024,
    dtype_bytes=2,
    entrypoint=None,
    contiguous_is_noop=False,
    deadline=None,
):
    if min(num_tokens, hidden_size, dtype_bytes) <= 0:
        raise ValueError("Expected positive tensor dimensions")
    delta = _changed_ops(
        (parent_source, candidate_source, entrypoint, contiguous_is_noop), deadline
    )
    if isinstance(delta, str):
        return GraphDiffReport(OpDeltaOverlay(), "unclassified", "unknown", delta)
    traffic = sum(delta[k] * v[0] for k, v in _COSTS.items()) * hidden_size * dtype_bytes
    flops = sum(delta[k] * v[1] for k, v in _COSTS.items()) * hidden_size
    launches = sum(delta[k] for k in _COSTS)
    syncs = sum(delta[k] for k in ("cpu", "numpy", "tolist", "item", "synchronize"))
    breaks = delta["graph_break"]
    cliffs = graph_cliffs(syncs, breaks)
    overlay = OpDeltaOverlay(
        source="graph_diff",
        layer_edits=_edits(delta),
        reference_tokens=num_tokens,
        delta_bytes_per_token=traffic,
        delta_flops_per_token=flops,
        delta_bytes_per_layer=traffic * num_tokens,
        delta_flops_per_layer=flops * num_tokens,
        delta_kernel_launches_per_layer=launches,
        delta_host_syncs_per_step=syncs,
        delta_graph_breaks_per_step=breaks,
        cliff_reasons=cliffs,
        features={key: count for key, count in delta.items() if count},
    )
    if cliffs:
        return GraphDiffReport(overlay, "tier_a_cliff", "regression", ",".join(cliffs))
    changes = [x for x in (traffic, flops, launches, syncs, breaks) if x]
    if not changes or min(changes) < 0 < max(changes):
        reason = "subtle_or_mixed_graph_tradeoff" if changes else "no_measurable_graph_delta"
        return GraphDiffReport(overlay, "tier_c_microarch", "unknown", reason)
    advice = "improvement" if max(changes) < 0 else "regression"
    return GraphDiffReport(overlay, "tier_b_coarse", advice, "graph_delta")
