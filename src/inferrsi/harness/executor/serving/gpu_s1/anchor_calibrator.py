"""Round-0 empirical anchor calibrator and Kineto hotspot extractor.

Pure Python standard library only (zero numpy/scipy/torch dependencies).
Uses an exact active-set bounded NNLS solver with ridge regularization around the
physics prior (alpha_host_ms=0.0, beta_compute=1.0, beta_memory=1.0, beta_comm=1.0).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    AnchorSample,
    CalibrationProfile,
    StepSpec,
    is_nonnegative_finite,
    is_positive_finite,
)
from .step_oracle import OP_FAMILIES, StepCostOracle

_LOWER_BOUNDS: tuple[float, float, float, float] = (0.0, 0.1, 0.1, 0.1)
_PRIOR: tuple[float, float, float, float] = (0.0, 1.0, 1.0, 1.0)


def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve dense small linear system M * x = rhs via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-18:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= factor * row_c[j]
    return [aug[i][n] for i in range(n)]


def _quad_objective(a: list[list[float]], b: list[float], theta: Sequence[float]) -> float:
    val = 0.0
    for p in range(4):
        row_sum = 0.0
        for q in range(4):
            row_sum += a[p][q] * theta[q]
        val += 0.5 * theta[p] * row_sum - b[p] * theta[p]
    return val


def _solve_bounded_ridge_nnls(
    rows: Sequence[tuple[float, float, float, float, float, float]],
    *,
    ridge: float,
) -> tuple[float, float, float, float]:
    """Fit (alpha_host_ms, beta_compute, beta_memory, beta_comm) via exact active-set NNLS.

    Each element of `rows` is `(c_ms, m_ms, k_ms, overhead_ms, observed_ms, weight)`.
    Minimizes relative-error weighted squared loss plus ridge penalty toward `_PRIOR`:
        sum_i w_norm_i * ((alpha + bc*c_i + bm*m_i + bk*k_i + o_i - obs_i) / obs_i)^2
        + lambda_0 * alpha^2 + ridge * ((bc - 1)^2 + (bm - 1)^2 + (bk - 1)^2)
    subject to alpha >= 0.0 and bc, bm, bk >= 0.1.

    Since there are 4 parameters and A is symmetric positive definite, enumerating all
    2^4 = 16 active-bound subsets solves the constrained QP to exact global optimality.
    """
    n = len(rows)
    w_total = sum(r[5] for r in rows)
    min_obs = min(r[4] for r in rows)

    # Scale alpha ridge inversely with min_obs^2 so regularization stays scale-invariant;
    # for single-anchor calibration, prefer multiplicative beta adjustment over additive alpha.
    alpha_ridge_mult = 10.0 if n == 1 else 1.0
    lambdas = (
        (alpha_ridge_mult * ridge) / max(1e-6, min_obs * min_obs),
        ridge,
        ridge,
        ridge,
    )

    # Build 4x4 normal equations A * theta = b
    a = [[0.0] * 4 for _ in range(4)]
    b = [0.0] * 4

    for c_ms, m_ms, k_ms, o_ms, obs_ms, weight in rows:
        w_rel = (weight / w_total) / (obs_ms * obs_ms)
        feats = (1.0, c_ms, m_ms, k_ms)
        target = obs_ms - o_ms
        for p in range(4):
            fp = feats[p]
            b[p] += w_rel * fp * target
            for q in range(4):
                a[p][q] += w_rel * fp * feats[q]

    for p in range(4):
        lam = max(1e-12, lambdas[p])
        a[p][p] += lam
        b[p] += lam * _PRIOR[p]

    best_theta: tuple[float, float, float, float] | None = None
    best_obj = math.inf

    for mask in range(16):
        active = [p for p in range(4) if (mask >> p) & 1]
        free = [p for p in range(4) if not ((mask >> p) & 1)]

        cand = [0.0] * 4
        for p in active:
            cand[p] = _LOWER_BOUNDS[p]

        if free:
            sub_a = [[a[p][q] for q in free] for p in free]
            sub_b = [
                b[p] - sum(a[p][q] * _LOWER_BOUNDS[q] for q in active)
                for p in free
            ]
            sol = _solve_linear_system(sub_a, sub_b)
            if sol is None:
                continue
            feasible = True
            for idx, p in enumerate(free):
                val = sol[idx]
                if not math.isfinite(val) or val < _LOWER_BOUNDS[p] - 1e-11:
                    feasible = False
                    break
                cand[p] = max(_LOWER_BOUNDS[p], val)
            if not feasible:
                continue

        obj = _quad_objective(a, b, cand)
        if obj < best_obj:
            best_obj = obj
            best_theta = (cand[0], cand[1], cand[2], cand[3])

    if best_theta is None:
        return _PRIOR
    return best_theta


def _predict_linear(
    theta: tuple[float, float, float, float],
    row: tuple[float, float, float, float, float, float],
) -> float:
    alpha, bc, bm, bk = theta
    c_ms, m_ms, k_ms, o_ms, _, _ = row
    return max(1e-4, alpha + bc * c_ms + bm * m_ms + bk * k_ms + o_ms)


def _normalize_hotspot_shares(shares: dict[str, float] | None) -> dict[str, float]:
    if not shares:
        return {}
    cleaned: dict[str, float] = {}
    total = 0.0
    for fam in OP_FAMILIES:
        val = float(shares.get(fam, 0.0))
        if math.isfinite(val) and val > 0.0:
            cleaned[fam] = val
            total += val
        else:
            cleaned[fam] = 0.0
    if total <= 0.0:
        return {fam: 0.0 for fam in OP_FAMILIES}
    return {fam: cleaned[fam] / total for fam in OP_FAMILIES}


def _predict_with_floor(
    theta: tuple[float, float, float, float],
    row: tuple[float, float, float, float, float, float],
    *,
    cuda_graph_hit: bool,
    eager_floor_ms: float,
) -> float:
    alpha, bc, bm, bk = theta
    c_ms, m_ms, k_ms, o_ms, _, _ = row
    device_ms = bc * c_ms + bm * m_ms + bk * k_ms
    overhead_ms = o_ms
    if not cuda_graph_hit and eager_floor_ms > 0.0:
        overhead_ms = max(overhead_ms, eager_floor_ms - alpha - device_ms)
    return max(1e-4, alpha + device_ms + overhead_ms)


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    pairs = sorted(zip(values, weights), key=lambda kv: kv[0])
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return pairs[len(pairs) // 2][0]
    acc = 0.0
    half = 0.5 * total
    for val, w in pairs:
        acc += w
        if acc >= half:
            return val
    return pairs[-1][0]


def fit_calibration(
    oracle: StepCostOracle,
    anchors: Sequence[AnchorSample],
    *,
    ridge: float = 1e-4,
    hotspot_shares: dict[str, float] | None = None,
    auto_eager_floor: bool = True,
    eager_floor_max_tokens: int = 512,
    incremental_costs_us: dict[str, list[dict[str, float]]] | None = None,
    incremental_target: dict[str, Any] | None = None,
) -> CalibrationProfile:
    """Fit empirical calibration parameters from measured GPU anchor points.

    When ``auto_eager_floor`` is enabled and anchors span both a short-prefill
    host-dispatch plateau (<= ``eager_floor_max_tokens``) and longer device-bound
    shapes, automatically compares a linear fit against an eager-floor + NNLS fit
    using leave-one-out MAPE and keeps the better-generalizing profile.
    """
    if not anchors:
        raise ValueError("At least one AnchorSample is required for calibration")
    if not is_nonnegative_finite(ridge):
        raise ValueError(f"ridge must be finite and >= 0, got {ridge!r}")

    # Extract raw uncalibrated components via an uncalibrated view of the oracle's physics
    rows: list[tuple[float, float, float, float, float, float]] = []
    meta: list[tuple[bool, bool]] = []  # (is_short_eager_prefill, cuda_graph_hit)
    canonical_anchors: list[dict[str, Any]] = []
    for idx, anchor in enumerate(anchors):
        if not is_positive_finite(anchor.observed_ms):
            raise ValueError(f"Anchor[{idx}].observed_ms must be positive finite, got {anchor.observed_ms!r}")
        if not is_positive_finite(anchor.weight):
            raise ValueError(f"Anchor[{idx}].weight must be positive finite, got {anchor.weight!r}")
        comp = oracle.predict_step_components(anchor.step)
        rows.append(
            (
                float(comp["compute_ms"]),
                float(comp["memory_ms"]),
                float(comp["comm_ms"]),
                float(comp["overhead_ms"]),
                float(anchor.observed_ms),
                float(anchor.weight),
            )
        )
        cg_hit = bool(comp["cuda_graph_hit"])
        is_short_prefill = (
            anchor.step.phase == "prefill"
            and not cg_hit
            and int(comp["active_tokens"]) <= eager_floor_max_tokens
        )
        meta.append((is_short_prefill, cg_hit))
        canonical_anchors.append(anchor.to_dict())

    theta = _solve_bounded_ridge_nnls(rows, ridge=float(ridge))

    # Training fit MAPE
    fit_errs = [abs(_predict_linear(theta, r) - r[4]) / r[4] for r in rows]
    fit_mape = sum(fit_errs) / float(len(fit_errs))

    # Leave-one-out MAPE when >= 3 anchors are available
    loo_mape: float | None = None
    if len(rows) >= 3:
        loo_errs: list[float] = []
        for i in range(len(rows)):
            train_rows = rows[:i] + rows[i + 1 :]
            theta_i = _solve_bounded_ridge_nnls(train_rows, ridge=float(ridge))
            pred_i = _predict_linear(theta_i, rows[i])
            loo_errs.append(abs(pred_i - rows[i][4]) / rows[i][4])
        loo_mape = sum(loo_errs) / float(len(loo_errs))

    eager_floor_ms = 0.0
    if auto_eager_floor:
        short_idx = [i for i, (is_sp, _) in enumerate(meta) if is_sp]
        rest_idx = [i for i, (is_sp, _) in enumerate(meta) if not is_sp]
        if len(short_idx) >= 2 and len(rest_idx) >= 2:
            floor_cand = _weighted_median(
                [rows[i][4] for i in short_idx],
                [rows[i][5] for i in short_idx],
            )
            theta_floor = _solve_bounded_ridge_nnls([rows[i] for i in rest_idx], ridge=float(ridge))
            floor_fit_errs = [
                abs(
                    _predict_with_floor(
                        theta_floor, rows[i], cuda_graph_hit=meta[i][1], eager_floor_ms=floor_cand
                    )
                    - rows[i][4]
                )
                / rows[i][4]
                for i in range(len(rows))
            ]
            floor_fit_mape = sum(floor_fit_errs) / float(len(floor_fit_errs))

            floor_loo_errs: list[float] = []
            for i in range(len(rows)):
                sub_short = [j for j in short_idx if j != i]
                sub_rest = [j for j in rest_idx if j != i]
                if not sub_short or not sub_rest:
                    continue
                fl_i = _weighted_median(
                    [rows[j][4] for j in sub_short],
                    [rows[j][5] for j in sub_short],
                )
                th_i = _solve_bounded_ridge_nnls([rows[j] for j in sub_rest], ridge=float(ridge))
                pred_i = _predict_with_floor(
                    th_i, rows[i], cuda_graph_hit=meta[i][1], eager_floor_ms=fl_i
                )
                floor_loo_errs.append(abs(pred_i - rows[i][4]) / rows[i][4])

            floor_loo_mape = (
                sum(floor_loo_errs) / float(len(floor_loo_errs))
                if len(floor_loo_errs) == len(rows)
                else None
            )
            # Adopt eager floor only when it strictly beats linear generalization by >= 5% relative.
            linear_score = loo_mape if loo_mape is not None else fit_mape
            floor_score = floor_loo_mape if floor_loo_mape is not None else floor_fit_mape
            if floor_score < linear_score * 0.95:
                theta = theta_floor
                eager_floor_ms = floor_cand
                fit_mape = floor_fit_mape
                loo_mape = floor_loo_mape

    digest_payload = json.dumps(canonical_anchors, sort_keys=True, separators=(",", ":"), allow_nan=False)
    anchors_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()

    norm_hotspots = _normalize_hotspot_shares(hotspot_shares)

    return CalibrationProfile(
        alpha_host_ms=theta[0],
        beta_compute=theta[1],
        beta_memory=theta[2],
        beta_comm=theta[3],
        launch_overhead_us=None,
        status="baseline_anchored",
        anchor_count=len(anchors),
        loo_mape=loo_mape,
        fit_mape=fit_mape,
        anchors_digest=anchors_digest,
        hotspot_shares=norm_hotspots,
        eager_baseline_floor_ms=eager_floor_ms,
        incremental_costs_us=dict(incremental_costs_us or {}),
        incremental_target=dict(incremental_target or {}),
    )


def reanchor_calibration(
    oracle: StepCostOracle,
    anchors: Sequence[AnchorSample],
    *,
    prior_profile: CalibrationProfile | None = None,
    ridge: float = 1e-4,
    hotspot_shares: dict[str, float] | None = None,
    hotspot_blend: float = 0.65,
    auto_eager_floor: bool = True,
) -> CalibrationProfile:
    """Re-fit calibration profile online from weighted anchors, preserving compatible metadata."""
    merged_hotspots: dict[str, float] | None = None
    if hotspot_shares and prior_profile and prior_profile.hotspot_shares:
        norm_new = _normalize_hotspot_shares(hotspot_shares)
        norm_old = _normalize_hotspot_shares(prior_profile.hotspot_shares)
        alpha = max(0.0, min(1.0, float(hotspot_blend)))
        merged_hotspots = {
            fam: alpha * norm_new.get(fam, 0.0) + (1.0 - alpha) * norm_old.get(fam, 0.0)
            for fam in OP_FAMILIES
        }
    elif hotspot_shares:
        merged_hotspots = hotspot_shares
    elif prior_profile is not None and prior_profile.hotspot_shares:
        merged_hotspots = dict(prior_profile.hotspot_shares)

    inc_costs = (
        dict(prior_profile.incremental_costs_us)
        if prior_profile is not None and prior_profile.incremental_costs_us
        else None
    )
    inc_target = (
        dict(prior_profile.incremental_target)
        if prior_profile is not None and prior_profile.incremental_target
        else None
    )
    return fit_calibration(
        oracle,
        anchors,
        ridge=ridge,
        hotspot_shares=merged_hotspots,
        auto_eager_floor=auto_eager_floor,
        incremental_costs_us=inc_costs,
        incremental_target=inc_target,
    )


_OP_FAMILY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "comm",
        (
            "nccl",
            "hccl",
            "allreduce",
            "all_reduce",
            "allgather",
            "all_gather",
            "reducescatter",
            "reduce_scatter",
            "alltoall",
            "all_to_all",
            "custom_ar",
            "cross_device_reduce",
            "c10d",
            "sendrecv",
            "p2p",
        ),
    ),
    (
        "moe",
        (
            "fused_moe",
            "moe_align",
            "moe_sum",
            "moe_kernel",
            "topk_softmax",
            "grouped_gemm",
            "grouped_mm",
            "expert",
            "moe",
        ),
    ),
    (
        "kv_cache",
        (
            "reshape_and_cache",
            "concat_and_cache",
            "kv_cache",
            "paged_cache",
            "copy_blocks",
            "swap_blocks",
            "cache_ops",
            "store_kv",
        ),
    ),
    (
        "attention",
        (
            "flash_attn",
            "flashattn",
            "flash_fwd",
            "flashinfer",
            "paged_attention",
            "fmha",
            "sdpa",
            "scaled_dot_product",
            "attention",
            "xformers",
            "mla_decode",
            "triton_attn",
        ),
    ),
    (
        "rope",
        (
            "rotary",
            "rope",
            "pos_emb",
        ),
    ),
    (
        "norm",
        (
            "rms_norm",
            "rmsnorm",
            "fused_add_rms",
            "layer_norm",
            "layernorm",
            "group_norm",
        ),
    ),
    (
        "gemm",
        (
            "gemm",
            "cublas",
            "cutlass",
            "nvjet",
            "xmma",
            "wgmma",
            "hmma",
            "gmma",
            "marlin",
            "awq",
            "gptq",
            "scaled_mm",
            "int8_mm",
            "fp8_mm",
            "aten::mm",
            "aten::addmm",
            "aten::bmm",
            "aten::matmul",
            "aten::linear",
            "matmul",
            "sgemm",
            "hgemm",
            "splitk",
            "linear",
        ),
    ),
)

_TIME_KEYS: tuple[str, ...] = (
    "self_device_time_total",
    "self_cuda_time_total",
    "self_device_time_us",
    "self_cuda_time_us",
    "device_time_us",
    "cuda_time_us",
    "self_device_time_ms",
    "self_cuda_time_ms",
    "device_time_ms",
    "cuda_time_ms",
    "duration_us",
    "total_us",
    "dur",
    "time_us",
    "time_ms",
    "ms",
    "share",
    "ratio",
    "pct",
    "percent",
)


def _classify_op_name(name: str) -> str:
    low = name.casefold()
    for family, keywords in _OP_FAMILY_PATTERNS:
        for kw in keywords:
            if kw in low:
                return family
    return "other"


def _extract_entry_weight(entry: dict[str, Any]) -> float:
    for key in _TIME_KEYS:
        val = entry.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0:
            return float(val)
    return 0.0


def extract_kineto_hotspots(kineto_summary: dict[str, Any]) -> dict[str, float]:
    """Parse InferRSI kineto-summary-v1 or PyTorch profiler JSON into normalized family shares."""
    buckets: dict[str, float] = {fam: 0.0 for fam in OP_FAMILIES}
    if not isinstance(kineto_summary, dict):
        return buckets

    # Unwrap optional nesting (e.g. {"summary": {...}} or {"kineto": {...}})
    root = kineto_summary
    for wrapper_key in ("summary", "kineto", "profile"):
        nested = root.get(wrapper_key)
        if isinstance(nested, dict) and any(
            k in nested for k in ("top_operators", "device_operators", "device_activity", "operators", "kernels")
        ):
            root = nested
            break

    entries: list[dict[str, Any]] = []
    for list_key in (
        "top_operators",
        "device_operators",
        "device_activity",
        "top_kernels",
        "kernels",
        "operators",
        "events",
        "traceEvents",
    ):
        cand = root.get(list_key)
        if isinstance(cand, list) and cand:
            entries = [e for e in cand if isinstance(e, dict)]
            break

    if entries:
        # Filter traceEvents to device/kernel events if mixed with CPU/metadata events
        has_kernel_cat = any(
            str(e.get("cat", "")).casefold() in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime")
            for e in entries
        )
        for entry in entries:
            if has_kernel_cat:
                cat = str(entry.get("cat", "")).casefold()
                if cat and cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
                    continue
            name = str(
                entry.get("name")
                or entry.get("op_name")
                or entry.get("op")
                or entry.get("kernel_name")
                or entry.get("kernel")
                or ""
            ).strip()
            if not name:
                continue
            weight = _extract_entry_weight(entry)
            if weight <= 0.0:
                continue
            fam = _classify_op_name(name)
            buckets[fam] += weight
    else:
        # Fallback: direct dict mapping operator/family names -> numeric durations or shares
        for key, val in root.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0:
                key_low = str(key).casefold()
                fam = key_low if key_low in buckets else _classify_op_name(key_low)
                buckets[fam] += float(val)

    total = sum(buckets.values())
    if total <= 0.0:
        return buckets
    return {fam: buckets[fam] / total for fam in OP_FAMILIES}


def _extract_lengths(rec: dict[str, Any], *, default_len_keys: tuple[str, ...]) -> tuple[int, ...]:
    raw_lengths = rec.get("lengths")
    if isinstance(raw_lengths, (list, tuple)) and raw_lengths:
        parsed = tuple(int(x) for x in raw_lengths)
        if all(x > 0 for x in parsed):
            return parsed

    bs = int(rec.get("batch_size") or rec.get("concurrency") or rec.get("num_seqs") or 1)
    if bs <= 0:
        return ()
    for key in default_len_keys:
        val = rec.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return (int(val),) * bs
    return ()


def extract_anchors_from_metrics(records: Sequence[dict[str, Any]]) -> list[AnchorSample]:
    """Parse heterogeneous benchmark/metrics JSON records into validated AnchorSample entries."""
    anchors: list[AnchorSample] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        weight = float(rec.get("weight", 1.0))
        if not is_positive_finite(weight):
            weight = 1.0
        source = str(rec.get("source", "measured"))

        # Case 1: Explicit nested `step` object
        if isinstance(rec.get("step"), dict):
            obs = None
            for k in ("observed_ms", "step_ms", "latency_ms", "ms", "ttft_ms", "tpot_ms"):
                if is_positive_finite(rec.get(k)):
                    obs = float(rec[k])
                    break
            if obs is None:
                continue
            step = StepSpec.from_dict(rec["step"])
            anchors.append(AnchorSample(step=step, observed_ms=obs, weight=weight, source=source))
            continue

        # Case 2: Explicit `phase` field at top level
        phase = rec.get("phase")
        if phase in ("prefill", "decode", "mix"):
            obs = None
            for k in ("observed_ms", "step_ms", "latency_ms", "ms", "ttft_ms", "tpot_ms"):
                if is_positive_finite(rec.get(k)):
                    obs = float(rec[k])
                    break
            if obs is None:
                continue
            prefix = int(rec.get("prefix", 0))
            if phase == "mix":
                step = StepSpec(
                    phase="mix",
                    lengths=tuple(int(x) for x in rec.get("lengths", ())),
                    prefix=prefix,
                    prefill_tokens=tuple(int(x) for x in rec.get("prefill_tokens", ())),
                    prefill_prefixes=tuple(int(x) for x in rec.get("prefill_prefixes", ())),
                    decode_contexts=tuple(int(x) for x in rec.get("decode_contexts", ())),
                )
            else:
                default_keys = (
                    ("prompt_len", "input_len", "seq_len", "context_len", "length")
                    if phase == "prefill"
                    else ("context_len", "kv_len", "seq_len", "prompt_len", "length")
                )
                lengths = _extract_lengths(rec, default_len_keys=default_keys)
                if not lengths:
                    continue
                step = StepSpec(phase=phase, lengths=lengths, prefix=prefix)
            step.validate()
            anchors.append(AnchorSample(step=step, observed_ms=obs, weight=weight, source=source))
            continue

        # Case 3: Serving benchmark record with ttft_ms and/or tpot_ms (no explicit phase)
        prefix = int(rec.get("prefix", 0))
        if is_positive_finite(rec.get("ttft_ms")):
            lengths = _extract_lengths(
                rec, default_len_keys=("prompt_len", "input_len", "seq_len", "context_len", "length")
            )
            if lengths:
                step = StepSpec(phase="prefill", lengths=lengths, prefix=prefix)
                step.validate()
                anchors.append(
                    AnchorSample(
                        step=step,
                        observed_ms=float(rec["ttft_ms"]),
                        weight=weight,
                        source=rec.get("source") or "ttft_ms",
                    )
                )

        if is_positive_finite(rec.get("tpot_ms")):
            raw_lengths = _extract_lengths(
                rec, default_len_keys=("context_len", "kv_len", "seq_len", "prompt_len", "length")
            )
            if raw_lengths:
                # If prompt_len + output_len are given without explicit context_len, use midpoint decode context
                if (
                    "context_len" not in rec
                    and "kv_len" not in rec
                    and "lengths" not in rec
                    and isinstance(rec.get("output_len"), int)
                    and rec["output_len"] > 1
                ):
                    mid_add = rec["output_len"] // 2
                    decode_lengths = tuple(x + mid_add for x in raw_lengths)
                else:
                    decode_lengths = raw_lengths
                step = StepSpec(phase="decode", lengths=decode_lengths, prefix=0)
                step.validate()
                anchors.append(
                    AnchorSample(
                        step=step,
                        observed_ms=float(rec["tpot_ms"]),
                        weight=weight,
                        source=rec.get("source") or "tpot_ms",
                    )
                )
    return anchors


def save_calibration(profile: CalibrationProfile, path: Path) -> None:
    """Persist a CalibrationProfile to strict JSON (zero NaN/Inf)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(profile.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    p.write_text(payload, encoding="utf-8")


def load_calibration(path: Path) -> CalibrationProfile:
    """Load and validate a CalibrationProfile from JSON."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration profile not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Calibration file must contain a JSON object: {p}")
    profile = CalibrationProfile.from_dict(data)
    if not is_nonnegative_finite(profile.alpha_host_ms):
        raise ValueError(f"Invalid alpha_host_ms: {profile.alpha_host_ms!r}")
    for field_name in ("beta_compute", "beta_memory", "beta_comm"):
        val = getattr(profile, field_name)
        if not is_positive_finite(val):
            raise ValueError(f"Invalid {field_name}: {val!r}")
    return profile
