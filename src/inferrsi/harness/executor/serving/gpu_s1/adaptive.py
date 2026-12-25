"""Closed-loop 4-layer Adaptive Online S1 Calibration Engine for RSI campaigns.

Pure Python standard library only (zero numpy/scipy/torch dependencies).

Architecture
------------
- **Layer 1 (Online Physics & Micro-Cost Identification, Rounds 1..5+)**:
  - Lineage- and recency-weighted NNLS physics re-anchoring on baseline completion,
    new step anchors, and parent promotions (plus Kineto Amdahl hotspot refresh).
  - Mode-partitioned Recursive Least Squares (RLS) posterior over per-edit
    microsecond costs (``launch``, ``clone``, ``copy_into``, ``contiguous``,
    ``split_norm``, ``split_silu``, ``item``, ``synchronize``, ``graph_break``).
- **Layer 2 (Per-Track Physics-Prior Gaussian Process, Rounds 8..200)**:
  - Pure-stdlib Cholesky GP modeling ``y(x) = y_phys(x) + r_GP(delta_phi)`` with
    hierarchical shrinkage across mutation tracks (``config``, ``scheduler``,
    ``graph``, ``kernel``, ``hybrid``) and distance-aware epistemic uncertainty.
- **Layer 3 (Multi-Fidelity S3->S4 Bridge & Empirical Effect Memory)**:
  - Online S3-to-S4 calibration bridge so S3-stopped candidates still sharpen S1.
  - Structured empirical memory keyed by ``(track, regime, edit_signature)``.
- **Layer 4 (Anti-Selection-Bias & Safety Governance)**:
  - Online Multi-Expert Rolling Router (``physics_prior`` vs ``physics_rls`` vs
    ``physics_gp``) scored on honest pre-update rolling errors & false-prune risk.
  - Adaptive Conformal Inference (ACI) dynamic one-sided safety quantile.
  - Asymmetric Conservative LCB Interval Pruning (preserving Tier A hard cliffs).
  - Deterministic borderline Shadow Audit Sampling with IPW debiasing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from .anchor_calibrator import fit_calibration, reanchor_calibration
from .contracts import (
    Advice,
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    OpDeltaOverlay,
    StepSpec,
    Tier,
    classify_advice,
    is_finite_number,
    is_nonnegative_finite,
    is_positive_finite,
)
from .residual_calibrator import kendall_tau, spearman_rho
from .step_oracle import StepCostOracle

Fidelity = Literal["s3", "s4"]
ExpertName = Literal["physics_prior", "physics_rls", "physics_gp"]

ADAPTIVE_SCHEMA_VERSION = 1

_EDIT_KEYS: tuple[str, ...] = (
    "launch",
    "clone",
    "copy_into",
    "contiguous",
    "split_norm",
    "split_silu",
    "item",
    "synchronize",
    "graph_break",
)
_EDIT_INDEX: dict[str, int] = {k: i for i, k in enumerate(_EDIT_KEYS)}
_EXEC_MODES: tuple[str, ...] = ("prefill", "eager_decode", "graph_decode", "mixed")

# Generic uncalibrated physical prior microsecond costs per layer (or per step for sync/break)
_DEFAULT_EDIT_PRIOR_US: dict[str, dict[str, float]] = {
    "prefill": {
        "launch": 8.0,
        "clone": 20.0,
        "copy_into": 22.0,
        "contiguous": 10.0,
        "split_norm": 24.0,
        "split_silu": 26.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "eager_decode": {
        "launch": 7.5,
        "clone": 20.0,
        "copy_into": 22.0,
        "contiguous": 10.0,
        "split_norm": 22.0,
        "split_silu": 24.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "graph_decode": {
        "launch": 1.2,
        "clone": 2.0,
        "copy_into": 2.2,
        "contiguous": 0.5,
        "split_norm": 2.0,
        "split_silu": 2.5,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "mixed": {
        "launch": 6.0,
        "clone": 15.0,
        "copy_into": 16.0,
        "contiguous": 8.0,
        "split_norm": 18.0,
        "split_silu": 20.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
}


# ---------------------------------------------------------------------------
# Pure-stdlib linear algebra helpers (Cholesky with jitter recovery)
# ---------------------------------------------------------------------------


def _cholesky_decompose(matrix: Sequence[Sequence[float]]) -> list[list[float]] | None:
    """Return lower-triangular Cholesky factor L such that L @ L.T == matrix."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = lower[i]
        for j in range(i + 1):
            acc = float(matrix[i][j])
            row_j = lower[j]
            for k in range(j):
                acc -= row_i[k] * row_j[k]
            if i == j:
                if acc <= 1e-15 or not math.isfinite(acc):
                    return None
                row_i[j] = math.sqrt(acc)
            else:
                row_i[j] = acc / row_j[j]
    return lower


def _cholesky_with_jitter(matrix: Sequence[Sequence[float]]) -> list[list[float]] | None:
    n = len(matrix)
    for jitter in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
        if jitter == 0.0:
            cand = matrix
        else:
            cand = [
                [float(matrix[i][j]) + (jitter if i == j else 0.0) for j in range(n)]
                for i in range(n)
            ]
        factor = _cholesky_decompose(cand)
        if factor is not None:
            return factor
    return None


def _cholesky_solve_lower(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    n = len(rhs)
    y = [0.0] * n
    for i in range(n):
        acc = float(rhs[i])
        row = lower[i]
        for j in range(i):
            acc -= row[j] * y[j]
        y[i] = acc / row[i]
    return y


def _cholesky_solve(lower: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    y = _cholesky_solve_lower(lower, rhs)
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = y[i]
        for j in range(i + 1, n):
            acc -= lower[j][i] * x[j]
        x[i] = acc / lower[i][i]
    return x


def _deterministic_unit_hash(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


# ---------------------------------------------------------------------------
# Layer 1B: Mode-Partitioned Online Bayesian / RLS Micro-Cost Posterior
# ---------------------------------------------------------------------------


class OnlineMicroCostRLS:
    """Mode-partitioned Bayesian Recursive Least Squares for per-edit net latency costs.

    Learns per-edit net microsecond costs ``c_k`` (per layer for per-layer ops,
    per step for ``item``/``synchronize``/``graph_break``) directly from observed
    parent->candidate latency deltas during RSI, starting from physical priors or
    any pre-measured ``incremental_costs_us`` profile.
    """

    def __init__(
        self,
        *,
        forgetting: float = 0.94,
        obs_noise_ms: float = 0.12,
    ) -> None:
        self.forgetting = float(forgetting)
        self.obs_noise_ms = float(obs_noise_ms)
        self._modes: dict[str, dict[str, Any]] = {}
        for mode in _EXEC_MODES:
            self._modes[mode] = self._init_mode_state(mode)

    def _init_mode_state(
        self,
        mode: str,
        prior_us: dict[str, float] | None = None,
        tight_prior: bool = False,
    ) -> dict[str, Any]:
        defaults = _DEFAULT_EDIT_PRIOR_US.get(mode, _DEFAULT_EDIT_PRIOR_US["mixed"])
        d = len(_EDIT_KEYS)
        mu0: list[float] = []
        p_mat = [[0.0] * d for _ in range(d)]
        for i, key in enumerate(_EDIT_KEYS):
            val = float(prior_us[key]) if (prior_us and key in prior_us) else float(defaults[key])
            val = max(0.0, val)
            mu0.append(val)
            # Tighter prior variance when seeded from actual pre-measured micro-probes
            if tight_prior and prior_us and key in prior_us:
                std0 = max(0.5, 0.15 * val)
            else:
                std0 = max(4.0, 0.75 * max(val, 2.0))
            p_mat[i][i] = std0 * std0
        return {
            "mu0": list(mu0),
            "mu": list(mu0),
            "cov": p_mat,
            "updates": 0,
            "key_updates": {k: 0 for k in _EDIT_KEYS},
        }

    def seed_from_calibration(self, profile: CalibrationProfile) -> None:
        """Optionally tighten RLS priors using pre-measured ``incremental_costs_us``."""
        if not profile.incremental_costs_us:
            return
        for mode, rows in profile.incremental_costs_us.items():
            if mode not in self._modes or not rows:
                continue
            # Use median knot value across measured token shapes as initial prior center
            merged: dict[str, float] = {}
            for key in _EDIT_KEYS:
                vals = [float(r[key]) for r in rows if key in r and is_nonnegative_finite(r[key])]
                if vals:
                    vals.sort()
                    merged[key] = vals[len(vals) // 2]
            if merged and self._modes[mode]["updates"] == 0:
                self._modes[mode] = self._init_mode_state(mode, prior_us=merged, tight_prior=True)

    @staticmethod
    def build_exposure_vector(
        *,
        layer_edits: dict[str, int] | None,
        overlay: OpDeltaOverlay | None,
        num_layers: int,
    ) -> list[float]:
        """Build ms-per-(us) exposure vector aligned with ``_EDIT_KEYS``."""
        d = len(_EDIT_KEYS)
        exp = [0.0] * d
        layers_scale = max(1, int(num_layers)) / 1000.0
        step_scale = 1.0 / 1000.0

        counts: dict[str, int] = {}
        if layer_edits:
            for k, v in layer_edits.items():
                if k in _EDIT_INDEX and isinstance(v, (int, float)) and v != 0:
                    counts[k] = int(v)
        elif overlay is not None:
            measured = overlay.measured_edits()
            if measured:
                for k, v in measured.items():
                    if k in _EDIT_INDEX and v != 0:
                        counts[k] = int(v)
            else:
                if overlay.delta_kernel_launches_per_layer:
                    counts["launch"] = int(overlay.delta_kernel_launches_per_layer)
                if overlay.delta_host_syncs_per_step:
                    counts["synchronize"] = int(overlay.delta_host_syncs_per_step)
                if overlay.delta_graph_breaks_per_step:
                    counts["graph_break"] = int(overlay.delta_graph_breaks_per_step)

        for key, count in counts.items():
            idx = _EDIT_INDEX[key]
            # Per-step syncs/breaks scale once per step if not sourced from per-layer edits
            if key == "graph_break":
                exp[idx] = float(count) * step_scale
            elif key in ("item", "synchronize") and not layer_edits:
                exp[idx] = float(count) * step_scale
            else:
                exp[idx] = float(count) * layers_scale
        return exp

    def has_signal(self, exposure: Sequence[float]) -> bool:
        return any(abs(x) > 1e-12 for x in exposure)

    def predict(
        self,
        *,
        exec_mode: str,
        phys_delta: float,
        parent_ms: float,
        exposure: Sequence[float],
        pure_edit: bool = False,
    ) -> tuple[float, float, int]:
        """Return ``(rls_relative_change, rls_sigma_rel, mode_updates)``."""
        mode = exec_mode if exec_mode in self._modes else "mixed"
        st = self._modes[mode]
        updates = int(st["updates"])
        if not self.has_signal(exposure) or not is_positive_finite(parent_ms):
            return float(phys_delta), 0.0, updates

        mu0 = st["mu0"]
        mu = st["mu"]
        cov = st["cov"]
        prior_ms = sum(e * c for e, c in zip(exposure, mu0))
        post_ms = sum(e * c for e, c in zip(exposure, mu))
        # Posterior variance e^T P e (in ms^2)
        var_ms2 = 0.0
        d = len(_EDIT_KEYS)
        for i in range(d):
            ei = exposure[i]
            if ei == 0.0:
                continue
            row = cov[i]
            for j in range(d):
                ej = exposure[j]
                if ej != 0.0:
                    var_ms2 += ei * row[j] * ej
        denom_ms = max(1e-4, float(parent_ms))
        sigma_rel = math.sqrt(max(0.0, var_ms2)) / denom_ms
        if pure_edit and updates > 0:
            rls_rel = post_ms / denom_ms
        else:
            rls_rel = float(phys_delta) + (post_ms - prior_ms) / denom_ms
        return rls_rel, sigma_rel, updates

    def update(
        self,
        *,
        exec_mode: str,
        phys_delta: float,
        actual_delta: float,
        parent_ms: float,
        exposure: Sequence[float],
        weight: float = 1.0,
        pure_edit: bool = False,
    ) -> bool:
        """Apply one RLS posterior update from observed parent->candidate latency delta."""
        if not self.has_signal(exposure) or not is_positive_finite(parent_ms):
            return False
        if not (is_finite_number(phys_delta) and is_finite_number(actual_delta)):
            return False
        mode = exec_mode if exec_mode in self._modes else "mixed"
        st = self._modes[mode]
        mu0: list[float] = st["mu0"]
        mu: list[float] = st["mu"]
        cov: list[list[float]] = st["cov"]
        d = len(_EDIT_KEYS)

        prior_ms = sum(e * c for e, c in zip(exposure, mu0))
        if pure_edit:
            obs_ms = float(actual_delta) * float(parent_ms)
        else:
            obs_ms = prior_ms + (float(actual_delta) - float(phys_delta)) * float(parent_ms)
        pred_ms = sum(e * c for e, c in zip(exposure, mu))
        innovation = obs_ms - pred_ms

        # Adaptive observation variance scales with parent_ms (min 1.5% of parent_ms)
        eff_noise_ms = max(self.obs_noise_ms, 0.015 * float(parent_ms))
        r_var = (eff_noise_ms * eff_noise_ms) / max(0.05, float(weight))

        pe = [sum(cov[i][j] * exposure[j] for j in range(d)) for i in range(d)]
        denom = self.forgetting * r_var + sum(exposure[i] * pe[i] for i in range(d))
        if denom <= 1e-15 or not math.isfinite(denom):
            return False
        gain = [pe[i] / denom for i in range(d)]

        # Update mean with physical non-negativity projection
        for i in range(d):
            updated = mu[i] + gain[i] * innovation
            mu[i] = max(0.0, min(5000.0, updated))

        # Joseph-stabilized covariance update with forgetting factor & ceiling
        inv_lam = 1.0 / max(0.75, min(1.0, self.forgetting))
        new_cov = [[0.0] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                val = inv_lam * (cov[i][j] - gain[i] * pe[j])
                new_cov[i][j] = val
        # Symmetrize and clamp diagonal variance to stay bounded
        for i in range(d):
            for j in range(i, d):
                sym = 0.5 * (new_cov[i][j] + new_cov[j][i])
                new_cov[i][j] = sym
                new_cov[j][i] = sym
            max_var = max(100.0, (2.0 * max(mu0[i], 10.0)) ** 2)
            new_cov[i][i] = max(1e-4, min(max_var, new_cov[i][i]))

        st["cov"] = new_cov
        st["updates"] = int(st["updates"]) + 1
        for i, key in enumerate(_EDIT_KEYS):
            if abs(exposure[i]) > 1e-12:
                st["key_updates"][key] = int(st["key_updates"].get(key, 0)) + 1
        return True

    def inflate_on_regime_shift(self, factor: float = 1.25) -> None:
        """Gently widen posterior covariance after a parent promotion so RLS adapts faster."""
        mult = max(1.0, min(2.0, float(factor)))
        d = len(_EDIT_KEYS)
        for st in self._modes.values():
            mu0 = st["mu0"]
            cov = st["cov"]
            for i in range(d):
                max_var = max(100.0, (2.0 * max(mu0[i], 10.0)) ** 2)
                for j in range(d):
                    cov[i][j] *= mult
                cov[i][i] = min(max_var, cov[i][i])

    def learned_costs_us(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for mode, st in self._modes.items():
            if st["updates"] > 0:
                out[mode] = {
                    key: round(st["mu"][i], 4)
                    for i, key in enumerate(_EDIT_KEYS)
                    if st["key_updates"].get(key, 0) > 0
                }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "forgetting": self.forgetting,
            "obs_noise_ms": self.obs_noise_ms,
            "modes": {
                mode: {
                    "mu0": list(st["mu0"]),
                    "mu": list(st["mu"]),
                    "cov": [list(row) for row in st["cov"]],
                    "updates": int(st["updates"]),
                    "key_updates": dict(st["key_updates"]),
                }
                for mode, st in self._modes.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineMicroCostRLS:
        obj = cls(
            forgetting=float(data.get("forgetting", 0.94)),
            obs_noise_ms=float(data.get("obs_noise_ms", 0.12)),
        )
        raw_modes = data.get("modes", {})
        for mode in _EXEC_MODES:
            if mode in raw_modes:
                st = raw_modes[mode]
                obj._modes[mode] = {
                    "mu0": [float(x) for x in st["mu0"]],
                    "mu": [float(x) for x in st["mu"]],
                    "cov": [[float(x) for x in row] for row in st["cov"]],
                    "updates": int(st.get("updates", 0)),
                    "key_updates": {str(k): int(v) for k, v in st.get("key_updates", {}).items()},
                }
        return obj


# ---------------------------------------------------------------------------
# Layer 2: Pure-Stdlib Per-Track Physics-Prior Gaussian Process
# ---------------------------------------------------------------------------


class _SingleGP:
    """Compact RBF + linear Gaussian Process over residual deltas ``r = actual - phys``."""

    def __init__(
        self,
        *,
        lengthscale: float = 1.6,
        signal_std: float = 0.08,
        linear_std: float = 0.04,
        noise_std: float = 0.025,
    ) -> None:
        self.lengthscale = float(lengthscale)
        self.signal_std = float(signal_std)
        self.linear_std = float(linear_std)
        self.noise_std = float(noise_std)
        self.feature_names: list[str] = []
        self.means: list[float] = []
        self.stds: list[float] = []
        self.x_norm: list[list[float]] = []
        self.lower: list[list[float]] | None = None
        self.alpha: list[float] = []
        self.mean_r: float = 0.0
        self.n_points: int = 0

    def _kernel(self, a: Sequence[float], b: Sequence[float]) -> float:
        d = max(1, len(a))
        sq_dist = 0.0
        dot = 0.0
        for ai, bi in zip(a, b):
            diff = ai - bi
            sq_dist += diff * diff
            dot += ai * bi
        inv_2l2 = 1.0 / (2.0 * self.lengthscale * self.lengthscale * max(1.0, math.sqrt(d)))
        rbf = (self.signal_std * self.signal_std) * math.exp(-sq_dist * inv_2l2)
        lin = (self.linear_std * self.linear_std) * (dot / float(d))
        return rbf + lin

    def fit(
        self,
        raw_features: Sequence[dict[str, float]],
        residuals: Sequence[float],
        weights: Sequence[float],
    ) -> bool:
        n = len(residuals)
        self.n_points = n
        if n < 3:
            self.lower = None
            return False

        feat_set: set[str] = set()
        for f in raw_features:
            feat_set.update(f.keys())
        names = sorted(feat_set)
        d = len(names)
        w_sum = sum(max(1e-4, float(w)) for w in weights)

        # Weighted mean residual
        mean_r = sum(max(1e-4, float(w)) * float(r) for r, w in zip(residuals, weights)) / w_sum

        # Weighted feature standardization
        means = [0.0] * d
        for f, w in zip(raw_features, weights):
            wf = max(1e-4, float(w)) / w_sum
            for j, name in enumerate(names):
                means[j] += wf * float(f.get(name, 0.0))

        stds = [0.0] * d
        for f, w in zip(raw_features, weights):
            wf = max(1e-4, float(w)) / w_sum
            for j, name in enumerate(names):
                diff = float(f.get(name, 0.0)) - means[j]
                stds[j] += wf * diff * diff
        stds = [math.sqrt(v) if v > 1e-12 else 1.0 for v in stds]

        x_norm = [
            [(float(f.get(name, 0.0)) - means[j]) / stds[j] for j, name in enumerate(names)]
            for f in raw_features
        ]

        # Build Gram matrix K + diag(noise^2 / w_i)
        base_noise_var = self.noise_std * self.noise_std
        gram = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = x_norm[i]
            for j in range(i, n):
                kval = self._kernel(xi, x_norm[j])
                gram[i][j] = kval
                gram[j][i] = kval
            wi = max(0.05, float(weights[i]))
            gram[i][i] += base_noise_var / wi

        lower = _cholesky_with_jitter(gram)
        if lower is None:
            self.lower = None
            return False

        centered_r = [float(r) - mean_r for r in residuals]
        alpha = _cholesky_solve(lower, centered_r)

        self.feature_names = names
        self.means = means
        self.stds = stds
        self.x_norm = x_norm
        self.lower = lower
        self.alpha = alpha
        self.mean_r = mean_r
        return True

    def predict(self, features: dict[str, float]) -> tuple[float, float] | None:
        if self.lower is None or not self.x_norm:
            return None
        z = [
            (float(features.get(name, 0.0)) - self.means[j]) / self.stds[j]
            for j, name in enumerate(self.feature_names)
        ]
        k_star = [self._kernel(z, xi) for xi in self.x_norm]
        mean = self.mean_r + sum(k * a for k, a in zip(k_star, self.alpha))
        v = _cholesky_solve_lower(self.lower, k_star)
        k_self = self._kernel(z, z)
        epistemic_var = max(0.0, k_self - sum(vi * vi for vi in v))
        total_std = math.sqrt(epistemic_var + self.noise_std * self.noise_std)
        return mean, total_std


# ---------------------------------------------------------------------------
# Layer 3: Multi-Fidelity S3->S4 Bridge & Empirical Effect Memory
# ---------------------------------------------------------------------------


class MultiFidelityBridge:
    """Online regularized linear calibration mapping S3 deltas into S4 latency-change scale."""

    def __init__(self, *, ridge: float = 0.02) -> None:
        self.ridge = float(ridge)
        self._pairs: list[tuple[float, float]] = []
        self.slope: float = 1.0
        self.intercept: float = 0.0

    def add_pair(self, s3_rel: float, s4_rel: float) -> None:
        if not (is_finite_number(s3_rel) and is_finite_number(s4_rel)):
            return
        self._pairs.append((float(s3_rel), float(s4_rel)))
        if len(self._pairs) > 128:
            self._pairs = self._pairs[-128:]
        self._refit()

    def _refit(self) -> None:
        n = len(self._pairs)
        if n < 2:
            self.slope = 1.0
            self.intercept = 0.0
            return
        # Shrink slope toward 1.0 (scaled to relative-change variance) and intercept toward 0.0
        slope_reg = max(1e-4, self.ridge)
        intercept_reg = max(0.25, self.ridge * 10.0)
        s_xx = slope_reg
        s_x = 0.0
        s_xy = slope_reg * 1.0
        s_y = 0.0
        n_eff = float(n) + intercept_reg
        for x, y in self._pairs:
            s_xx += x * x
            s_x += x
            s_xy += x * y
            s_y += y
        det = s_xx * n_eff - s_x * s_x
        if abs(det) <= 1e-12:
            self.slope = 1.0
            self.intercept = 0.0
            return
        slope = (n_eff * s_xy - s_x * s_y) / det
        intercept = (s_xx * s_y - s_x * s_xy) / det
        self.slope = max(0.4, min(2.0, slope))
        self.intercept = max(-0.15, min(0.15, intercept))

    def map_s3_to_s4(self, s3_rel: float) -> float:
        return self.slope * float(s3_rel) + self.intercept

    def to_dict(self) -> dict[str, Any]:
        return {
            "ridge": self.ridge,
            "slope": self.slope,
            "intercept": self.intercept,
            "pairs": [[a, b] for a, b in self._pairs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiFidelityBridge:
        obj = cls(ridge=float(data.get("ridge", 0.02)))
        obj._pairs = [(float(p[0]), float(p[1])) for p in data.get("pairs", [])]
        obj.slope = float(data.get("slope", 1.0))
        obj.intercept = float(data.get("intercept", 0.0))
        return obj


class EmpiricalEffectMemory:
    """Structured empirical effect ledger keyed by ``(track, regime, edit_signature)``."""

    def __init__(self, *, decay: float = 0.90) -> None:
        self.decay = float(decay)
        self._entries: dict[str, dict[str, Any]] = {}

    @staticmethod
    def make_key(track: str, regime: str, edit_signature: str) -> str:
        return f"{track}|{regime}|{edit_signature}"

    def record(
        self,
        *,
        track: str,
        regime: str,
        edit_signature: str,
        actual_rel: float,
        is_cliff: bool = False,
    ) -> None:
        if not edit_signature or not is_finite_number(actual_rel):
            return
        key = self.make_key(track, regime, edit_signature)
        val = float(actual_rel)
        entry = self._entries.get(key)
        if entry is None:
            self._entries[key] = {
                "count": 1,
                "w_sum": 1.0,
                "mean": val,
                "m2": 0.0,
                "min_rel": val,
                "max_rel": val,
                "cliff_hits": int(is_cliff),
            }
            return
        old_w = float(entry["w_sum"]) * self.decay
        new_w = old_w + 1.0
        old_mean = float(entry["mean"])
        new_mean = (old_w * old_mean + val) / new_w
        old_m2 = float(entry["m2"]) * self.decay
        new_m2 = old_m2 + (val - old_mean) * (val - new_mean)
        entry["count"] = int(entry["count"]) + 1
        entry["w_sum"] = new_w
        entry["mean"] = new_mean
        entry["m2"] = max(0.0, new_m2)
        entry["min_rel"] = min(float(entry["min_rel"]), val)
        entry["max_rel"] = max(float(entry["max_rel"]), val)
        entry["cliff_hits"] = int(entry["cliff_hits"]) + int(is_cliff)

    def lookup(self, *, track: str, regime: str, edit_signature: str) -> dict[str, Any] | None:
        if not edit_signature:
            return None
        key = self.make_key(track, regime, edit_signature)
        entry = self._entries.get(key)
        if entry is None:
            return None
        w_sum = max(1e-9, float(entry["w_sum"]))
        std = math.sqrt(max(0.0, float(entry["m2"]) / w_sum))
        return {
            "key": key,
            "count": int(entry["count"]),
            "mean_rel": float(entry["mean"]),
            "std_rel": std,
            "best_observed_rel": float(entry["min_rel"]),
            "worst_observed_rel": float(entry["max_rel"]),
            "cliff_hits": int(entry["cliff_hits"]),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "entries": {k: dict(v) for k, v in self._entries.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmpiricalEffectMemory:
        obj = cls(decay=float(data.get("decay", 0.90)))
        obj._entries = {str(k): dict(v) for k, v in data.get("entries", {}).items()}
        return obj


# ---------------------------------------------------------------------------
# Unified 4-Layer Adaptive Online S1 Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptivePrediction:
    """Output of ``AdaptiveS1Engine.predict`` combining L1-L4 signals."""

    relative_change: float
    phys_relative_change: float
    rls_relative_change: float
    gp_relative_change: float
    uncertainty: float
    lower_bound: float
    upper_bound: float
    aci_quantile: float
    active_expert: ExpertName
    advice: Advice
    audit_sampled: bool
    audit_propensity: float | None
    expert_scores: dict[str, Any] = field(default_factory=dict)
    empirical_hint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptiveS1Engine:
    """Closed-loop online calibration engine that sharpens S1 throughout an RSI run.

    Workflow per RSI campaign:
    1. Start from generic base ``CalibrationProfile`` (or optional offline prior).
    2. ``calibrate_baseline(...)``: anchors the base physics model on real baseline
       measurements (+ optional Kineto hotspot shares & automatic eager floor).
    3. Before each candidate runs S3/S4: ``predict(...)`` produces calibrated
       relative change, epistemic uncertainty, conservative interval bounds,
       active expert route, and optional shadow audit flag.
    4. After each candidate gets measured (S3 or S4): ``observe(...)`` updates
       L1 (lineage-weighted physics + RLS micro-costs), L2 (per-track GP),
       L3 (multi-fidelity bridge + empirical effect memory), and L4 (ACI safety
       quantile + online expert router).
    """

    def __init__(
        self,
        *,
        base_calibration: CalibrationProfile | None = None,
        noise: float = 0.03,
        aci_alpha: float = 0.05,
        aci_step: float = 0.015,
        lcb_z: float = 1.0,
        audit_rate: float = 0.08,
        recency_decay: float = 0.94,
        lineage_decay: float = 0.85,
        epoch_decay: float = 0.80,
        max_observations: int = 160,
        max_anchors: int = 128,
        router_window: int = 24,
    ) -> None:
        self.noise = float(noise)
        self.aci_alpha = float(aci_alpha)
        self.aci_step = float(aci_step)
        self.lcb_z = float(lcb_z)
        self.audit_rate = max(0.0, min(0.25, float(audit_rate)))
        self.recency_decay = float(recency_decay)
        self.lineage_decay = float(lineage_decay)
        self.epoch_decay = float(epoch_decay)
        self.max_observations = int(max_observations)
        self.max_anchors = int(max_anchors)
        self.router_window = int(router_window)

        self.baseline_calibration: CalibrationProfile = base_calibration or CalibrationProfile()
        self.live_calibration: CalibrationProfile = self.baseline_calibration

        # Lineage & regime state
        self.round_counter: int = 0
        self.regime_epoch: int = 0
        self.lineage_head_id: str | None = None
        self.lineage_parents: dict[str, str | None] = {}

        # L1 state
        self._anchor_records: list[dict[str, Any]] = []
        self.rls = OnlineMicroCostRLS()
        self.rls.seed_from_calibration(self.live_calibration)

        # L2 observations & GP cache (rebuilt lazily on demand / after observe)
        self._observations: list[dict[str, Any]] = []
        self._gp_dirty: bool = True
        self._global_gp: _SingleGP = _SingleGP()
        self._track_gps: dict[str, _SingleGP] = {}

        # L3 state
        self.fidelity_bridge = MultiFidelityBridge()
        self.effect_memory = EmpiricalEffectMemory()
        self._s3_cache: dict[str, float] = {}  # attempt_id -> s3_rel for S3->S4 pairing

        # L4 safety & routing state
        self.aci_quantile: float = max(0.015, float(noise) * 0.8)
        self._router_history: list[dict[str, Any]] = []
        self.active_expert: ExpertName = "physics_prior"
        self.expert_summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Lineage distance helpers
    # ------------------------------------------------------------------

    def _register_lineage(self, attempt_id: str, parent_id: str | None) -> None:
        if attempt_id:
            self.lineage_parents.setdefault(attempt_id, parent_id)
            if self.lineage_head_id is None:
                self.lineage_head_id = parent_id or attempt_id

    def lineage_distance(self, node_a: str | None, node_b: str | None) -> int:
        """Graph distance between two attempts in the RSI parent tree."""
        if not node_a or not node_b or node_a == node_b:
            return 0
        anc_a: dict[str, int] = {}
        cur: str | None = node_a
        depth = 0
        while cur and cur not in anc_a and depth < 64:
            anc_a[cur] = depth
            cur = self.lineage_parents.get(cur)
            depth += 1
        cur = node_b
        depth = 0
        seen: set[str] = set()
        while cur and cur not in seen and depth < 64:
            if cur in anc_a:
                return anc_a[cur] + depth
            seen.add(cur)
            cur = self.lineage_parents.get(cur)
            depth += 1
        return 4

    def _sample_weight(
        self,
        *,
        round_idx: int,
        regime_epoch: int,
        attempt_id: str | None,
        base_weight: float = 1.0,
    ) -> float:
        age = max(0, self.round_counter - int(round_idx))
        epoch_gap = max(0, self.regime_epoch - int(regime_epoch))
        dist = self.lineage_distance(attempt_id, self.lineage_head_id)
        w = (
            float(base_weight)
            * (self.recency_decay ** age)
            * (self.lineage_decay ** dist)
            * (self.epoch_decay ** epoch_gap)
        )
        return max(0.05, min(6.0, w))

    # ------------------------------------------------------------------
    # Baseline Initial Calibration (Stage 0 -> Baseline Anchoring)
    # ------------------------------------------------------------------

    def calibrate_baseline(
        self,
        oracle: StepCostOracle,
        anchors: Sequence[AnchorSample],
        *,
        baseline_attempt_id: str = "baseline",
        kineto_hotspots: dict[str, float] | None = None,
        ridge: float = 1e-4,
        auto_eager_floor: bool = True,
    ) -> CalibrationProfile:
        """Anchor the generic base physics model using baseline measurements."""
        self._register_lineage(baseline_attempt_id, None)
        self.lineage_head_id = baseline_attempt_id

        if not anchors:
            if kineto_hotspots:
                self.baseline_calibration = CalibrationProfile(
                    alpha_host_ms=self.baseline_calibration.alpha_host_ms,
                    beta_compute=self.baseline_calibration.beta_compute,
                    beta_memory=self.baseline_calibration.beta_memory,
                    beta_comm=self.baseline_calibration.beta_comm,
                    launch_overhead_us=self.baseline_calibration.launch_overhead_us,
                    status=self.baseline_calibration.status,
                    anchor_count=self.baseline_calibration.anchor_count,
                    loo_mape=self.baseline_calibration.loo_mape,
                    fit_mape=self.baseline_calibration.fit_mape,
                    anchors_digest=self.baseline_calibration.anchors_digest,
                    hotspot_shares=dict(kineto_hotspots),
                    eager_baseline_floor_ms=self.baseline_calibration.eager_baseline_floor_ms,
                    incremental_costs_us=dict(self.baseline_calibration.incremental_costs_us),
                    incremental_target=dict(self.baseline_calibration.incremental_target),
                )
                self.live_calibration = self.baseline_calibration
            return self.live_calibration

        profile = fit_calibration(
            oracle,
            anchors,
            ridge=ridge,
            hotspot_shares=kineto_hotspots or (self.baseline_calibration.hotspot_shares or None),
            auto_eager_floor=auto_eager_floor,
            incremental_costs_us=dict(self.baseline_calibration.incremental_costs_us) or None,
            incremental_target=dict(self.baseline_calibration.incremental_target) or None,
        )
        self.baseline_calibration = profile
        self.live_calibration = profile
        self.rls.seed_from_calibration(profile)

        # Retain baseline anchors as epoch-0 records so later re-anchoring preserves coverage
        for anchor in anchors:
            self._anchor_records.append(
                {
                    "anchor": anchor.to_dict(),
                    "attempt_id": baseline_attempt_id,
                    "round_idx": 0,
                    "regime_epoch": 0,
                    "base_weight": float(anchor.weight),
                }
            )
        if len(self._anchor_records) > self.max_anchors:
            self._anchor_records = self._anchor_records[-self.max_anchors :]
        return self.live_calibration

    # ------------------------------------------------------------------
    # L2 GP lazy refit
    # ------------------------------------------------------------------

    def _ensure_gps_fitted(self) -> None:
        if not self._gp_dirty:
            return
        self._gp_dirty = False
        self._global_gp = _SingleGP()
        self._track_gps = {}
        if len(self._observations) < 3:
            return

        feats: list[dict[str, float]] = []
        resids: list[float] = []
        weights: list[float] = []
        by_track: dict[str, tuple[list[dict[str, float]], list[float], list[float]]] = {}

        for obs in self._observations:
            w = self._sample_weight(
                round_idx=obs["round_idx"],
                regime_epoch=obs["regime_epoch"],
                attempt_id=obs.get("attempt_id"),
                base_weight=obs.get("sample_weight", 1.0),
            )
            f = obs["features"]
            r = float(obs["actual_delta"]) - float(obs["phys_delta"])
            feats.append(f)
            resids.append(r)
            weights.append(w)

            tr = str(obs.get("track", "config"))
            bucket = by_track.setdefault(tr, ([], [], []))
            bucket[0].append(f)
            bucket[1].append(r)
            bucket[2].append(w)

        self._global_gp.fit(feats, resids, weights)
        for tr, (tf, tr_vals, tw) in by_track.items():
            if len(tr_vals) >= 3:
                gp = _SingleGP()
                if gp.fit(tf, tr_vals, tw):
                    self._track_gps[tr] = gp

    def _predict_gp(
        self,
        *,
        track: str,
        phys_delta: float,
        features: dict[str, float],
    ) -> tuple[float, float]:
        self._ensure_gps_fitted()
        global_pred = self._global_gp.predict(features)
        track_gp = self._track_gps.get(track)
        track_pred = track_gp.predict(features) if track_gp is not None else None

        if track_pred is None and global_pred is None:
            prior_sigma = max(0.08, self.live_calibration.loo_mape or self.live_calibration.fit_mape or 0.12)
            return float(phys_delta), prior_sigma
        if track_pred is None:
            assert global_pred is not None
            return float(phys_delta) + global_pred[0], global_pred[1]
        if global_pred is None:
            return float(phys_delta) + track_pred[0], track_pred[1]

        # Hierarchical shrinkage between track-specialized GP and global GP
        n_t = track_gp.n_points if track_gp is not None else 0
        tau = float(n_t) / (float(n_t) + 5.0)
        mean_r = tau * track_pred[0] + (1.0 - tau) * global_pred[0]
        var_r = (
            tau * (track_pred[1] ** 2)
            + (1.0 - tau) * (global_pred[1] ** 2)
            + tau * (1.0 - tau) * ((track_pred[0] - global_pred[0]) ** 2)
        )
        return float(phys_delta) + mean_r, math.sqrt(max(1e-8, var_r))

    # ------------------------------------------------------------------
    # L4 Rolling Expert Router
    # ------------------------------------------------------------------

    def _refresh_router(self) -> None:
        window = self._router_history[-self.router_window :]
        if not window:
            self.active_expert = "physics_prior"
            self.expert_summary = {}
            return

        scores: dict[str, dict[str, Any]] = {}
        for name in ("physics_prior", "physics_rls", "physics_gp"):
            preds: list[float] = []
            actuals: list[float] = []
            ws: list[float] = []
            false_prunes = 0
            true_improvements = 0
            abs_err_w = 0.0
            fp_pen_w = 0.0
            w_total = 0.0

            for rec in window:
                pred = rec["experts"].get(name)
                if pred is None or not is_finite_number(pred):
                    continue
                actual = float(rec["actual_delta"])
                w = self._sample_weight(
                    round_idx=rec["round_idx"],
                    regime_epoch=rec["regime_epoch"],
                    attempt_id=rec.get("attempt_id"),
                    base_weight=rec.get("weight", 1.0),
                )
                p = float(pred)
                preds.append(p)
                actuals.append(actual)
                ws.append(w)
                abs_err_w += w * abs(p - actual)
                w_total += w

                actual_adv = classify_advice(actual, self.noise)
                pred_adv = classify_advice(p, self.noise)
                if actual_adv == "improvement":
                    true_improvements += 1
                    if pred_adv == "regression":
                        false_prunes += 1
                        fp_pen_w += w * (abs(p - actual) + self.noise)

            if not preds or w_total <= 0.0:
                continue
            mae = abs_err_w / w_total
            asym_loss = mae + 2.5 * (fp_pen_w / w_total)
            fpr = (false_prunes / true_improvements) if true_improvements > 0 else 0.0
            rho = spearman_rho(preds, actuals) if len(preds) >= 4 else None
            tau = kendall_tau(preds, actuals) if len(preds) >= 4 else None
            scores[name] = {
                "samples": len(preds),
                "weighted_mae": mae,
                "asymmetric_loss": asym_loss,
                "false_prunes": false_prunes,
                "false_prune_rate": fpr,
                "spearman_rho": rho,
                "kendall_tau": tau,
            }

        self.expert_summary = scores
        prior = scores.get("physics_prior")
        if prior is None:
            self.active_expert = "physics_prior"
            return

        best_name: ExpertName = "physics_prior"
        best_loss = float(prior["asymmetric_loss"])
        prior_fpr = float(prior["false_prune_rate"])

        for cand_name, min_n in (("physics_rls", 3), ("physics_gp", 8)):
            st = scores.get(cand_name)
            if st is None or st["samples"] < min_n:
                continue
            # Safety gate: never route to an expert with worse false-prune risk or broken rank correlation
            if st["false_prune_rate"] > max(0.10, prior_fpr + 1e-9):
                continue
            if st["samples"] >= 6 and st["spearman_rho"] is not None and st["spearman_rho"] < 0.40:
                continue
            if st["asymmetric_loss"] < best_loss * 0.98:
                best_loss = float(st["asymmetric_loss"])
                best_name = cand_name  # type: ignore[assignment]

        self.active_expert = best_name

    # ------------------------------------------------------------------
    # Prediction & Observation Closed Loop
    # ------------------------------------------------------------------

    def predict(
        self,
        *,
        phys_delta: float,
        track: str,
        features: dict[str, float] | None = None,
        parent_ms: float | None = None,
        exec_mode: str = "prefill",
        layer_edits: dict[str, int] | None = None,
        overlay: OpDeltaOverlay | None = None,
        num_layers: int = 1,
        regime: str = "unknown",
        edit_signature: str = "",
        attempt_id: str = "",
        has_tier_a_cliff: bool = False,
        pure_tier_c: bool = False,
    ) -> AdaptivePrediction:
        """Produce a calibrated, uncertainty-bounded S1 prediction across L1-L4."""
        if not is_finite_number(phys_delta):
            raise ValueError(f"phys_delta must be finite, got {phys_delta!r}")
        base = float(phys_delta)
        feats = {
            str(k): float(v)
            for k, v in (features or {}).items()
            if is_finite_number(v)
        }
        feats.setdefault("phys_relative_change", base)

        exposure = self.rls.build_exposure_vector(
            layer_edits=layer_edits, overlay=overlay, num_layers=num_layers
        )
        eff_parent_ms = float(parent_ms) if is_positive_finite(parent_ms) else 10.0

        # Expert 1: refreshed physics prior (avoid double-counting noise deadband in sigma)
        cal_mape = (
            self.live_calibration.loo_mape
            if self.live_calibration.loo_mape is not None
            else self.live_calibration.fit_mape
        )
        prior_sigma = max(0.005, float(cal_mape)) if cal_mape is not None else 0.10

        # Expert 2: physics + L1 RLS micro-cost posterior
        pure_edit = bool(layer_edits) and track in ("graph", "kernel")
        rls_rel, rls_sigma_raw, rls_updates = self.rls.predict(
            exec_mode=exec_mode,
            phys_delta=base,
            parent_ms=eff_parent_ms,
            exposure=exposure,
            pure_edit=pure_edit,
        )
        rls_sigma = (
            max(self.noise * 0.5, rls_sigma_raw)
            if (rls_updates > 0 and self.rls.has_signal(exposure))
            else prior_sigma
        )

        # Expert 3: physics + L2 per-track GP
        gp_rel, gp_sigma = self._predict_gp(track=track, phys_delta=base, features=feats)

        # Select active expert (with per-candidate applicability check for RLS)
        chosen_expert: ExpertName = self.active_expert
        if chosen_expert == "physics_rls" and (rls_updates == 0 or not self.rls.has_signal(exposure)):
            chosen_expert = "physics_gp" if self._global_gp.lower is not None and self.expert_summary.get("physics_gp", {}).get("samples", 0) >= 8 else "physics_prior"

        if chosen_expert == "physics_gp":
            pred_rel, sigma_eff = gp_rel, gp_sigma
        elif chosen_expert == "physics_rls":
            pred_rel, sigma_eff = rls_rel, rls_sigma
        else:
            pred_rel, sigma_eff = base, prior_sigma

        # L3 empirical effect memory lookup
        empirical_hint = self.effect_memory.lookup(
            track=track, regime=regime, edit_signature=edit_signature
        )

        # L4 Conservative LCB Interval Pruning + ACI safety margin
        half_width = self.lcb_z * sigma_eff + self.aci_quantile
        lower_bound = pred_rel - half_width
        upper_bound = pred_rel + half_width

        if has_tier_a_cliff:
            advice: Advice = "regression"
            if pred_rel < base:
                pred_rel = base
        elif pure_tier_c and chosen_expert == "physics_prior":
            advice = "unknown"
        elif lower_bound > self.noise:
            # Optimistic lower bound is STILL strictly worse than noise -> safe regression prune
            advice = "regression"
        elif pred_rel < -self.noise and (pred_rel + 0.5 * sigma_eff) < 0.0:
            advice = "improvement"
        else:
            advice = "unknown"

        # Deterministic borderline Shadow Audit Sampling (anti-selection-bias)
        audit_sampled = False
        audit_propensity: float | None = None
        if (
            advice == "regression"
            and not has_tier_a_cliff
            and self.audit_rate > 0.0
            and pred_rel <= self.noise + 3.0 * max(self.noise, half_width)
        ):
            u = _deterministic_unit_hash(f"{attempt_id}:{self.regime_epoch}:{track}")
            if u < self.audit_rate:
                audit_sampled = True
                audit_propensity = self.audit_rate

        return AdaptivePrediction(
            relative_change=pred_rel,
            phys_relative_change=base,
            rls_relative_change=rls_rel,
            gp_relative_change=gp_rel,
            uncertainty=sigma_eff,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            aci_quantile=self.aci_quantile,
            active_expert=chosen_expert,
            advice=advice,
            audit_sampled=audit_sampled,
            audit_propensity=audit_propensity,
            expert_scores=dict(self.expert_summary),
            empirical_hint=empirical_hint,
        )

    def observe(
        self,
        *,
        attempt_id: str,
        parent_id: str | None,
        track: str,
        phys_delta: float,
        actual_delta: float,
        features: dict[str, float] | None = None,
        fidelity: Fidelity = "s4",
        parent_ms: float | None = None,
        exec_mode: str = "prefill",
        layer_edits: dict[str, int] | None = None,
        overlay: OpDeltaOverlay | None = None,
        num_layers: int = 1,
        regime: str = "unknown",
        edit_signature: str = "",
        is_cliff: bool = False,
        promoted: bool = False,
        audit_propensity: float | None = None,
        measured_anchors: Sequence[AnchorSample] | None = None,
        kineto_hotspots: dict[str, float] | None = None,
        base_oracle: StepCostOracle | None = None,
    ) -> dict[str, Any]:
        """Ingest one measured candidate result (S3 or S4) and update L1-L4 online."""
        if not (is_finite_number(phys_delta) and is_finite_number(actual_delta)):
            raise ValueError("phys_delta and actual_delta must be finite numbers")

        self.round_counter += 1
        self._register_lineage(attempt_id, parent_id)

        feats = {
            str(k): float(v)
            for k, v in (features or {}).items()
            if is_finite_number(v)
        }
        feats.setdefault("phys_relative_change", float(phys_delta))

        # L3 Multi-fidelity S3->S4 pairing & scaling
        target_delta = float(actual_delta)
        fidelity_weight = 1.0
        if fidelity == "s3":
            self._s3_cache[attempt_id] = target_delta
            target_delta = self.fidelity_bridge.map_s3_to_s4(target_delta)
            fidelity_weight = 0.55
        elif attempt_id in self._s3_cache:
            self.fidelity_bridge.add_pair(self._s3_cache.pop(attempt_id), target_delta)

        # Anti-selection-bias IPW weighting for audited rejections
        ipw = 1.0
        if audit_propensity is not None and is_positive_finite(audit_propensity):
            ipw = min(4.0, 1.0 / float(audit_propensity))
        sample_weight = fidelity_weight * ipw

        # Evaluate honest PRE-UPDATE predictions of all 3 experts BEFORE mutating state!
        pre = self.predict(
            phys_delta=phys_delta,
            track=track,
            features=feats,
            parent_ms=parent_ms,
            exec_mode=exec_mode,
            layer_edits=layer_edits,
            overlay=overlay,
            num_layers=num_layers,
            regime=regime,
            edit_signature=edit_signature,
            attempt_id=attempt_id,
            has_tier_a_cliff=is_cliff,
        )

        # Record honest online router sample (prefer full S4; include S3 with lower weight)
        self._router_history.append(
            {
                "round_idx": self.round_counter,
                "regime_epoch": self.regime_epoch,
                "attempt_id": attempt_id,
                "track": track,
                "fidelity": fidelity,
                "weight": sample_weight,
                "actual_delta": target_delta,
                "active_expert": pre.active_expert,
                "active_pred": pre.relative_change,
                "experts": {
                    "physics_prior": pre.phys_relative_change,
                    "physics_rls": pre.rls_relative_change,
                    "physics_gp": pre.gp_relative_change,
                },
            }
        )
        if len(self._router_history) > max(self.router_window * 4, 96):
            self._router_history = self._router_history[-max(self.router_window * 4, 96) :]

        # L4 Adaptive Conformal Inference (one-sided false-prune error: predicted worse than actual)
        one_sided_err = pre.relative_change - target_delta
        if one_sided_err > self.aci_quantile:
            self.aci_quantile = min(0.25, self.aci_quantile + self.aci_step * (1.0 - self.aci_alpha))
        else:
            self.aci_quantile = max(0.005, self.aci_quantile - self.aci_step * self.aci_alpha)

        # L1B Update RLS micro-cost posterior
        exposure = self.rls.build_exposure_vector(
            layer_edits=layer_edits, overlay=overlay, num_layers=num_layers
        )
        eff_parent_ms = float(parent_ms) if is_positive_finite(parent_ms) else 10.0
        pure_edit = bool(layer_edits) and track in ("graph", "kernel")
        rls_updated = self.rls.update(
            exec_mode=exec_mode,
            phys_delta=phys_delta,
            actual_delta=target_delta,
            parent_ms=eff_parent_ms,
            exposure=exposure,
            weight=sample_weight,
            pure_edit=pure_edit,
        )

        # L2 Append GP residual observation
        self._observations.append(
            {
                "round_idx": self.round_counter,
                "regime_epoch": self.regime_epoch,
                "attempt_id": attempt_id,
                "parent_id": parent_id,
                "track": track,
                "fidelity": fidelity,
                "phys_delta": float(phys_delta),
                "actual_delta": target_delta,
                "sample_weight": sample_weight,
                "features": feats,
            }
        )
        if len(self._observations) > self.max_observations:
            self._observations = self._observations[-self.max_observations :]
        self._gp_dirty = True

        # L3 Update empirical effect memory
        self.effect_memory.record(
            track=track,
            regime=regime,
            edit_signature=edit_signature,
            actual_rel=target_delta,
            is_cliff=is_cliff,
        )

        # Handle parent promotion / regime shift & L1A physics re-anchoring
        if promoted:
            self.promote_parent(
                attempt_id,
                measured_anchors=measured_anchors,
                kineto_hotspots=kineto_hotspots,
                base_oracle=base_oracle,
            )
        elif (measured_anchors or kineto_hotspots) and base_oracle is not None:
            self._ingest_anchors_and_reanchor(
                attempt_id=attempt_id,
                measured_anchors=measured_anchors,
                kineto_hotspots=kineto_hotspots,
                base_oracle=base_oracle,
                hotspot_blend=0.25,
            )

        # Refresh L4 expert router after incorporating this round's honest score
        self._refresh_router()

        return {
            "round_idx": self.round_counter,
            "regime_epoch": self.regime_epoch,
            "attempt_id": attempt_id,
            "fidelity": fidelity,
            "pre_active_expert": pre.active_expert,
            "pre_relative_change": pre.relative_change,
            "actual_relative_change": target_delta,
            "abs_error": abs(pre.relative_change - target_delta),
            "prior_abs_error": abs(pre.phys_relative_change - target_delta),
            "rls_updated": rls_updated,
            "promoted": bool(promoted),
            "active_expert_after": self.active_expert,
            "aci_quantile_after": self.aci_quantile,
            "expert_scores": dict(self.expert_summary),
        }

    def promote_parent(
        self,
        new_head_id: str,
        *,
        measured_anchors: Sequence[AnchorSample] | None = None,
        kineto_hotspots: dict[str, float] | None = None,
        base_oracle: StepCostOracle | None = None,
    ) -> CalibrationProfile:
        """Advance lineage head on candidate promotion, refreshing physics & widening ACI safely."""
        if new_head_id and new_head_id != self.lineage_head_id:
            self.lineage_head_id = new_head_id
            self.regime_epoch += 1
            # Protect the first rounds under the new bottleneck regime
            self.aci_quantile = max(self.aci_quantile, min(0.06, self.noise))
            self.rls.inflate_on_regime_shift(1.25)
            self._gp_dirty = True

        if (measured_anchors or kineto_hotspots) and base_oracle is not None:
            self._ingest_anchors_and_reanchor(
                attempt_id=new_head_id,
                measured_anchors=measured_anchors,
                kineto_hotspots=kineto_hotspots,
                base_oracle=base_oracle,
                hotspot_blend=0.80,
            )
        elif kineto_hotspots:
            # Refresh hotspot shares directly even if no new step anchors arrived
            self.live_calibration = CalibrationProfile(
                alpha_host_ms=self.live_calibration.alpha_host_ms,
                beta_compute=self.live_calibration.beta_compute,
                beta_memory=self.live_calibration.beta_memory,
                beta_comm=self.live_calibration.beta_comm,
                launch_overhead_us=self.live_calibration.launch_overhead_us,
                status=self.live_calibration.status,
                anchor_count=self.live_calibration.anchor_count,
                loo_mape=self.live_calibration.loo_mape,
                fit_mape=self.live_calibration.fit_mape,
                anchors_digest=self.live_calibration.anchors_digest,
                hotspot_shares=dict(kineto_hotspots),
                eager_baseline_floor_ms=self.live_calibration.eager_baseline_floor_ms,
                incremental_costs_us=dict(self.live_calibration.incremental_costs_us),
                incremental_target=dict(self.live_calibration.incremental_target),
            )
        return self.live_calibration

    def _ingest_anchors_and_reanchor(
        self,
        *,
        attempt_id: str,
        measured_anchors: Sequence[AnchorSample] | None,
        kineto_hotspots: dict[str, float] | None,
        base_oracle: StepCostOracle,
        hotspot_blend: float,
    ) -> None:
        if measured_anchors:
            for anchor in measured_anchors:
                self._anchor_records.append(
                    {
                        "anchor": anchor.to_dict(),
                        "attempt_id": attempt_id,
                        "round_idx": self.round_counter,
                        "regime_epoch": self.regime_epoch,
                        "base_weight": float(anchor.weight),
                    }
                )
            if len(self._anchor_records) > self.max_anchors:
                self._anchor_records = self._anchor_records[-self.max_anchors :]

        if not self._anchor_records:
            return

        weighted_anchors: list[AnchorSample] = []
        for rec in self._anchor_records:
            base_a = AnchorSample.from_dict(rec["anchor"])
            w = self._sample_weight(
                round_idx=rec["round_idx"],
                regime_epoch=rec["regime_epoch"],
                attempt_id=rec.get("attempt_id"),
                base_weight=rec.get("base_weight", 1.0),
            )
            weighted_anchors.append(
                AnchorSample(step=base_a.step, observed_ms=base_a.observed_ms, weight=w, source=base_a.source)
            )
        self.live_calibration = reanchor_calibration(
            base_oracle,
            weighted_anchors,
            prior_profile=self.live_calibration,
            hotspot_shares=kineto_hotspots,
            hotspot_blend=hotspot_blend,
            auto_eager_floor=True,
        )

    def progress_summary(self) -> dict[str, Any]:
        """Compute early-half vs late-half accuracy trajectory over observed rounds."""
        n = len(self._router_history)
        if n == 0:
            return {
                "observed_rounds": 0,
                "regime_epoch": self.regime_epoch,
                "active_expert": self.active_expert,
                "aci_quantile": self.aci_quantile,
            }

        def _slice_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
            if not rows:
                return {"count": 0}
            preds = [float(r["active_pred"]) for r in rows]
            priors = [float(r["experts"]["physics_prior"]) for r in rows]
            actuals = [float(r["actual_delta"]) for r in rows]
            mae = sum(abs(p - a) for p, a in zip(preds, actuals)) / len(rows)
            prior_mae = sum(abs(p - a) for p, a in zip(priors, actuals)) / len(rows)
            fp = sum(
                1
                for p, a in zip(preds, actuals)
                if classify_advice(a, self.noise) == "improvement"
                and classify_advice(p, self.noise) == "regression"
            )
            return {
                "count": len(rows),
                "mae": mae,
                "prior_mae": prior_mae,
                "spearman_rho": spearman_rho(preds, actuals) if len(rows) >= 3 else None,
                "kendall_tau": kendall_tau(preds, actuals) if len(rows) >= 3 else None,
                "false_prunes": fp,
            }

        mid = max(1, n // 2)
        return {
            "observed_rounds": n,
            "regime_epoch": self.regime_epoch,
            "active_expert": self.active_expert,
            "aci_quantile": self.aci_quantile,
            "learned_edit_costs_us": self.rls.learned_costs_us(),
            "s3_to_s4_bridge": {
                "slope": self.fidelity_bridge.slope,
                "intercept": self.fidelity_bridge.intercept,
            },
            "expert_scores": dict(self.expert_summary),
            "early_half": _slice_metrics(self._router_history[:mid]),
            "late_half": _slice_metrics(self._router_history[mid:]) if n >= 2 else _slice_metrics(self._router_history),
        }

    # ------------------------------------------------------------------
    # Serialization (strict JSON, zero NaN/Inf)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ADAPTIVE_SCHEMA_VERSION,
            "noise": self.noise,
            "aci_alpha": self.aci_alpha,
            "aci_step": self.aci_step,
            "lcb_z": self.lcb_z,
            "audit_rate": self.audit_rate,
            "recency_decay": self.recency_decay,
            "lineage_decay": self.lineage_decay,
            "epoch_decay": self.epoch_decay,
            "max_observations": self.max_observations,
            "max_anchors": self.max_anchors,
            "router_window": self.router_window,
            "baseline_calibration": self.baseline_calibration.to_dict(),
            "live_calibration": self.live_calibration.to_dict(),
            "round_counter": self.round_counter,
            "regime_epoch": self.regime_epoch,
            "lineage_head_id": self.lineage_head_id,
            "lineage_parents": dict(self.lineage_parents),
            "anchor_records": list(self._anchor_records),
            "rls": self.rls.to_dict(),
            "observations": list(self._observations),
            "fidelity_bridge": self.fidelity_bridge.to_dict(),
            "effect_memory": self.effect_memory.to_dict(),
            "s3_cache": dict(self._s3_cache),
            "aci_quantile": self.aci_quantile,
            "router_history": list(self._router_history),
            "active_expert": self.active_expert,
            "expert_summary": dict(self.expert_summary),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdaptiveS1Engine:
        obj = cls(
            base_calibration=CalibrationProfile.from_dict(data["baseline_calibration"])
            if data.get("baseline_calibration")
            else None,
            noise=float(data.get("noise", 0.03)),
            aci_alpha=float(data.get("aci_alpha", 0.05)),
            aci_step=float(data.get("aci_step", 0.015)),
            lcb_z=float(data.get("lcb_z", 1.0)),
            audit_rate=float(data.get("audit_rate", 0.08)),
            recency_decay=float(data.get("recency_decay", 0.94)),
            lineage_decay=float(data.get("lineage_decay", 0.85)),
            epoch_decay=float(data.get("epoch_decay", 0.80)),
            max_observations=int(data.get("max_observations", 160)),
            max_anchors=int(data.get("max_anchors", 128)),
            router_window=int(data.get("router_window", 24)),
        )
        if data.get("live_calibration"):
            obj.live_calibration = CalibrationProfile.from_dict(data["live_calibration"])
        obj.round_counter = int(data.get("round_counter", 0))
        obj.regime_epoch = int(data.get("regime_epoch", 0))
        obj.lineage_head_id = data.get("lineage_head_id")
        obj.lineage_parents = {str(k): v for k, v in data.get("lineage_parents", {}).items()}
        obj._anchor_records = list(data.get("anchor_records", []))
        if data.get("rls"):
            obj.rls = OnlineMicroCostRLS.from_dict(data["rls"])
        obj._observations = list(data.get("observations", []))
        obj._gp_dirty = True
        if data.get("fidelity_bridge"):
            obj.fidelity_bridge = MultiFidelityBridge.from_dict(data["fidelity_bridge"])
        if data.get("effect_memory"):
            obj.effect_memory = EmpiricalEffectMemory.from_dict(data["effect_memory"])
        obj._s3_cache = {str(k): float(v) for k, v in data.get("s3_cache", {}).items()}
        obj.aci_quantile = float(data.get("aci_quantile", obj.aci_quantile))
        obj._router_history = list(data.get("router_history", []))
        obj.active_expert = str(data.get("active_expert", "physics_prior"))  # type: ignore[assignment]
        obj.expert_summary = dict(data.get("expert_summary", {}))
        return obj

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> AdaptiveS1Engine:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
