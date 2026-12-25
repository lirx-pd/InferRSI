"""Online physics-prior residual calibrator and rank-correlation statistics.

Pure Python standard library only. Fits a regularized linear residual model
``y_hat = y_phys + r_theta(delta_phi)`` on top of analytical S1 predictions,
with out-of-fold validation gating, bootstrap uncertainty estimation, and
automatic shadow/bypass safety modes.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

from .contracts import classify_advice, is_finite_number


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Compute 1-based average ranks with exact tie handling."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        val = indexed[i][1]
        while j + 1 < n and indexed[j + 1][1] == val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Spearman rank correlation with exact average-rank tie handling.

    Returns ``None`` if fewer than 2 samples exist or either sequence is constant.
    """
    if len(xs) != len(ys):
        raise ValueError(f"Sequence lengths must match: {len(xs)} != {len(ys)}")
    n = len(xs)
    if n < 2:
        return None
    clean_x: list[float] = []
    clean_y: list[float] = []
    for x, y in zip(xs, ys):
        if not (is_finite_number(x) and is_finite_number(y)):
            raise ValueError("spearman_rho inputs must be finite numbers")
        clean_x.append(float(x))
        clean_y.append(float(y))

    rx = _average_ranks(clean_x)
    ry = _average_ranks(clean_y)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    cov = 0.0
    var_x = 0.0
    var_y = 0.0
    for a, b in zip(rx, ry):
        da = a - mean_x
        db = b - mean_y
        cov += da * db
        var_x += da * da
        var_y += db * db

    if var_x <= 0.0 or var_y <= 0.0:
        return None
    rho = cov / math.sqrt(var_x * var_y)
    return max(-1.0, min(1.0, rho))


def kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Kendall's tau-b rank correlation with tie handling.

    Returns ``None`` if fewer than 2 samples exist or all pairs are tied in x or y.
    """
    if len(xs) != len(ys):
        raise ValueError(f"Sequence lengths must match: {len(xs)} != {len(ys)}")
    n = len(xs)
    if n < 2:
        return None
    clean_x: list[float] = []
    clean_y: list[float] = []
    for x, y in zip(xs, ys):
        if not (is_finite_number(x) and is_finite_number(y)):
            raise ValueError("kendall_tau inputs must be finite numbers")
        clean_x.append(float(x))
        clean_y.append(float(y))

    concordant = 0
    discordant = 0
    ties_x_only = 0
    ties_y_only = 0
    for i in range(n - 1):
        xi = clean_x[i]
        yi = clean_y[i]
        for j in range(i + 1, n):
            dx = clean_x[j] - xi
            dy = clean_y[j] - yi
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x_only += 1
            elif dy == 0.0:
                ties_y_only += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1

    denom_x = concordant + discordant + ties_y_only
    denom_y = concordant + discordant + ties_x_only
    if denom_x <= 0 or denom_y <= 0:
        return None
    tau = (concordant - discordant) / math.sqrt(denom_x * denom_y)
    return max(-1.0, min(1.0, tau))


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            aug[pivot_row][col] = 1e-12 if pivot_val >= 0.0 else -1e-12
            pivot_val = aug[pivot_row][col]
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        inv_pivot = 1.0 / pivot_val
        row_col = aug[col]
        for k in range(col, n + 1):
            row_col[k] *= inv_pivot

        for r in range(col + 1, n):
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            row_r[col] = 0.0
            for k in range(col + 1, n + 1):
                row_r[k] -= factor * row_col[k]

    solution = [0.0] * n
    for r in range(n - 1, -1, -1):
        acc = aug[r][n]
        for c in range(r + 1, n):
            acc -= aug[r][c] * solution[c]
        solution[r] = acc
    return solution


def _fit_ridge(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    ridge: float,
) -> tuple[float, list[float], list[float], list[float]]:
    """Fit standardized Ridge regression with unpenalized intercept.

    Returns ``(intercept, weights, means, stds)`` over standardized features.
    """
    n = len(y_vals)
    if n == 0:
        return 0.0, [], [], []
    d = len(x_rows[0]) if x_rows else 0
    if d == 0:
        return sum(y_vals) / n, [], [], []

    means = [0.0] * d
    for row in x_rows:
        for j in range(d):
            means[j] += row[j]
    means = [m / n for m in means]

    stds = [0.0] * d
    for row in x_rows:
        for j in range(d):
            diff = row[j] - means[j]
            stds[j] += diff * diff
    stds = [math.sqrt(v / n) for v in stds]
    safe_stds = [s if s > 1e-12 else 1.0 for s in stds]

    # Design matrix has [1.0, z_0, ..., z_{d-1}]
    dim = d + 1
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim

    for row, target in zip(x_rows, y_vals):
        z = [1.0] + [(row[j] - means[j]) / safe_stds[j] for j in range(d)]
        for a in range(dim):
            za = z[a]
            xty[a] += za * target
            xtx_a = xtx[a]
            for b in range(a, dim):
                xtx_a[b] += za * z[b]

    for a in range(dim):
        for b in range(a):
            xtx[a][b] = xtx[b][a]

    # Tiny stabilizer on intercept, full ridge penalty on standardized feature weights.
    xtx[0][0] += 1e-9
    reg = max(1e-9, float(ridge))
    for j in range(1, dim):
        xtx[j][j] += reg

    theta = _solve_linear_system(xtx, xty)
    return theta[0], theta[1:], means, safe_stds


def _eval_ridge(
    intercept: float,
    weights: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
    raw_row: Sequence[float],
) -> float:
    total = intercept
    for w, m, s, x in zip(weights, means, stds, raw_row):
        total += w * ((x - m) / s)
    return total


def _winner_recall(
    preds: Sequence[float],
    actuals: Sequence[float],
    noise: float,
) -> float | None:
    true_improvements = 0
    recalled = 0
    for pred, actual in zip(preds, actuals):
        if classify_advice(actual, noise) == "improvement":
            true_improvements += 1
            if classify_advice(pred, noise) != "regression":
                recalled += 1
    if true_improvements == 0:
        return None
    return recalled / true_improvements


class OnlineResidualCalibrator:
    """Physics-prior residual calibrator ``y_hat = y_phys + r_theta(delta_phi)``.

    Operates in three explicit safety modes:
    - ``"shadow_prior"``: fewer than ``min_samples`` observations collected (returns prior).
    - ``"auto_bypassed_low_calibration"``: out-of-fold validation failed Spearman rho >= 0.55
      or winner recall >= 0.80 (returns prior, logs uncertainty).
    - ``"calibrated"``: validation passed; returns physics prior plus learned residual
      along with bootstrap + residual uncertainty sigma.
    """

    def __init__(self) -> None:
        self._observations: list[dict[str, Any]] = []
        self._mode: str = "shadow_prior"
        self._min_samples: int = 20
        self._ridge: float = 1.0
        self._feature_names: list[str] = []
        self._intercept: float = 0.0
        self._weights: list[float] = []
        self._means: list[float] = []
        self._stds: list[float] = []
        self._bootstrap_models: list[dict[str, Any]] = []
        self._oof_residual_std: float | None = None
        self._fit_summary: dict[str, Any] = {
            "mode": "shadow_prior",
            "active": False,
            "sample_count": 0,
        }

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def observations(self) -> list[dict[str, Any]]:
        return list(self._observations)

    @property
    def fit_summary(self) -> dict[str, Any]:
        return dict(self._fit_summary)

    def add_observation(
        self,
        phys_delta: float,
        actual_delta: float,
        features: dict[str, float],
        *,
        round_id: str = "",
    ) -> None:
        if not is_finite_number(phys_delta):
            raise ValueError(f"phys_delta must be finite, got {phys_delta!r}")
        if not is_finite_number(actual_delta):
            raise ValueError(f"actual_delta must be finite, got {actual_delta!r}")
        clean_features: dict[str, float] = {}
        for key, value in features.items():
            if is_finite_number(value):
                clean_features[str(key)] = float(value)
        self._observations.append(
            {
                "round_id": str(round_id),
                "phys_delta": float(phys_delta),
                "actual_delta": float(actual_delta),
                "features": clean_features,
            }
        )

    def _vectorize(self, features: dict[str, float], feature_names: Sequence[str]) -> list[float]:
        vec: list[float] = []
        for name in feature_names:
            val = features.get(name, 0.0)
            vec.append(float(val) if is_finite_number(val) else 0.0)
        return vec

    def fit(
        self,
        min_samples: int = 20,
        ridge: float = 1.0,
        bootstrap_rounds: int = 32,
        seed: int = 42,
        *,
        noise: float = 0.03,
        min_spearman: float = 0.55,
        min_winner_recall: float = 0.80,
    ) -> dict[str, Any]:
        if min_samples < 2:
            raise ValueError(f"min_samples must be >= 2, got {min_samples}")
        if not is_finite_number(ridge) or ridge <= 0.0:
            raise ValueError(f"ridge must be positive finite, got {ridge!r}")
        if bootstrap_rounds < 0:
            raise ValueError(f"bootstrap_rounds must be >= 0, got {bootstrap_rounds}")

        n = len(self._observations)
        self._min_samples = int(min_samples)
        self._ridge = float(ridge)

        phys_list = [obs["phys_delta"] for obs in self._observations]
        actual_list = [obs["actual_delta"] for obs in self._observations]

        if n < self._min_samples:
            self._mode = "shadow_prior"
            self._feature_names = []
            self._intercept = 0.0
            self._weights = []
            self._means = []
            self._stds = []
            self._bootstrap_models = []
            self._oof_residual_std = None
            self._fit_summary = {
                "mode": self._mode,
                "active": False,
                "sample_count": n,
                "min_samples": self._min_samples,
                "ridge": self._ridge,
                "bootstrap_rounds": bootstrap_rounds,
                "prior_spearman_rho": spearman_rho(phys_list, actual_list) if n >= 2 else None,
                "prior_kendall_tau": kendall_tau(phys_list, actual_list) if n >= 2 else None,
                "validation_spearman_rho": None,
                "validation_kendall_tau": None,
                "validation_winner_recall": None,
                "validation_mae": None,
                "prior_mae": (
                    sum(abs(p - a) for p, a in zip(phys_list, actual_list)) / n if n > 0 else None
                ),
                "oof_residual_std": None,
                "feature_names": [],
            }
            return dict(self._fit_summary)

        feature_set: set[str] = set()
        for obs in self._observations:
            feature_set.update(obs["features"].keys())
        feature_names = sorted(feature_set)

        x_rows = [self._vectorize(obs["features"], feature_names) for obs in self._observations]
        residuals = [a - p for p, a in zip(phys_list, actual_list)]

        # Deterministic K-fold cross-validation for honest out-of-fold gating.
        k_folds = min(5, n)
        indices = list(range(n))
        rng_cv = random.Random(seed)
        rng_cv.shuffle(indices)
        folds: list[list[int]] = [[] for _ in range(k_folds)]
        for pos, idx in enumerate(indices):
            folds[pos % k_folds].append(idx)

        oof_preds = [0.0] * n
        for fold_idx in range(k_folds):
            val_set = set(folds[fold_idx])
            train_x = [x_rows[i] for i in range(n) if i not in val_set]
            train_r = [residuals[i] for i in range(n) if i not in val_set]
            b0, w0, m0, s0 = _fit_ridge(train_x, train_r, self._ridge)
            for idx in folds[fold_idx]:
                r_hat = _eval_ridge(b0, w0, m0, s0, x_rows[idx])
                oof_preds[idx] = phys_list[idx] + r_hat

        val_rho = spearman_rho(oof_preds, actual_list)
        val_tau = kendall_tau(oof_preds, actual_list)
        val_recall = _winner_recall(oof_preds, actual_list, noise)
        val_errors = [pred - actual for pred, actual in zip(oof_preds, actual_list)]
        val_mae = sum(abs(e) for e in val_errors) / n
        prior_mae = sum(abs(p - a) for p, a in zip(phys_list, actual_list)) / n
        oof_mse = sum(e * e for e in val_errors) / max(1, n - 1)
        oof_std = math.sqrt(oof_mse)

        # Fit full model on all observations.
        intercept, weights, means, stds = _fit_ridge(x_rows, residuals, self._ridge)

        # Bootstrap ensemble for epistemic uncertainty estimation.
        rng_boot = random.Random(seed + 1009)
        boot_models: list[dict[str, Any]] = []
        for _ in range(bootstrap_rounds):
            sample_idx = [rng_boot.randrange(n) for _ in range(n)]
            bx = [x_rows[i] for i in sample_idx]
            br = [residuals[i] for i in sample_idx]
            bi, bw, bm, bs = _fit_ridge(bx, br, self._ridge)
            boot_models.append(
                {
                    "intercept": bi,
                    "weights": bw,
                    "means": bm,
                    "stds": bs,
                }
            )

        passes_spearman = val_rho is not None and val_rho >= min_spearman
        passes_recall = val_recall is None or val_recall >= min_winner_recall
        if passes_spearman and passes_recall:
            mode = "calibrated"
        else:
            mode = "auto_bypassed_low_calibration"

        self._mode = mode
        self._feature_names = feature_names
        self._intercept = intercept
        self._weights = weights
        self._means = means
        self._stds = stds
        self._bootstrap_models = boot_models
        self._oof_residual_std = oof_std
        self._fit_summary = {
            "mode": mode,
            "active": mode == "calibrated",
            "sample_count": n,
            "min_samples": self._min_samples,
            "ridge": self._ridge,
            "bootstrap_rounds": bootstrap_rounds,
            "prior_spearman_rho": spearman_rho(phys_list, actual_list),
            "prior_kendall_tau": kendall_tau(phys_list, actual_list),
            "validation_spearman_rho": val_rho,
            "validation_kendall_tau": val_tau,
            "validation_winner_recall": val_recall,
            "validation_mae": val_mae,
            "prior_mae": prior_mae,
            "oof_residual_std": oof_std,
            "feature_names": list(feature_names),
        }
        return dict(self._fit_summary)

    def predict(
        self,
        phys_delta: float,
        features: dict[str, float],
    ) -> tuple[float, float | None, str]:
        if not is_finite_number(phys_delta):
            raise ValueError(f"phys_delta must be finite, got {phys_delta!r}")
        base = float(phys_delta)

        if self._mode == "shadow_prior" or base == 0.0:
            return base, None, "shadow_prior"

        raw_vec = self._vectorize(features, self._feature_names)
        boot_std = 0.0
        if self._bootstrap_models:
            boot_preds = [
                base
                + _eval_ridge(
                    m["intercept"],
                    m["weights"],
                    m["means"],
                    m["stds"],
                    raw_vec,
                )
                for m in self._bootstrap_models
            ]
            mean_b = sum(boot_preds) / len(boot_preds)
            boot_std = math.hypot(*(p - mean_b for p in boot_preds)) / math.sqrt(max(1, len(boot_preds) - 1))

        residual_std = self._oof_residual_std if self._oof_residual_std is not None else 0.0
        sigma = math.hypot(boot_std, residual_std)

        if not math.isfinite(sigma):
            return base, None, "auto_bypassed_invalid_residual"
        if self._mode == "auto_bypassed_low_calibration":
            return base, sigma, "auto_bypassed_low_calibration"

        r_hat = _eval_ridge(self._intercept, self._weights, self._means, self._stds, raw_vec)
        prediction = base + r_hat
        if not math.isfinite(prediction) or prediction <= -1.0:
            return base, sigma, "auto_bypassed_invalid_residual"
        return prediction, sigma, "calibrated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "min_samples": self._min_samples,
            "ridge": self._ridge,
            "feature_names": list(self._feature_names),
            "intercept": self._intercept,
            "weights": list(self._weights),
            "means": list(self._means),
            "stds": list(self._stds),
            "bootstrap_models": [
                {
                    "intercept": m["intercept"],
                    "weights": list(m["weights"]),
                    "means": list(m["means"]),
                    "stds": list(m["stds"]),
                }
                for m in self._bootstrap_models
            ],
            "oof_residual_std": self._oof_residual_std,
            "fit_summary": dict(self._fit_summary),
            "observations": [
                {
                    "round_id": obs["round_id"],
                    "phys_delta": obs["phys_delta"],
                    "actual_delta": obs["actual_delta"],
                    "features": dict(obs["features"]),
                }
                for obs in self._observations
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineResidualCalibrator:
        obj = cls()
        obj._mode = str(data.get("mode", "shadow_prior"))
        obj._min_samples = int(data.get("min_samples", 20))
        obj._ridge = float(data.get("ridge", 1.0))
        obj._feature_names = [str(k) for k in data.get("feature_names", [])]
        obj._intercept = float(data.get("intercept", 0.0))
        obj._weights = [float(v) for v in data.get("weights", [])]
        obj._means = [float(v) for v in data.get("means", [])]
        obj._stds = [float(v) for v in data.get("stds", [])]
        obj._bootstrap_models = [
            {
                "intercept": float(m["intercept"]),
                "weights": [float(v) for v in m["weights"]],
                "means": [float(v) for v in m["means"]],
                "stds": [float(v) for v in m["stds"]],
            }
            for m in data.get("bootstrap_models", [])
        ]
        oof_std = data.get("oof_residual_std")
        obj._oof_residual_std = None if oof_std is None else float(oof_std)
        obj._fit_summary = dict(data.get("fit_summary", {"mode": obj._mode}))
        obj._observations = [
            {
                "round_id": str(obs.get("round_id", "")),
                "phys_delta": float(obs["phys_delta"]),
                "actual_delta": float(obs["actual_delta"]),
                "features": {str(k): float(v) for k, v in obs.get("features", {}).items()},
            }
            for obs in data.get("observations", [])
        ]
        return obj

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> OnlineResidualCalibrator:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
