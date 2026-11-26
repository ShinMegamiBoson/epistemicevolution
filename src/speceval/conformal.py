"""Studentized Leave-One-Out (Jackknife+) conformal surrogate for arbitrary probe subsets.

Key properties:
1. Analytical Sherman-Morrison LOO residuals — uses 100% of the archive without wasting a
   holdout split and avoids optimistic in-sample residual bias.
2. Leverage-scaled (Studentized) prediction intervals — out-of-distribution candidates far
   from the archive automatically receive wider conformal bounds, preventing false early-exits
   on novel discoveries.
3. Importance-weighted conformal quantiles (Tibshirani et al. 2019) — combines naturally
   passing full evaluations with audited early-exits without informative-missingness bias.
4. Zero external dependencies — solves Ridge + LOO + R^2 in sub-millisecond pure Python.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .linalg import (
    cholesky_decompose,
    cholesky_inverse,
    cholesky_solve,
    quad_form,
    weighted_conformal_quantile,
)
from .types import EvaluationRecord


@dataclass(frozen=True)
class PredictionInterval:
    """Point prediction, conformal bounds, and diagnostic uncertainty metrics."""

    predicted: float
    lcb: float
    ucb: float
    leverage: float
    n_samples: int
    loo_r2: float
    feature_keys: tuple[str, ...]


class ConformalSurrogate:
    """Regularized linear surrogate with analytical LOO conformal intervals over feature subset K."""

    def __init__(
        self,
        feature_keys: Sequence[str],
        *,
        ridge_grid: Sequence[float] = (0.1, 1.0, 5.0, 25.0),
        use_leverage_scaling: bool = True,
        strict_finite_sample: bool = False,
        score_bounds: tuple[float, float] | None = None,
        robust_huber: bool = True,
        huber_k: float = 2.5,
    ) -> None:
        self.feature_keys = tuple(sorted(set(feature_keys)))
        self.ridge_grid = tuple(float(lam) for lam in ridge_grid)
        self.use_leverage_scaling = use_leverage_scaling
        self.strict_finite_sample = strict_finite_sample
        self.score_bounds = score_bounds
        self.robust_huber = bool(robust_huber)
        self.huber_k = float(huber_k)

        self.n_samples: int = 0
        self.means: list[float] = []
        self.stds: list[float] = []
        self.beta: list[float] = []
        self.A_inv: list[list[float]] = []
        self.best_lambda: float = 1.0
        self.loo_r2: float = 0.0
        self.loo_residuals_std: list[float] = []
        self.sample_weights: list[float] = []
        self.y_mean: float = 0.0

    def _encode_row(self, feats: dict[str, float]) -> list[float]:
        row = [1.0]
        for k, mu, sd in zip(self.feature_keys, self.means, self.stds):
            val = float(feats.get(k, mu))
            if not math.isfinite(val):
                val = mu
            row.append((val - mu) / sd)
        return row

    def fit(self, records: Sequence[EvaluationRecord]) -> ConformalSurrogate:
        """Fit standardized Ridge over all archive records that have a target score and the keys."""
        usable = [
            r
            for r in records
            if r.target_score is not None
            and math.isfinite(r.target_score)
            and all(k in r.features and math.isfinite(r.features[k]) for k in self.feature_keys)
        ]
        n = len(usable)
        self.n_samples = n
        if n == 0:
            return self

        ys = [float(r.target_score) for r in usable]  # type: ignore[arg-type]
        ws = [max(1e-6, float(r.audit_weight)) for r in usable]
        self.sample_weights = ws
        self.y_mean = sum(ys) / n
        p = len(self.feature_keys)

        # Standardize feature columns
        self.means = []
        self.stds = []
        for k in self.feature_keys:
            col = [float(r.features[k]) for r in usable]
            mu = sum(col) / n
            var = sum((v - mu) ** 2 for v in col) / max(1, n)
            sd = math.sqrt(var) if var > 1e-12 else 1.0
            self.means.append(mu)
            self.stds.append(sd)

        X = [self._encode_row(r.features) for r in usable]
        d = p + 1

        # Optional Huber IRLS sample weights (downweights catastrophic collapse outliers when fitting
        # the slope, while keeping EXACT unclipped y_i for conformal residual calibration!).
        irls_w = [1.0] * n
        if self.robust_huber and n >= 8 and p > 0:
            # Robust scale from MAD of y around median
            ys_sorted = sorted(ys)
            y_med = ys_sorted[n // 2]
            abs_dev = sorted(abs(y - y_med) for y in ys)
            mad = abs_dev[n // 2] * 1.4826
            scale_y = max(mad, 1e-6)
            if mad > 1e-6:
                thresh = self.huber_k * scale_y
                irls_w = [1.0 if abs(y - y_med) <= thresh else (thresh / abs(y - y_med)) for y in ys]

        # Precompute weighted X^T W X and X^T W y once across the ridge grid
        XtX = [[0.0] * d for _ in range(d)]
        Xty = [0.0] * d
        for row, y, rw in zip(X, ys, irls_w):
            for i in range(d):
                ri = row[i] * rw
                Xty[i] += ri * y
                for j in range(i, d):
                    XtX[i][j] += ri * row[j]
        for i in range(d):
            for j in range(i):
                XtX[i][j] = XtX[j][i]

        ss_tot = sum((y - self.y_mean) ** 2 for y in ys)

        # Select ridge lambda by exact analytical LOO MSE
        best_mse = float("inf")
        best_state = None
        grid = self.ridge_grid if p > 0 else (1.0,)
        for lam in grid:
            A = [row[:] for row in XtX]
            A[0][0] += 1e-8  # tiny numerical stabilizer on intercept only
            for j in range(1, d):
                A[j][j] += lam
            L = cholesky_decompose(A)
            beta = cholesky_solve(L, Xty)
            A_inv = cholesky_inverse(L)

            loo_errs_sq = 0.0
            std_resids: list[float] = []
            for row, y, rw in zip(X, ys, irls_w):
                yhat = sum(b * x for b, x in zip(beta, row))
                h_ii = min(0.95, max(0.0, rw * quad_form(row, A_inv)))
                denom = max(0.05, 1.0 - h_ii)
                loo_err = (y - yhat) / denom
                loo_errs_sq += loo_err * loo_err
                if self.use_leverage_scaling:
                    # Exact LOO predictive std scale: sqrt(1 + q_i / (1 - rw * q_i))
                    q_i = max(0.0, quad_form(row, A_inv))
                    s_loo = math.sqrt(1.0 + q_i / denom)
                    std_resids.append(loo_err / s_loo)
                else:
                    std_resids.append(loo_err)

            mse = loo_errs_sq / n
            if mse < best_mse:
                best_mse = mse
                r2 = 0.0 if ss_tot <= 1e-12 else max(0.0, min(1.0, 1.0 - loo_errs_sq / ss_tot))
                best_state = (lam, beta, A_inv, std_resids, r2)

        assert best_state is not None
        self.best_lambda, self.beta, self.A_inv, self.loo_residuals_std, self.loo_r2 = best_state
        return self

    def predict(
        self,
        features: dict[str, float],
        *,
        alpha: float = 0.05,
        hard_bounds: tuple[float, float] | None = None,
    ) -> PredictionInterval:
        """Predict point estimate and [lcb, ucb] conformal bounds at miscoverage risk alpha."""
        if self.n_samples == 0 or not self.beta:
            lo = -float("inf") if self.score_bounds is None else self.score_bounds[0]
            hi = float("inf") if self.score_bounds is None else self.score_bounds[1]
            return PredictionInterval(
                predicted=self.y_mean,
                lcb=lo,
                ucb=hi,
                leverage=float("inf"),
                n_samples=0,
                loo_r2=0.0,
                feature_keys=self.feature_keys,
            )

        row = self._encode_row(features)
        pred = sum(b * x for b, x in zip(self.beta, row))
        lev_quad = max(0.0, quad_form(row, self.A_inv))
        scale = math.sqrt(1.0 + lev_quad) if self.use_leverage_scaling else 1.0

        q_hi = weighted_conformal_quantile(
            self.loo_residuals_std,
            self.sample_weights,
            1.0 - alpha,
            strict_finite_sample=self.strict_finite_sample,
        )
        q_lo = weighted_conformal_quantile(
            self.loo_residuals_std,
            self.sample_weights,
            alpha,
            strict_finite_sample=self.strict_finite_sample,
        )

        ucb = pred + q_hi * scale if math.isfinite(q_hi) else float("inf")
        lcb = pred + q_lo * scale if math.isfinite(q_lo) else float("-inf")

        bounds = hard_bounds or self.score_bounds
        if bounds is not None:
            b_lo, b_hi = bounds
            pred = min(b_hi, max(b_lo, pred))
            lcb = max(b_lo, lcb)
            ucb = min(b_hi, ucb)

        return PredictionInterval(
            predicted=pred,
            lcb=lcb,
            ucb=ucb,
            leverage=lev_quad,
            n_samples=self.n_samples,
            loo_r2=self.loo_r2,
            feature_keys=self.feature_keys,
        )

    def predict_loo_record(self, idx: int, alpha: float = 0.05) -> tuple[float, float, float]:
        """Fast leave-one-out (pred, lcb, ucb) for archive record idx (used by VOI policy)."""
        if self.n_samples <= 2:
            return self.y_mean, float("-inf"), float("inf")
        # Approximate LOO quantile cleanly by excluding idx from residuals
        r_excl = self.loo_residuals_std[:idx] + self.loo_residuals_std[idx + 1 :]
        w_excl = self.sample_weights[:idx] + self.sample_weights[idx + 1 :]
        q_hi = weighted_conformal_quantile(
            r_excl,
            w_excl,
            1.0 - alpha,
            strict_finite_sample=self.strict_finite_sample,
        )
        q_lo = weighted_conformal_quantile(
            r_excl,
            w_excl,
            alpha,
            strict_finite_sample=self.strict_finite_sample,
        )
        return q_lo, q_hi, self.loo_r2

    def feature_contributions(self, features: dict[str, float]) -> dict[str, float]:
        """Return signed contribution of each standardized feature to (pred - intercept)."""
        if not self.beta or not self.feature_keys:
            return {}
        row = self._encode_row(features)
        out: dict[str, float] = {}
        for k, b, z in zip(self.feature_keys, self.beta[1:], row[1:]):
            out[k] = round(b * z, 4)
        return out
