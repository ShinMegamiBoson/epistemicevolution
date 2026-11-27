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
from typing import Any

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
        prune_noisy_features: bool = True,
    ) -> None:
        self.requested_feature_keys: tuple[str, ...] = tuple(sorted(set(feature_keys)))
        self.feature_keys: tuple[str, ...] = self.requested_feature_keys
        self.ridge_grid = tuple(float(lam) for lam in ridge_grid)
        self.use_leverage_scaling = use_leverage_scaling
        self.strict_finite_sample = strict_finite_sample
        self.score_bounds = score_bounds
        self.robust_huber = bool(robust_huber)
        self.huber_k = float(huber_k)
        self.prune_noisy_features = bool(prune_noisy_features)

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

    def _encode_row_with(
        self,
        feats: dict[str, float],
        keys: Sequence[str],
        means: Sequence[float],
        stds: Sequence[float],
    ) -> list[float]:
        row = [1.0]
        for k, mu, sd in zip(keys, means, stds):
            val = float(feats.get(k, mu))
            if not math.isfinite(val):
                val = mu
            row.append((val - mu) / sd)
        return row

    def _encode_row(self, feats: dict[str, float]) -> list[float]:
        return self._encode_row_with(feats, self.feature_keys, self.means, self.stds)

    def _fit_subset(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
    ) -> tuple[
        float,
        float,
        list[float],
        list[float],
        list[float],
        list[list[float]],
        float,
        list[float],
        list[float],
        float,
    ]:
        """Fit standardized (optionally Huber-weighted) Ridge + analytical LOO on an exact complete subset."""
        n = len(usable)
        ys = [float(r.target_score) for r in usable]  # type: ignore[arg-type]
        ws = [max(1e-6, float(r.audit_weight)) for r in usable]
        y_mean = sum(ys) / n
        p = len(keys)

        raw_cols: list[list[float]] = [[float(r.features[k]) for r in usable] for k in keys]

        # Optional Y-Huber + X-Mallows IRLS sample weights (downweights catastrophic collapse outliers
        # in BOTH y-space and X-space when standardizing, fitting beta, and selecting lambda/LOO R^2,
        # while keeping EXACT unclipped y_i and residuals for finite-sample conformal quantile calibration!).
        irls_w = [1.0] * n
        mad_y = 0.0
        if self.robust_huber and n >= 8 and p > 0:
            ys_sorted = sorted(ys)
            y_med = ys_sorted[n // 2]
            abs_dev = sorted(abs(y - y_med) for y in ys)
            mad_y = abs_dev[n // 2] * 1.4826
            w_y = [1.0] * n
            if mad_y > 1e-6:
                thresh_y = self.huber_k * mad_y
                w_y = [1.0 if abs(y - y_med) <= thresh_y else (thresh_y / abs(y - y_med)) for y in ys]

            # Mallows X-space MAD-Huber weights: protect scaling, Ridge slope, and LOO R^2 from
            # extreme leverage points while leaving discrete/binary columns (MAD == 0) untouched.
            col_meds: list[float] = []
            col_mads: list[float] = []
            for col in raw_cols:
                cs = sorted(col)
                cm = cs[n // 2]
                cmad = sorted(abs(v - cm) for v in col)[n // 2] * 1.4826
                col_meds.append(cm)
                col_mads.append(cmad)

            thresh_x = max(self.huber_k, 3.0)
            w_x = [1.0] * n
            active_dims = sum(1 for cmad in col_mads if cmad > 1e-6)
            if active_dims > 0:
                for i in range(n):
                    sq = 0.0
                    for j in range(p):
                        if col_mads[j] > 1e-6:
                            z = abs(raw_cols[j][i] - col_meds[j]) / col_mads[j]
                            sq += z * z
                    rx = math.sqrt(sq / active_dims)
                    if rx > thresh_x:
                        w_x[i] = (thresh_x / rx) ** 2

            irls_w = [max(1e-4, wy * wx) for wy, wx in zip(w_y, w_x)]

        w_sum = sum(irls_w)
        means: list[float] = []
        stds: list[float] = []
        for col in raw_cols:
            mu = sum(rw * v for rw, v in zip(irls_w, col)) / max(w_sum, 1e-12)
            var = sum(rw * (v - mu) ** 2 for rw, v in zip(irls_w, col)) / max(w_sum, 1e-12)
            sd = math.sqrt(var) if var > 1e-12 else 1.0
            means.append(mu)
            stds.append(sd)

        X = [self._encode_row_with(r.features, keys, means, stds) for r in usable]
        d = p + 1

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

        y_wmean = sum(rw * y for rw, y in zip(irls_w, ys)) / max(w_sum, 1e-12)
        ss_tot_w = sum(rw * (y - y_wmean) ** 2 for rw, y in zip(irls_w, ys))
        err_cap = max(3.5 * mad_y, 1e-6) if (self.robust_huber and mad_y > 1e-6) else float("inf")

        best_mse = float("inf")
        best_state: tuple[float, list[float], list[list[float]], list[float], float] | None = None
        grid = self.ridge_grid if p > 0 else (1.0,)
        for lam in grid:
            A = [row[:] for row in XtX]
            A[0][0] += 1e-8  # tiny numerical stabilizer on intercept only
            for j in range(1, d):
                A[j][j] += lam
            L = cholesky_decompose(A)
            beta = cholesky_solve(L, Xty)
            A_inv = cholesky_inverse(L)

            loo_errs_sq_w = 0.0
            std_resids: list[float] = []
            for row, y, rw in zip(X, ys, irls_w):
                yhat = sum(b * x for b, x in zip(beta, row))
                h_ii = min(0.95, max(0.0, rw * quad_form(row, A_inv)))
                denom = max(0.05, 1.0 - h_ii)
                loo_err = (y - yhat) / denom
                # Cap extreme-leverage LOO residual only in robust lambda/R^2 scoring; std_resids stays unclipped!
                score_err = max(-err_cap, min(err_cap, loo_err)) if rw < 0.5 else loo_err
                loo_errs_sq_w += rw * score_err * score_err
                if self.use_leverage_scaling:
                    # Exact LOO predictive std scale: sqrt(1 + q_i / (1 - rw * q_i))
                    q_i = max(0.0, quad_form(row, A_inv))
                    s_loo = math.sqrt(1.0 + q_i / denom)
                    std_resids.append(loo_err / s_loo)
                else:
                    std_resids.append(loo_err)

            mse = loo_errs_sq_w / max(w_sum, 1e-12)
            if mse < best_mse:
                best_mse = mse
                r2 = 0.0 if ss_tot_w <= 1e-12 else max(0.0, min(1.0, 1.0 - loo_errs_sq_w / ss_tot_w))
                best_state = (lam, beta, A_inv, std_resids, r2)

        assert best_state is not None
        best_lam, beta, A_inv, std_resids, r2 = best_state
        return best_mse, r2, means, stds, beta, A_inv, best_lam, std_resids, ws, y_mean

    def _apply_fitted_subset(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        fitted: tuple[
            float,
            float,
            list[float],
            list[float],
            list[float],
            list[list[float]],
            float,
            list[float],
            list[float],
            float,
        ],
    ) -> ConformalSurrogate:
        _, r2, means, stds, beta, A_inv, best_lam, std_resids, ws, y_mean = fitted
        self.feature_keys = keys
        self.n_samples = len(usable)
        self.means = means
        self.stds = stds
        self.beta = beta
        self.A_inv = A_inv
        self.best_lambda = best_lam
        self.loo_residuals_std = std_resids
        self.loo_r2 = r2
        self.sample_weights = ws
        self.y_mean = y_mean
        return self

    def fit(self, records: Sequence[EvaluationRecord]) -> ConformalSurrogate:
        """Fit standardized Ridge over labeled archive records, pruning uncalibrated sparse keys.

        When a newly registered or rarely run probe has zero or sparse historical coverage
        compared to other observed probes, naive complete-case intersection can collapse
        ``n_samples`` to 0 and blind conformal bounds. Instead, we drop zero-coverage keys
        immediately and only adopt a lower-coverage feature subset (``< 75%`` of maximum
        available samples) when it has ``>= 8`` labeled samples and beats the best dense
        subset's analytical LOO ``R^2`` by more than ``0.05``.
        """
        self.feature_keys = self.requested_feature_keys
        self.n_samples = 0
        self.means = []
        self.stds = []
        self.beta = []
        self.A_inv = []
        self.best_lambda = 1.0
        self.loo_r2 = 0.0
        self.loo_residuals_std = []
        self.sample_weights = []
        self.y_mean = 0.0

        labeled = [r for r in records if r.target_score is not None and math.isfinite(r.target_score)]
        if not labeled:
            return self

        if not self.requested_feature_keys:
            return self._apply_fitted_subset((), labeled, self._fit_subset((), labeled))

        key_idxs: dict[str, frozenset[int]] = {}
        for k in self.requested_feature_keys:
            idxs = frozenset(
                i for i, r in enumerate(labeled) if k in r.features and math.isfinite(r.features[k])
            )
            if idxs:
                key_idxs[k] = idxs

        if not key_idxs:
            self.feature_keys = ()
            return self

        present_keys = tuple(sorted(key_idxs))
        max_cov = max(len(s) for s in key_idxs.values())
        joint_idxs = frozenset.intersection(*(key_idxs[k] for k in present_keys))

        # Fast path: single key or full joint coverage across all present keys
        if len(present_keys) == 1:
            usable = [labeled[i] for i in sorted(joint_idxs)]
            return self._apply_fitted_subset(present_keys, usable, self._fit_subset(present_keys, usable))
        if len(joint_idxs) >= max_cov:
            usable = [labeled[i] for i in sorted(joint_idxs)]
            win_ks, win_fitted = self._prune_dense_features(
                present_keys, usable, self._fit_subset(present_keys, usable)
            )
            return self._apply_fitted_subset(win_ks, usable, win_fitted)

        # Group sibling subkeys that share both probe prefix and exact coverage pattern
        grouped: dict[tuple[str, frozenset[int]], list[str]] = {}
        for k in present_keys:
            grp_id = (k.split(".", 1)[0], key_idxs[k])
            grouped.setdefault(grp_id, []).append(k)
        groups: list[tuple[str, frozenset[int], tuple[str, ...]]] = sorted(
            ((pref, idxs, tuple(sorted(ks))) for (pref, idxs), ks in grouped.items()),
            key=lambda g: (g[0], g[2]),
        )

        def _joint(
            gs: Sequence[tuple[str, frozenset[int], tuple[str, ...]]],
        ) -> tuple[tuple[str, ...], frozenset[int]]:
            ks = tuple(sorted(k for _, _, grp_keys in gs for k in grp_keys))
            idxs = frozenset.intersection(*(grp_idxs for _, grp_idxs, _ in gs))
            return ks, idxs

        cand_map: dict[tuple[str, ...], frozenset[int]] = {}
        cur_groups = list(groups)
        ks, idxs = _joint(cur_groups)
        cand_map[ks] = idxs

        while len(cur_groups) > 1 and len(idxs) < max_cov:
            scored_drops: list[
                tuple[
                    int,
                    int,
                    str,
                    list[tuple[str, frozenset[int], tuple[str, ...]]],
                    tuple[str, ...],
                    frozenset[int],
                ]
            ] = []
            for drop_i in range(len(cur_groups)):
                rem = cur_groups[:drop_i] + cur_groups[drop_i + 1 :]
                rem_ks, rem_idxs = _joint(rem)
                scored_drops.append(
                    (
                        len(rem_idxs),
                        -len(cur_groups[drop_i][1]),
                        cur_groups[drop_i][0],
                        rem,
                        rem_ks,
                        rem_idxs,
                    )
                )
            best_n = max(x[0] for x in scored_drops)
            for n_rem, _, _, _, rem_ks, rem_idxs in scored_drops:
                if n_rem == best_n and rem_ks not in cand_map:
                    cand_map[rem_ks] = rem_idxs
            scored_drops.sort(key=lambda x: (-x[0], -x[1], x[2]))
            cur_groups = scored_drops[0][3]
            idxs = scored_drops[0][5]

        # Ensure high-coverage individual probe groups are always considered (handles disjoint probes)
        dense_floor = max(4, math.ceil(0.75 * max_cov))
        for _, grp_idxs, grp_keys in groups:
            if len(grp_idxs) >= dense_floor and grp_keys not in cand_map:
                cand_map[grp_keys] = grp_idxs

        valid_cands = [(c_ks, c_idxs) for c_ks, c_idxs in cand_map.items() if len(c_idxs) >= 4]
        if not valid_cands:
            non_empty = [(c_ks, c_idxs) for c_ks, c_idxs in cand_map.items() if len(c_idxs) > 0]
            if not non_empty:
                self.feature_keys = ()
                return self
            best_ks, best_idxs = max(non_empty, key=lambda x: (len(x[1]), len(x[0])))
            usable = [labeled[i] for i in sorted(best_idxs)]
            return self._apply_fitted_subset(best_ks, usable, self._fit_subset(best_ks, usable))

        max_valid_n = max(len(c_idxs) for _, c_idxs in valid_cands)
        dense_thresh = max(4, math.ceil(0.75 * max_valid_n))
        dense_cands = [(c_ks, c_idxs) for c_ks, c_idxs in valid_cands if len(c_idxs) >= dense_thresh]
        sparse_cands = [(c_ks, c_idxs) for c_ks, c_idxs in valid_cands if 8 <= len(c_idxs) < dense_thresh]

        best_dense = None
        for c_ks, c_idxs in dense_cands:
            usable = [labeled[i] for i in sorted(c_idxs)]
            fitted = self._fit_subset(c_ks, usable)
            mse, r2 = fitted[0], fitted[1]
            rank = (round(r2, 6), -mse, len(usable), len(c_ks))
            if best_dense is None or rank > best_dense[0]:
                best_dense = (rank, c_ks, usable, fitted)

        assert best_dense is not None
        winner = best_dense
        best_dense_r2 = best_dense[3][1]

        best_sparse = None
        for c_ks, c_idxs in sparse_cands:
            usable = [labeled[i] for i in sorted(c_idxs)]
            fitted = self._fit_subset(c_ks, usable)
            mse, r2 = fitted[0], fitted[1]
            if r2 > best_dense_r2 + 0.05:
                rank = (round(r2, 6), len(usable), -mse, len(c_ks))
                if best_sparse is None or rank > best_sparse[0]:
                    best_sparse = (rank, c_ks, usable, fitted)

        if best_sparse is not None:
            winner = best_sparse

        _, win_ks, win_usable, win_fitted = winner
        win_ks, win_fitted = self._prune_dense_features(win_ks, win_usable, win_fitted)
        return self._apply_fitted_subset(win_ks, win_usable, win_fitted)

    def _prune_dense_features(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        fitted: tuple[
            float,
            float,
            list[float],
            list[float],
            list[float],
            list[list[float]],
            float,
            list[float],
            list[float],
            float,
        ],
    ) -> tuple[
        tuple[str, ...],
        tuple[
            float,
            float,
            list[float],
            list[float],
            list[float],
            list[list[float]],
            float,
            list[float],
            list[float],
            float,
        ],
    ]:
        """Greedily drop noisy superseded probes when a smaller subset lowers LOO MSE on the same records."""
        if not self.prune_noisy_features or len(keys) < 2 or len(usable) < 8:
            return keys, fitted
        cur_ks = keys
        cur_fit = fitted
        while len(cur_ks) > 1:
            cur_mse, cur_r2 = cur_fit[0], cur_fit[1]
            best_drop: tuple[float, float, tuple[str, ...], Any] | None = None
            for i in range(len(cur_ks)):
                sub_ks = cur_ks[:i] + cur_ks[i + 1 :]
                sub_fit = self._fit_subset(sub_ks, usable)
                sub_mse, sub_r2 = sub_fit[0], sub_fit[1]
                # Require clear LOO improvement so genuinely complementary probes are preserved
                if sub_mse < cur_mse * 0.99 or sub_r2 > cur_r2 + 0.01:
                    cand = (sub_mse, -sub_r2, sub_ks, sub_fit)
                    if best_drop is None or cand < best_drop:
                        best_drop = cand
            if best_drop is None:
                break
            cur_ks = best_drop[2]
            cur_fit = best_drop[3]
        return cur_ks, cur_fit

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

    def upper_quantile(self, alpha: float = 0.05) -> float:
        """Return the Studentized upper conformal residual quantile ``q_{1-alpha}``."""
        if self.n_samples == 0 or not self.loo_residuals_std:
            return float("inf")
        return weighted_conformal_quantile(
            self.loo_residuals_std,
            self.sample_weights,
            1.0 - alpha,
            strict_finite_sample=self.strict_finite_sample,
        )

    def in_small_sample_fallback(self, alpha: float = 0.05) -> bool:
        """Return True when calibration mass is below ``1/alpha - 1`` and hits the small-sample fallback."""
        if self.n_samples == 0 or not self.sample_weights:
            return True
        ws = [max(1e-9, float(w)) for w in self.sample_weights]
        total_w = sum(ws)
        mean_w = total_w / len(ws)
        return (1.0 - alpha) * (total_w + mean_w) > total_w * (1.0 + 1e-12)

    def typical_upper_margin(self, alpha: float = 0.05) -> float:
        """Expected archive-mean conformal upper margin ``q_{1-alpha} * sqrt(1 + (p+1)/n)``."""
        q_hi = self.upper_quantile(alpha)
        if not math.isfinite(q_hi):
            return float("inf")
        scale = (
            math.sqrt(1.0 + (len(self.feature_keys) + 1) / max(1, self.n_samples))
            if self.use_leverage_scaling
            else 1.0
        )
        return q_hi * scale

    def feature_contributions(self, features: dict[str, float]) -> dict[str, float]:
        """Return signed contribution of each standardized feature to (pred - intercept)."""
        if not self.beta or not self.feature_keys:
            return {}
        row = self._encode_row(features)
        out: dict[str, float] = {}
        for k, b, z in zip(self.feature_keys, self.beta[1:], row[1:]):
            out[k] = round(b * z, 4)
        return out
