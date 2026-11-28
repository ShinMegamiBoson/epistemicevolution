"""Studentized Leave-One-Out (LOO) conformal surrogate for arbitrary probe subsets.

Key properties:
1. Analytical Sherman-Morrison LOO residuals — uses 100% of the archive without wasting a
   holdout split and avoids optimistic in-sample residual bias.
2. Leverage-scaled (Studentized) prediction intervals with optional empirically-gated
   bounded-variance heteroscedasticity — out-of-distribution candidates far from the archive
   automatically receive wider conformal bounds, preventing false early-exits on novel discoveries.
3. Exact additive-shard remainder regression — when partial target shards are observed,
   predicts only the unobserved remainder with zero Ridge shrinkage on observed shards.
4. Monotone-first, natural-boundary LOO-gated nonlinearity — prefers strictly monotone
   ``signed_log1p(z)`` for saturating/exponential proxies and permits interior-vertex
   quadratic basis terms only with support-clamped boundaries.
5. Hierarchical ridge-penalized context intercepts with partial-probe ``R^2`` guarding so
   context offsets improve accuracy without letting uninformative probes borrow context ``R^2``.
6. Zero external dependencies — solves Ridge + LOO + R^2 in sub-millisecond pure Python using
   ``O(d^2 / 2)`` triangular forward-solve leverage computation.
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
    forward_solve_norm_sq,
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


def _robust_scale(vals: Sequence[float]) -> tuple[float, float]:
    s = sorted(vals)
    m = len(s)
    med = s[m // 2]
    mad = sorted(abs(v - med) for v in s)[m // 2] * 1.4826
    iqr_s = (s[(3 * m) // 4] - s[m // 4]) / 1.349
    return med, max(mad, iqr_s)


class ConformalSurrogate:
    """Regularized linear/monotone-nonlinear surrogate with analytical LOO conformal intervals."""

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
        prune_max_checks: int = 3,
        highdim_prefilter_k: int = 8,
        exclude_in_sample: bool = True,
        shard_weights_obs: dict[str, float] | None = None,
        total_shard_weight: float = 0.0,
        heteroscedastic_bounds: bool = True,
        nonlinear_basis: bool = True,
        kernel_basis: bool = True,
        nl_r2_gain: float = 0.05,
        use_context_intercepts: bool = False,
        use_context_slopes: bool = True,
        ctx_ridge: float = 1.5,
        soft_z_cap: float = 5.0,
        drift_adaptation: bool = True,
        forced_reset_cid: str | None = None,
        forced_reset_after_cids: frozenset[str] = frozenset(),
        _subset_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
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
        self.prune_max_checks = max(0, int(prune_max_checks))
        self.highdim_prefilter_k = max(0, int(highdim_prefilter_k))
        self.exclude_in_sample = bool(exclude_in_sample)
        self.shard_weights_obs: dict[str, float] = dict(shard_weights_obs or {})
        self.total_shard_weight: float = float(total_shard_weight)
        self.heteroscedastic_bounds = bool(heteroscedastic_bounds)
        self.nonlinear_basis = bool(nonlinear_basis)
        self.kernel_basis = bool(kernel_basis)
        self.nl_r2_gain = float(nl_r2_gain)
        self.use_context_intercepts = bool(use_context_intercepts)
        self.use_context_slopes = bool(use_context_slopes)
        self.ctx_ridge = float(ctx_ridge)
        self.soft_z_cap = max(0.0, float(soft_z_cap))
        self.drift_adaptation = bool(drift_adaptation)
        self.forced_reset_cid: str | None = forced_reset_cid
        self.forced_reset_after_cids: frozenset[str] = frozenset(forced_reset_after_cids)
        self._subset_cache: dict[tuple[Any, ...], dict[str, Any]] | None = _subset_cache

        self.use_remainder: bool = False
        self.w_obs_frac: float = 0.0
        self.w_rem_frac: float = 1.0
        self.drift_active: bool = False

        self.n_samples: int = 0
        self.means: list[float] = []
        self.stds: list[float] = []
        self.z_bounds: list[tuple[float, float]] = []
        self.nl_transforms: list[tuple[int, str]] = []
        self.ctx_levels: list[str] = []
        self.ctx_slope_col: int | None = None
        self.ctx_slope_levels: list[str] = []
        self.rbf_centers: list[list[float]] = []
        self.rbf_gamma: float = 0.5
        self.interact_pairs: list[tuple[int, int]] = []
        self.beta: list[float] = []
        self.L_chol: list[list[float]] = []
        self._A_inv_cache: list[list[float]] | None = None
        self.best_lambda: float = 1.0
        self.loo_r2: float = 0.0
        self.total_effective_r2: float = 0.0
        self.probe_partial_r2: float = 0.0
        self.loo_residuals_std: list[float] = []
        self.loo_preds: list[float] = []
        self.loo_scales: list[float] = []
        self.sample_weights: list[float] = []
        self.usable_records: list[EvaluationRecord] = []
        self.y_mean: float = 0.0

        self._hetero_active: bool = False
        self._hetero_kind: str = "none"  # none | bounded
        self._hetero_lo: float = 0.0
        self._hetero_span: float = 1.0

    @property
    def A_inv(self) -> list[list[float]]:
        """Lazily inverted normal-equation matrix (leverage uses faster O(d^2/2) triangular solve)."""
        if self._A_inv_cache is None:
            self._A_inv_cache = cholesky_inverse(self.L_chol) if self.L_chol else []
        return self._A_inv_cache

    def _compute_y_obs(self, probe_scalars: dict[str, float]) -> float | None:
        if not self.shard_weights_obs or self.total_shard_weight <= 0.0:
            return None
        s = 0.0
        for pname, w in self.shard_weights_obs.items():
            if pname not in probe_scalars or not math.isfinite(probe_scalars[pname]):
                return None
            s += (w / self.total_shard_weight) * float(probe_scalars[pname])
        return s

    def _encode_row_with(
        self,
        feats: dict[str, float],
        keys: Sequence[str],
        means: Sequence[float],
        stds: Sequence[float],
        *,
        context: str | None = None,
        nl_transforms: Sequence[tuple[int, str]] = (),
        z_bounds: Sequence[tuple[float, float]] = (),
        ctx_levels: Sequence[str] = (),
        ctx_slope_col: int | None = None,
        ctx_slope_levels: Sequence[str] = (),
        rbf_centers: Sequence[Sequence[float]] = (),
        rbf_gamma: float = 0.5,
        interact_pairs: Sequence[tuple[int, int]] = (),
        apply_soft_z: bool = True,
    ) -> list[float]:
        zs: list[float] = []
        cap = self.soft_z_cap if (self.robust_huber and apply_soft_z) else 0.0
        for k, mu, sd in zip(keys, means, stds):
            val = float(feats.get(k, mu))
            if not math.isfinite(val):
                val = mu
            z = (val - mu) / sd
            if cap > 0.0 and abs(z) > cap:
                # Smooth soft-log compression outside [-cap, +cap] bounds extreme X-spike
                # extrapolation without distorting in-distribution points or raw leverage/OOD.
                z = math.copysign(cap + math.log1p(abs(z) - cap), z)
            zs.append(z)
        row = [1.0] + zs
        for col_idx, kind in nl_transforms:
            z = zs[col_idx]
            if kind == "slog":
                zc = max(-8.0, min(8.0, z))
                row.append(math.copysign(math.log1p(abs(zc)), zc))
            elif kind == "sq":
                # Natural-spline boundary clamping: never extrapolate quadratic curvature beyond calibration support
                if col_idx < len(z_bounds):
                    zlo, zhi = z_bounds[col_idx]
                    zc = max(zlo, min(zhi, z))
                else:
                    zc = max(-4.0, min(4.0, z))
                row.append((zc * zc - 1.0) / 1.41421356)
        for i_a, i_b in interact_pairs:
            # Support-clamped pairwise bilinear interaction (prevents tail extrapolation cliff)
            if i_a < len(z_bounds) and i_b < len(z_bounds):
                za = max(z_bounds[i_a][0], min(z_bounds[i_a][1], zs[i_a]))
                zb = max(z_bounds[i_b][0], min(z_bounds[i_b][1], zs[i_b]))
            else:
                za = max(-3.5, min(3.5, zs[i_a]))
                zb = max(-3.5, min(3.5, zs[i_b]))
            row.append((za * zb) / 2.0)
        if rbf_centers:
            # Strictly bounded [0, 1] Nystrom RBF features — zero polynomial tail cliff
            z_clamped = [max(-4.5, min(4.5, z)) for z in zs]
            for ctr in rbf_centers:
                d2 = 0.0
                for a, b in zip(z_clamped, ctr):
                    diff = a - b
                    d2 += diff * diff
                row.append(math.exp(-rbf_gamma * d2))
        for cl in ctx_levels:
            row.append(1.0 if context == cl else 0.0)
        if ctx_slope_col is not None and ctx_slope_levels and ctx_slope_col < len(zs):
            z_sc = max(-4.0, min(4.0, zs[ctx_slope_col]))
            for cl in ctx_slope_levels:
                row.append(z_sc if context == cl else 0.0)
        return row

    def _encode_row(
        self, feats: dict[str, float], *, context: str | None = None, apply_soft_z: bool = True
    ) -> list[float]:
        return self._encode_row_with(
            feats,
            self.feature_keys,
            self.means,
            self.stds,
            context=context,
            nl_transforms=self.nl_transforms,
            z_bounds=self.z_bounds,
            ctx_levels=self.ctx_levels,
            ctx_slope_col=self.ctx_slope_col,
            ctx_slope_levels=self.ctx_slope_levels,
            rbf_centers=self.rbf_centers,
            rbf_gamma=self.rbf_gamma,
            interact_pairs=self.interact_pairs,
            apply_soft_z=apply_soft_z,
        )

    def _fit_subset(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float] | None = None,
        *,
        nl_transforms: Sequence[tuple[int, str]] = (),
        ctx_levels: Sequence[str] = (),
        ctx_slope_col: int | None = None,
        ctx_slope_levels: Sequence[str] = (),
        rbf_centers: Sequence[Sequence[float]] = (),
        rbf_gamma: float = 0.5,
        interact_pairs: Sequence[tuple[int, int]] = (),
        recency_ws: Sequence[float] | None = None,
        need_resids: bool = True,
    ) -> dict[str, Any]:
        """Fit standardized (optionally Schweppe Huber-weighted) Ridge + analytical LOO."""
        n = len(usable)
        y_vals = [float(r.target_score) for r in usable] if ys is None else list(ys)  # type: ignore[arg-type]
        ws = [max(1e-6, float(r.audit_weight)) for r in usable]
        sc_key: tuple[Any, ...] | None = None
        if self._subset_cache is not None and recency_ws is None:
            rbf_key = (
                (round(float(rbf_gamma), 6), tuple(tuple(round(x, 6) for x in c) for c in rbf_centers))
                if rbf_centers
                else ()
            )
            sc_key = (
                keys,
                tuple(r.candidate_id for r in usable),
                self.use_remainder,
                tuple(sorted(self.shard_weights_obs.items())) if self.use_remainder else (),
                round(sum(y_vals), 6),
                round(sum(ws), 4),
                tuple(nl_transforms),
                tuple(ctx_levels),
                ctx_slope_col,
                tuple(ctx_slope_levels),
                rbf_key,
                tuple(interact_pairs),
            )
            hit = self._subset_cache.get(sc_key)
            if hit is not None:
                if need_resids and not hit["std_resids"]:
                    self._populate_resids(hit, keys, usable, y_vals)
                return {**hit, "ws": list(hit["ws"])}
        y_mean = sum(y_vals) / n
        p_lin = len(keys)
        p_nl = len(nl_transforms) + len(interact_pairs) + len(rbf_centers)
        p_ctx_int = len(ctx_levels)
        p_ctx_sl = len(ctx_slope_levels) if (ctx_slope_col is not None and ctx_slope_levels) else 0
        p = p_lin + p_nl + p_ctx_int + p_ctx_sl
        d = p + 1
        ctx_start = 1 + p_lin + p_nl
        slope_start = ctx_start + p_ctx_int
        slope_ridge = self.ctx_ridge * 2.0

        raw_cols: list[list[float]] = [[float(r.features[k]) for r in usable] for k in keys]
        is_pure_linear = (
            not nl_transforms
            and not interact_pairs
            and not rbf_centers
            and not ctx_levels
            and not ctx_slope_levels
        )
        cap_z = self.soft_z_cap if (self.robust_huber and self.soft_z_cap > 0.0) else 0.0

        def _weighted_design(
            wts: Sequence[float],
        ) -> tuple[
            list[float],
            list[float],
            list[tuple[float, float]],
            list[list[float]],
            list[list[float]],
            list[float],
            float,
        ]:
            ws_tot = max(sum(wts), 1e-12)
            ms: list[float] = []
            sds: list[float] = []
            zbs: list[tuple[float, float]] = []
            for col in raw_cols:
                mu = sum(rw * v for rw, v in zip(wts, col)) / ws_tot
                var = sum(rw * (v - mu) ** 2 for rw, v in zip(wts, col)) / ws_tot
                sd = math.sqrt(var) if var > 1e-12 else 1.0
                ms.append(mu)
                sds.append(sd)
                if nl_transforms or interact_pairs:
                    z_col = [(v - mu) / sd for v in col]
                    zbs.append((min(z_col), max(z_col)))
            if is_pure_linear:
                inv_sds = [1.0 / sd for sd in sds]
                X_mat = [[1.0] * d for _ in range(n)]
                if cap_z > 0.0:
                    for j in range(p_lin):
                        col = raw_cols[j]
                        mu = ms[j]
                        isd = inv_sds[j]
                        jp1 = j + 1
                        for i in range(n):
                            z = (col[i] - mu) * isd
                            if abs(z) > cap_z:
                                z = math.copysign(cap_z + math.log1p(abs(z) - cap_z), z)
                            X_mat[i][jp1] = z
                else:
                    for j in range(p_lin):
                        col = raw_cols[j]
                        mu = ms[j]
                        isd = inv_sds[j]
                        jp1 = j + 1
                        for i in range(n):
                            X_mat[i][jp1] = (col[i] - mu) * isd
            else:
                X_mat = [
                    self._encode_row_with(
                        r.features,
                        keys,
                        ms,
                        sds,
                        context=r.context,
                        nl_transforms=nl_transforms,
                        z_bounds=zbs,
                        ctx_levels=ctx_levels,
                        ctx_slope_col=ctx_slope_col,
                        ctx_slope_levels=ctx_slope_levels,
                        rbf_centers=rbf_centers,
                        rbf_gamma=rbf_gamma,
                        interact_pairs=interact_pairs,
                    )
                    for r in usable
                ]
            xtx = [[0.0] * d for _ in range(d)]
            xty = [0.0] * d
            for row, y_val, rw in zip(X_mat, y_vals, wts):
                for i in range(d):
                    ri = row[i] * rw
                    if ri == 0.0:
                        continue
                    xty[i] += ri * y_val
                    xtx_i = xtx[i]
                    for j in range(i, d):
                        xtx_i[j] += ri * row[j]
            for i in range(d):
                for j in range(i):
                    xtx[i][j] = xtx[j][i]
            return ms, sds, zbs, X_mat, xtx, xty, ws_tot

        irls_w = [1.0] * n
        scale_y = 0.0
        last_w_cur: list[float] | None = None
        last_des: (
            tuple[
                list[float],
                list[float],
                list[tuple[float, float]],
                list[list[float]],
                list[list[float]],
                list[float],
                float,
            ]
            | None
        ) = None
        if self.robust_huber and n >= 8 and p_lin > 0:
            y_med, scale_y = _robust_scale(y_vals)
            w_y0 = [1.0] * n
            if scale_y > 1e-6:
                thresh_y = self.huber_k * scale_y
                w_y0 = [1.0 if abs(y - y_med) <= thresh_y else (thresh_y / abs(y - y_med)) for y in y_vals]

            col_stats = [_robust_scale(col) for col in raw_cols]
            thresh_x = max(self.huber_k, 3.0)
            w_x = [1.0] * n
            active_dims = sum(1 for _, sc in col_stats if sc > 1e-6)
            if active_dims > 0:
                for i in range(n):
                    sq = 0.0
                    for j in range(p_lin):
                        cm, csc = col_stats[j]
                        if csc > 1e-6:
                            z = abs(raw_cols[j][i] - cm) / csc
                            sq += z * z
                    rx = math.sqrt(sq / active_dims)
                    if rx > thresh_x:
                        w_x[i] = max(1e-6, (thresh_x / rx) ** 4)

            w_cur = [max(1e-6, wy * wx) for wy, wx in zip(w_y0, w_x)]
            lam0 = min(self.ridge_grid) if self.ridge_grid else 0.1
            for _ in range(2):
                if (
                    last_w_cur is not None
                    and last_des is not None
                    and all(abs(a - b) <= 1e-12 for a, b in zip(w_cur, last_w_cur))
                ):
                    _, _, _, X0, XtX0, Xty0, _ = last_des
                else:
                    last_des = _weighted_design(w_cur)
                    last_w_cur = list(w_cur)
                    _, _, _, X0, XtX0, Xty0, _ = last_des
                A0 = [row[:] for row in XtX0]
                A0[0][0] += 1e-8
                for j in range(1, ctx_start):
                    A0[j][j] += lam0
                for j in range(ctx_start, slope_start):
                    A0[j][j] += max(lam0, self.ctx_ridge)
                for j in range(slope_start, d):
                    A0[j][j] += max(lam0, slope_ridge)
                beta0 = cholesky_solve(cholesky_decompose(A0), Xty0)
                res0 = [y - sum(b * x for b, x in zip(beta0, row)) for row, y in zip(X0, y_vals)]
                _, scale_r = _robust_scale(res0)
                scale_r = max(scale_r, 0.05 * scale_y) if scale_y > 1e-6 else scale_r
                if scale_r > 1e-6:
                    thresh_r = self.huber_k * scale_r
                    c_t = 5.5 * scale_r
                    w_cur = [
                        max(0.02, (1.0 - (res / c_t) ** 2) ** 2)
                        if abs(res) <= thresh_r
                        else (
                            max(0.02 * wx, ((1.0 - (res / c_t) ** 2) ** 2) * wx) if abs(res) < c_t else 1e-6
                        )
                        for res, wx in zip(res0, w_x)
                    ]
                else:
                    break
            irls_w = w_cur

        fit_w = (
            [max(1e-6, rw * tw) for rw, tw in zip(irls_w, recency_ws)] if recency_ws is not None else irls_w
        )
        if (
            last_w_cur is not None
            and last_des is not None
            and all(abs(a - b) <= 1e-12 for a, b in zip(fit_w, last_w_cur))
        ):
            means, stds, z_bounds, X, XtX, Xty, w_sum = last_des
        else:
            means, stds, z_bounds, X, XtX, Xty, w_sum = _weighted_design(fit_w)

        y_wmean = sum(rw * y for rw, y in zip(fit_w, y_vals)) / max(w_sum, 1e-12)
        err_cap = max(3.5 * scale_y, 1e-6) if (self.robust_huber and scale_y > 1e-6) else float("inf")
        r2_w: list[float] = []
        ss_tot_w = 0.0
        for y, rw in zip(y_vals, fit_w):
            dev = abs(y - y_wmean)
            ew = rw * (err_cap / dev) ** 2 if (rw < 0.5 and dev > err_cap) else rw
            r2_w.append(ew)
            ss_tot_w += ew * dev * dev
        r2_w_sum = sum(r2_w)

        best_mse = float("inf")
        best_state: tuple[float, list[float], list[list[float]], float] | None = None
        grid = self.ridge_grid if p > 0 else (1.0,)
        z_buf = [0.0] * d
        for lam in grid:
            A = [row[:] for row in XtX]
            A[0][0] += 1e-8
            for j in range(1, ctx_start):
                A[j][j] += lam
            for j in range(ctx_start, slope_start):
                A[j][j] += max(lam, self.ctx_ridge)
            for j in range(slope_start, d):
                A[j][j] += max(lam, slope_ridge)
            L = cholesky_decompose(A)
            beta = cholesky_solve(L, Xty)

            loo_errs_sq_w = 0.0
            if d == 2:
                b0, b1 = beta[0], beta[1]
                iL00 = 1.0 / L[0][0] if abs(L[0][0]) > 1e-15 else 0.0
                L10 = L[1][0]
                iL11 = 1.0 / L[1][1] if abs(L[1][1]) > 1e-15 else 0.0
                for row, y, rw, ew in zip(X, y_vals, fit_w, r2_w):
                    r0, r1 = row[0], row[1]
                    yhat = b0 * r0 + b1 * r1
                    z0 = r0 * iL00
                    z1 = (r1 - L10 * z0) * iL11
                    q_i = z0 * z0 + z1 * z1
                    h_ii = rw * q_i
                    denom = 1.0 - (min(h_ii, 0.95))
                    denom = max(denom, 0.05)
                    loo_err = (y - yhat) / denom
                    if rw < 0.5:
                        dy = abs(y - y_wmean)
                        point_cap = max(dy, err_cap)
                        score_err = -point_cap if loo_err < -point_cap else (min(loo_err, point_cap))
                    else:
                        score_err = loo_err
                    loo_errs_sq_w += ew * score_err * score_err
            else:
                inv_diag = [1.0 / L[k][k] if abs(L[k][k]) > 1e-15 else 0.0 for k in range(d)]
                for row, y, rw, ew in zip(X, y_vals, fit_w, r2_w):
                    yhat = 0.0
                    q_i = 0.0
                    for i in range(d):
                        ri = row[i]
                        yhat += beta[i] * ri
                        s_val = ri
                        Li = L[i]
                        for j in range(i):
                            s_val -= Li[j] * z_buf[j]
                        zi = s_val * inv_diag[i]
                        z_buf[i] = zi
                        q_i += zi * zi
                    h_ii = rw * q_i
                    denom = 1.0 - (min(h_ii, 0.95))
                    denom = max(denom, 0.05)
                    loo_err = (y - yhat) / denom
                    if rw < 0.5:
                        dy = abs(y - y_wmean)
                        point_cap = max(dy, err_cap)
                        score_err = -point_cap if loo_err < -point_cap else (min(loo_err, point_cap))
                    else:
                        score_err = loo_err
                    loo_errs_sq_w += ew * score_err * score_err

            mse = loo_errs_sq_w / max(r2_w_sum, 1e-12)
            if mse < best_mse:
                best_mse = mse
                r2 = 0.0 if ss_tot_w <= 1e-12 else max(0.0, min(1.0, 1.0 - loo_errs_sq_w / ss_tot_w))
                best_state = (lam, beta, L, r2)

        assert best_state is not None
        best_lam, beta, L, r2 = best_state
        pack: dict[str, Any] = {
            "mse": best_mse,
            "r2": r2,
            "means": means,
            "stds": stds,
            "z_bounds": z_bounds,
            "beta": beta,
            "L_chol": L,
            "lam": best_lam,
            "std_resids": [],
            "loo_preds": [],
            "loo_scales": [],
            "ws": ws,
            "y_mean": y_mean,
            "nl_transforms": list(nl_transforms),
            "ctx_levels": list(ctx_levels),
            "ctx_slope_col": ctx_slope_col,
            "ctx_slope_levels": list(ctx_slope_levels),
            "rbf_centers": list(rbf_centers),
            "rbf_gamma": float(rbf_gamma),
            "interact_pairs": list(interact_pairs),
            "_X": X,
            "_fit_w": fit_w,
        }
        if need_resids:
            self._populate_resids(pack, keys, usable, y_vals)
        if sc_key is not None and self._subset_cache is not None:
            if len(self._subset_cache) >= 2048:
                self._subset_cache.clear()
            self._subset_cache[sc_key] = pack
            return {**pack, "ws": list(pack["ws"])}
        return pack

    def _populate_resids(
        self,
        pack: dict[str, Any],
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float] | None,
    ) -> dict[str, Any]:
        """Compute exact leverage-scaled LOO residuals on an already-fitted pack without refitting."""
        if pack["std_resids"]:
            return pack
        X: list[list[float]] = pack["_X"]
        fit_w: list[float] = pack["_fit_w"]
        beta: list[float] = pack["beta"]
        L: list[list[float]] = pack["L_chol"]
        d = len(beta)
        y_vals = [float(r.target_score) for r in usable] if ys is None else list(ys)  # type: ignore[arg-type]
        X_raw = (
            [
                self._encode_row_with(
                    r.features,
                    keys,
                    pack["means"],
                    pack["stds"],
                    context=r.context,
                    nl_transforms=pack["nl_transforms"],
                    z_bounds=pack["z_bounds"],
                    ctx_levels=pack["ctx_levels"],
                    ctx_slope_col=pack["ctx_slope_col"],
                    ctx_slope_levels=pack["ctx_slope_levels"],
                    rbf_centers=pack["rbf_centers"],
                    rbf_gamma=pack["rbf_gamma"],
                    interact_pairs=pack["interact_pairs"],
                    apply_soft_z=False,
                )
                for r in usable
            ]
            if (self.robust_huber and self.soft_z_cap > 0.0 and self.use_leverage_scaling)
            else X
        )
        inv_diag = [1.0 / L[k][k] if abs(L[k][k]) > 1e-15 else 0.0 for k in range(d)]
        z_buf = [0.0] * d
        std_resids: list[float] = []
        loo_preds: list[float] = []
        loo_scales: list[float] = []
        for row, raw_row, y, rw in zip(X, X_raw, y_vals, fit_w):
            yhat = 0.0
            q_i = 0.0
            for i in range(d):
                ri = row[i]
                yhat += beta[i] * ri
                s_val = ri
                Li = L[i]
                for j in range(i):
                    s_val -= Li[j] * z_buf[j]
                zi = s_val * inv_diag[i]
                z_buf[i] = zi
                q_i += zi * zi
            denom = max(0.05, 1.0 - min(0.95, rw * q_i))
            loo_err = (y - yhat) / denom
            loo_preds.append(y - loo_err)
            if self.use_leverage_scaling:
                if raw_row is row:
                    q_raw = q_i
                else:
                    q_r = 0.0
                    for i in range(d):
                        s_val = raw_row[i]
                        Li = L[i]
                        for j in range(i):
                            s_val -= Li[j] * z_buf[j]
                        zi = s_val * inv_diag[i]
                        z_buf[i] = zi
                        q_r += zi * zi
                    q_raw = max(q_r, q_i)
                s_loo = math.sqrt(1.0 + q_raw / denom)
                loo_scales.append(s_loo)
                std_resids.append(loo_err / s_loo)
            else:
                loo_scales.append(1.0)
                std_resids.append(loo_err)
        pack["std_resids"] = std_resids
        pack["loo_preds"] = loo_preds
        pack["loo_scales"] = loo_scales
        return pack

    @staticmethod
    def _pick_within_ctx_slope_col(
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
        elig_ctx: Sequence[str],
    ) -> int:
        """Select feature maximizing weighted within-context |corr(x, y | ctx)| (sign-flip invariant)."""
        if len(keys) == 1:
            return 0
        by_ctx: dict[str, list[int]] = {c: [] for c in elig_ctx}
        for i, r in enumerate(usable):
            if r.context in by_ctx:
                by_ctx[r.context].append(i)
        best_j = 0
        best_sc = -1.0
        for j, k in enumerate(keys):
            num = 0.0
            den = 0.0
            for idxs in by_ctx.values():
                m = len(idxs)
                if m < 3:
                    continue
                xs = [float(usable[i].features[k]) for i in idxs]
                y_sub = [ys[i] for i in idxs]
                mx = sum(xs) / m
                my = sum(y_sub) / m
                vx = sum((a - mx) ** 2 for a in xs)
                vy = sum((b - my) ** 2 for b in y_sub)
                if vx > 1e-12 and vy > 1e-12:
                    r_c = abs(sum((a - mx) * (b - my) for a, b in zip(xs, y_sub)) / math.sqrt(vx * vy))
                    num += m * r_c
                    den += m
            sc = num / max(1.0, den)
            if sc > best_sc:
                best_sc = sc
                best_j = j
        return best_j

    @staticmethod
    def _build_nystrom_rbf(
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        means: Sequence[float],
        stds: Sequence[float],
        max_landmarks: int = 8,
    ) -> tuple[list[list[float]], float]:
        """Deterministic farthest-point Nystrom RBF landmark selection in standardized z-space."""
        n = len(usable)
        m = min(max(4, max_landmarks), max(4, n // 4))
        Z = [
            [max(-4.5, min(4.5, (float(r.features[k]) - mu) / sd)) for k, mu, sd in zip(keys, means, stds)]
            for r in usable
        ]
        first = min(range(n), key=lambda i: sum(v * v for v in Z[i]))
        chosen = [first]
        min_d2 = [sum((a - b) ** 2 for a, b in zip(Z[i], Z[first])) for i in range(n)]
        for _ in range(m - 1):
            nxt = max(range(n), key=lambda i: min_d2[i])
            if min_d2[nxt] <= 1e-9:
                break
            chosen.append(nxt)
            zn = Z[nxt]
            for i in range(n):
                d2 = sum((a - b) ** 2 for a, b in zip(Z[i], zn))
                min_d2[i] = min(min_d2[i], d2)
        centers = [Z[i] for i in chosen]
        d2s = [
            sum((a - b) ** 2 for a, b in zip(centers[i], centers[j]))
            for i in range(len(centers))
            for j in range(i + 1, len(centers))
        ]
        med_d2 = sorted(d2s)[len(d2s) // 2] if d2s else float(len(keys))
        gamma = 1.0 / max(0.5, 1.5 * med_d2)
        return centers, gamma

    def _non_widening_upgrade(
        self,
        base_pack: dict[str, Any],
        cand_pack: dict[str, Any],
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
        *,
        max_q_ratio: float = 1.05,
    ) -> dict[str, Any] | None:
        """Populate residuals for a candidate basis upgrade and accept only if q95 does not widen."""
        full_cand = self._populate_resids(cand_pack, keys, usable, ys)
        q_base = weighted_conformal_quantile(
            base_pack["std_resids"], base_pack["ws"], 0.95, strict_finite_sample=False
        )
        q_cand = weighted_conformal_quantile(
            full_cand["std_resids"], full_cand["ws"], 0.95, strict_finite_sample=False
        )
        if (
            math.isfinite(q_base)
            and math.isfinite(q_cand)
            and q_cand > max(q_base * max_q_ratio, q_base + 1e-6)
        ):
            return None
        return full_cand

    def _probe_partial_r2(
        self,
        pack: dict[str, Any],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
        ctx_levels: Sequence[str],
    ) -> float:
        """Compute probe-attributable partial R^2 beyond context intercepts alone."""
        if not ctx_levels:
            return float(pack["r2"])
        ctx_only = self._fit_subset((), usable, ys, ctx_levels=ctx_levels, need_resids=False)
        ctx_mse = max(1e-12, float(ctx_only["mse"]))
        return max(0.0, min(1.0, 1.0 - float(pack["mse"]) / ctx_mse))

    def _maybe_upgrade_basis_and_ctx(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
        base_pack: dict[str, Any],
        full_keys: tuple[str, ...] | None = None,
    ) -> tuple[tuple[str, ...], dict[str, Any], float, bool]:
        """Optionally add LOO-gated hierarchical context intercepts/slopes, monotone-first
        nonlinearity, bounded Nystrom RBF / anti-collinear pairwise interactions, and drift NexCP."""
        cur_keys = keys
        best_pack = base_pack
        probe_partial_r2 = float(base_pack["r2"])
        n = len(usable)
        ctx_levels: list[str] = []
        ctx_slope_col: int | None = None
        ctx_slope_levels: list[str] = []
        rbf_centers: list[list[float]] = []
        rbf_gamma = 0.5
        interact_pairs: list[tuple[int, int]] = []

        # 1. Optional ridge-penalized context intercepts & partial-pooling ctx x slope
        if self.use_context_intercepts and n >= 12 and len(cur_keys) >= 1:
            counts: dict[str, int] = {}
            for r in usable:
                if r.context is not None:
                    counts[r.context] = counts.get(r.context, 0) + 1
            elig_ctx = sorted(c for c, cnt in counts.items() if cnt >= 3)
            if len(elig_ctx) >= 2 and len(elig_ctx) <= max(2, n // 5):
                cand_pack = self._fit_subset(cur_keys, usable, ys, ctx_levels=elig_ctx, need_resids=False)
                if cand_pack["mse"] < best_pack["mse"] * 0.96 and cand_pack["r2"] > best_pack["r2"] + 0.02:
                    accepted = self._non_widening_upgrade(
                        best_pack, cand_pack, cur_keys, usable, ys, max_q_ratio=1.15
                    )
                    if accepted is not None:
                        best_pack = accepted
                        ctx_levels = elig_ctx
                        probe_partial_r2 = self._probe_partial_r2(best_pack, usable, ys, ctx_levels)

            # Strict-gated hierarchical partial-pooling ctx x slope (un-nested from n//5; works even
            # when opposing context slopes cancel global linear correlation to ~0)
            if self.use_context_slopes and n >= 16 and best_pack["r2"] < 0.92:
                elig_sl = sorted(c for c, cnt in counts.items() if cnt >= 3)
                slope_keys = (
                    full_keys
                    if (
                        full_keys is not None
                        and len(full_keys) > len(cur_keys)
                        and len(full_keys) <= 5
                        and best_pack["r2"] < 0.35
                    )
                    else cur_keys
                )
                if len(elig_sl) >= 2 and len(elig_ctx) + len(elig_sl) + len(slope_keys) + 2 < int(0.75 * n):
                    top_col = self._pick_within_ctx_slope_col(slope_keys, usable, ys, elig_sl)
                    use_sl_keys = (slope_keys[top_col],) if slope_keys is not cur_keys else cur_keys
                    use_top_col = 0 if slope_keys is not cur_keys else top_col
                    sp_pack = self._fit_subset(
                        use_sl_keys,
                        usable,
                        ys,
                        ctx_levels=elig_ctx,
                        ctx_slope_col=use_top_col,
                        ctx_slope_levels=elig_sl,
                        need_resids=False,
                    )
                    if sp_pack["mse"] < best_pack["mse"] * 0.80 and sp_pack["r2"] > best_pack["r2"] + 0.08:
                        accepted = self._non_widening_upgrade(best_pack, sp_pack, use_sl_keys, usable, ys)
                        if accepted is not None:
                            cur_keys = use_sl_keys
                            best_pack = accepted
                            ctx_levels = elig_ctx
                            ctx_slope_col = use_top_col
                            ctx_slope_levels = elig_sl
                            probe_partial_r2 = self._probe_partial_r2(best_pack, usable, ys, ctx_levels)

        # 2. Monotone-first, natural-boundary LOO-gated nonlinearity
        if self.nonlinear_basis and n >= 16 and 1 <= len(cur_keys) <= 5:
            best_nl: list[tuple[int, str]] = []
            cur_pack = best_pack

            for _ in range(min(2, len(cur_keys))):
                best_mono = None
                for col_idx in range(len(cur_keys)):
                    if (col_idx, "slog") in best_nl:
                        continue
                    trial_nl = best_nl + [(col_idx, "slog")]
                    if len(cur_keys) + len(trial_nl) + len(ctx_levels) + len(ctx_slope_levels) + 2 >= n // 2:
                        continue
                    tp = self._fit_subset(
                        cur_keys,
                        usable,
                        ys,
                        nl_transforms=trial_nl,
                        ctx_levels=ctx_levels,
                        ctx_slope_col=ctx_slope_col,
                        ctx_slope_levels=ctx_slope_levels,
                        need_resids=False,
                    )
                    if (
                        tp["r2"] - cur_pack["r2"] >= self.nl_r2_gain
                        and tp["mse"] < cur_pack["mse"] * 0.92
                        and (best_mono is None or tp["mse"] < best_mono[0])
                    ):
                        best_mono = (tp["mse"], trial_nl, tp)
                if best_mono is None:
                    break
                best_nl = best_mono[1]
                cur_pack = self._populate_resids(best_mono[2], cur_keys, usable, ys)

            sq_gain_req = max(0.06, self.nl_r2_gain + 0.01)
            if len(best_nl) < min(2, len(cur_keys)):
                best_sq = None
                for col_idx in range(len(cur_keys)):
                    if any(ci == col_idx for ci, _ in best_nl):
                        continue
                    trial_nl = best_nl + [(col_idx, "sq")]
                    if len(cur_keys) + len(trial_nl) + len(ctx_levels) + len(ctx_slope_levels) + 2 >= n // 2:
                        continue
                    tp = self._fit_subset(
                        cur_keys,
                        usable,
                        ys,
                        nl_transforms=trial_nl,
                        ctx_levels=ctx_levels,
                        ctx_slope_col=ctx_slope_col,
                        ctx_slope_levels=ctx_slope_levels,
                        need_resids=False,
                    )
                    if tp["r2"] - cur_pack["r2"] >= sq_gain_req and tp["mse"] < cur_pack["mse"] * 0.90:
                        b_lin = tp["beta"][1 + col_idx]
                        b_sq = tp["beta"][1 + len(cur_keys) + len(best_nl)]
                        if abs(b_sq) > 1e-6:
                            vertex_z = -b_lin / (math.sqrt(2.0) * b_sq)
                            mu_c, sd_c = tp["means"][col_idx], tp["stds"][col_idx]
                            z_sorted = sorted(
                                (float(r.features[cur_keys[col_idx]]) - mu_c) / sd_c for r in usable
                            )
                            z_lo_in = z_sorted[max(0, int(0.15 * n))]
                            z_hi_in = z_sorted[min(n - 1, int(0.85 * n))]
                            if z_lo_in <= vertex_z <= z_hi_in and (best_sq is None or tp["mse"] < best_sq[0]):
                                best_sq = (tp["mse"], trial_nl, tp)
                if best_sq is not None:
                    best_nl = best_sq[1]
                    cur_pack = self._populate_resids(best_sq[2], cur_keys, usable, ys)

            if cur_pack is not best_pack:
                best_pack = cur_pack
                probe_partial_r2 = self._probe_partial_r2(best_pack, usable, ys, ctx_levels)

        # 3. Strict LOO-gated anti-collinear pairwise interaction & bounded Nystrom RBF kernel basis
        if self.nonlinear_basis and self.kernel_basis and n >= 16 and best_pack["r2"] < 0.88:
            req_gain = max(0.08, self.nl_r2_gain + 0.03)
            k_cands = [cur_keys]
            if (
                full_keys is not None
                and full_keys != cur_keys
                and 2 <= len(full_keys) <= 5
                and best_pack["r2"] < 0.50
                and ctx_slope_col is None
            ):
                k_cands.append(full_keys)

            best_ip_meta: (
                tuple[float, tuple[str, ...], list[tuple[int, int]], list[tuple[int, str]], dict[str, Any]]
                | None
            ) = None
            for trial_ks in k_cands:
                if not (2 <= len(trial_ks) <= 6) or len(trial_ks) + len(ctx_levels) + 3 >= int(0.65 * n):
                    continue
                nl_use = best_pack["nl_transforms"] if trial_ks == cur_keys else []
                if trial_ks == cur_keys and len(best_pack["beta"]) >= 1 + len(trial_ks):
                    lin_b = best_pack["beta"][1 : 1 + len(trial_ks)]
                    top_idxs = sorted(range(len(trial_ks)), key=lambda idx: abs(lin_b[idx]), reverse=True)[:4]
                else:
                    top_idxs = list(range(min(4, len(trial_ks))))
                cand_pairs = [
                    (top_idxs[a], top_idxs[b])
                    for a in range(len(top_idxs))
                    for b in range(a + 1, len(top_idxs))
                ]
                for pair in cand_pairs:
                    # Reject collinear pairs (|corr| >= 0.60): z_a*z_b on collinear monotone proxies
                    # degenerates into an unguarded z^2 parabola that can bend tails downward.
                    i_a, i_b = pair
                    xa = [float(r.features[trial_ks[i_a]]) for r in usable]
                    xb = [float(r.features[trial_ks[i_b]]) for r in usable]
                    ma, mb = sum(xa) / n, sum(xb) / n
                    va = sum((v - ma) ** 2 for v in xa)
                    vb = sum((v - mb) ** 2 for v in xb)
                    if va > 1e-12 and vb > 1e-12:
                        r_ab = abs(sum((a - ma) * (b - mb) for a, b in zip(xa, xb)) / math.sqrt(va * vb))
                        if r_ab >= 0.60:
                            continue
                    tp = self._fit_subset(
                        trial_ks,
                        usable,
                        ys,
                        nl_transforms=nl_use,
                        ctx_levels=ctx_levels,
                        ctx_slope_col=ctx_slope_col if trial_ks == cur_keys else None,
                        ctx_slope_levels=ctx_slope_levels if trial_ks == cur_keys else (),
                        interact_pairs=[pair],
                        need_resids=False,
                    )
                    if (
                        tp["r2"] - best_pack["r2"] >= req_gain
                        and tp["mse"] < best_pack["mse"] * 0.82
                        and (best_ip_meta is None or tp["mse"] < best_ip_meta[0])
                    ):
                        best_ip_meta = (tp["mse"], trial_ks, [pair], nl_use, tp)
            if best_ip_meta is not None:
                _, ip_ks, ip_pairs, _, tp_win = best_ip_meta
                accepted = self._non_widening_upgrade(best_pack, tp_win, ip_ks, usable, ys)
                if accepted is not None:
                    cur_keys = ip_ks
                    interact_pairs = ip_pairs
                    best_pack = accepted

            # Always let bounded Nystrom RBF compete against linear / pairwise interaction by LOO MSE
            best_rbf_meta: (
                tuple[float, tuple[str, ...], list[list[float]], float, list[tuple[int, str]], dict[str, Any]]
                | None
            ) = None
            if best_pack["r2"] < 0.88:
                for trial_ks in k_cands:
                    if not (1 <= len(trial_ks) <= 6):
                        continue
                    nl_use = best_pack["nl_transforms"] if trial_ks == cur_keys else []
                    base_ref = (
                        best_pack
                        if trial_ks == cur_keys
                        else self._fit_subset(trial_ks, usable, ys, ctx_levels=ctx_levels, need_resids=False)
                    )
                    ctrs, gam = self._build_nystrom_rbf(trial_ks, usable, base_ref["means"], base_ref["stds"])
                    sl_cnt = len(ctx_slope_levels) if trial_ks == cur_keys else 0
                    if len(trial_ks) + len(ctrs) + len(ctx_levels) + sl_cnt + 2 < int(0.62 * n):
                        kp = self._fit_subset(
                            trial_ks,
                            usable,
                            ys,
                            nl_transforms=nl_use,
                            ctx_levels=ctx_levels,
                            ctx_slope_col=ctx_slope_col if trial_ks == cur_keys else None,
                            ctx_slope_levels=ctx_slope_levels if trial_ks == cur_keys else (),
                            rbf_centers=ctrs,
                            rbf_gamma=gam,
                            need_resids=False,
                        )
                        if (
                            kp["r2"] - best_pack["r2"] >= req_gain
                            and kp["mse"] < best_pack["mse"] * 0.80
                            and (best_rbf_meta is None or kp["mse"] < best_rbf_meta[0])
                        ):
                            best_rbf_meta = (kp["mse"], trial_ks, ctrs, gam, nl_use, kp)
            if best_rbf_meta is not None:
                _, rk_ks, rk_ctrs, rk_gam, _, kp_win = best_rbf_meta
                accepted = self._non_widening_upgrade(best_pack, kp_win, rk_ks, usable, ys)
                if accepted is not None:
                    cur_keys = rk_ks
                    interact_pairs = []
                    rbf_centers, rbf_gamma = rk_ctrs, rk_gam
                    best_pack = accepted

            if interact_pairs or rbf_centers:
                probe_partial_r2 = self._probe_partial_r2(best_pack, usable, ys, ctx_levels)

        # 4. Forced online OOS regime-reset OR crash-immune Welch change-point NexCP (Barber et al. 2023)
        drift_active = False
        rec_ws: list[float] | None = None
        if (
            self.drift_adaptation
            and (self.forced_reset_cid is not None or self.forced_reset_after_cids)
            and n >= 12
        ):
            split_k = -1
            for i, r in enumerate(usable):
                if r.candidate_id == self.forced_reset_cid or r.candidate_id in self.forced_reset_after_cids:
                    split_k = i
                    break
            if 4 <= split_k <= n - 2:
                rec_ws = [
                    0.06 * (0.94 ** (split_k - 1 - i)) if i < split_k else (0.98 ** (n - 1 - i))
                    for i in range(n)
                ]

        if rec_ws is None and self.drift_adaptation and n >= 18 and best_pack["std_resids"]:
            res_s = best_pack["std_resids"]
            r_med, r_sc = _robust_scale(res_s)
            r_clean = (
                [max(r_med - 3.0 * r_sc, min(r_med + 3.0 * r_sc, x)) for x in res_s]
                if r_sc > 1e-9
                else list(res_s)
            )
            best_t = 0.0
            best_k = -1
            min_tail = max(5, len(ctx_slope_levels) + 4) if ctx_slope_levels else 5
            for k in range(max(8, n - 26), n - min_tail + 1):
                old_r = r_clean[:k]
                new_r = r_clean[k:]
                m1 = sum(old_r) / len(old_r)
                m2 = sum(new_r) / len(new_r)
                if r_sc > 1e-9 and (m2 - m1) < 0.75 * r_sc:
                    continue
                v1 = sum((x - m1) ** 2 for x in old_r) / max(1, len(old_r) - 1)
                v2 = sum((x - m2) ** 2 for x in new_r) / max(1, len(new_r) - 1)
                v2_eff = max(v2, 0.5 * v1)
                t_val = (m2 - m1) / math.sqrt(v1 / len(old_r) + v2_eff / len(new_r) + 1e-9)
                if t_val > best_t:
                    best_t, best_k = t_val, k
            if best_t >= 3.0:
                split_k = best_k
                rec_ws = [
                    0.08 * (0.94 ** (split_k - 1 - i)) if i < split_k else (0.97 ** (n - 1 - i))
                    for i in range(n)
                ]
            else:
                t_m = 0.5 * (n - 1)
                r_m = sum(r_clean) / n
                vt = sum((i - t_m) ** 2 for i in range(n))
                vr = sum((r - r_m) ** 2 for r in r_clean)
                if vt > 1e-12 and vr > 1e-12:
                    corr_t = sum((i - t_m) * (r - r_m) for i, r in enumerate(r_clean)) / math.sqrt(vt * vr)
                    if corr_t >= 0.32:
                        rec_ws = [0.94 ** (n - 1 - i) for i in range(n)]

        if rec_ws is not None:
            pre_drift_pack = best_pack
            rec_pack = self._fit_subset(
                cur_keys,
                usable,
                ys,
                nl_transforms=best_pack["nl_transforms"],
                ctx_levels=ctx_levels,
                ctx_slope_col=ctx_slope_col,
                ctx_slope_levels=ctx_slope_levels,
                rbf_centers=rbf_centers,
                rbf_gamma=rbf_gamma,
                interact_pairs=interact_pairs,
                recency_ws=rec_ws,
                need_resids=True,
            )
            # NexCP Basis DoF Guard: when low post-reset effective sample size collapses a
            # nonlinear/interaction/RBF basis fit, try a simpler linear recency refit first;
            # otherwise preserve the stable nonlinear mean fit with NexCP recency calibration
            # weights (Barber et al. 2023) so VOI does not permanently abandon the probe.
            if (
                (rbf_centers or interact_pairs or pre_drift_pack["nl_transforms"])
                and pre_drift_pack["r2"] >= 0.30
                and rec_pack["r2"] < 0.15
                and (pre_drift_pack["r2"] - rec_pack["r2"]) >= 0.25
            ):
                lin_rec = self._fit_subset(
                    cur_keys,
                    usable,
                    ys,
                    ctx_levels=ctx_levels,
                    ctx_slope_col=ctx_slope_col,
                    ctx_slope_levels=ctx_slope_levels,
                    recency_ws=rec_ws,
                    need_resids=True,
                )
                if lin_rec["r2"] >= 0.25:
                    best_pack = lin_rec
                else:
                    best_pack = dict(pre_drift_pack)
                    best_pack["ws"] = list(pre_drift_pack["ws"])
            else:
                best_pack = rec_pack
            best_pack["ws"] = [w * rw for w, rw in zip(best_pack["ws"], rec_ws)]
            drift_active = True

        return cur_keys, best_pack, probe_partial_r2, drift_active

    def _apply_hetero_bounds(self, std_resids: list[float], loo_preds: list[float]) -> list[float]:
        """First-principles bounded heteroscedasticity: concave Bernoulli variance envelope
        when score_bounds=(lo, hi) is specified; exact homoscedastic conformal otherwise."""
        self._hetero_active = False
        self._hetero_kind = "none"
        n = len(std_resids)
        if not self.heteroscedastic_bounds or self.score_bounds is None or n < 16 or not loo_preds:
            return std_resids

        b_lo, b_hi = self.score_bounds
        span = max(1e-6, b_hi - b_lo)
        abs_r = [abs(r) for r in std_resids]
        raw_sig = [
            math.sqrt(max(0.15, (p := min(0.96, max(0.04, (yp - b_lo) / span))) * (1.0 - p) / 0.25))
            for yp in loo_preds
        ]
        m_s = sum(raw_sig) / n
        m_r = sum(abs_r) / n
        v_s = sum((x - m_s) ** 2 for x in raw_sig)
        v_r = sum((y - m_r) ** 2 for y in abs_r)
        if v_s > 1e-12 and v_r > 1e-12:
            corr = sum((x - m_s) * (y - m_r) for x, y in zip(raw_sig, abs_r)) / math.sqrt(v_s * v_r)
            if corr >= 0.20:
                self._hetero_active = True
                self._hetero_kind = "bounded"
                self._hetero_lo = b_lo
                self._hetero_span = span
                return [r / (0.35 + 0.65 * s) for r, s in zip(std_resids, raw_sig)]
        return std_resids

    def _hetero_mult(self, pred: float) -> float:
        if not self._hetero_active:
            return 1.0
        p_hat = min(0.96, max(0.04, (pred - self._hetero_lo) / self._hetero_span))
        s = math.sqrt(max(0.15, p_hat * (1.0 - p_hat) / 0.25))
        return 0.35 + 0.65 * s

    def _apply_fitted_subset(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        pack: dict[str, Any],
        probe_partial_r2: float | None = None,
        drift_active: bool = False,
    ) -> ConformalSurrogate:
        self.feature_keys = keys
        self.usable_records = list(usable)
        self.n_samples = len(usable)
        self.means = pack["means"]
        self.stds = pack["stds"]
        self.z_bounds = pack["z_bounds"]
        self.nl_transforms = pack["nl_transforms"]
        self.ctx_levels = pack["ctx_levels"]
        self.ctx_slope_col = pack["ctx_slope_col"]
        self.ctx_slope_levels = pack["ctx_slope_levels"]
        self.rbf_centers = pack["rbf_centers"]
        self.rbf_gamma = pack["rbf_gamma"]
        self.interact_pairs = pack["interact_pairs"]
        self.beta = pack["beta"]
        self.L_chol = pack["L_chol"]
        self._A_inv_cache = None
        self.best_lambda = pack["lam"]
        self.loo_preds = pack["loo_preds"]
        self.loo_scales = pack["loo_scales"]
        self.loo_residuals_std = self._apply_hetero_bounds(pack["std_resids"], pack["loo_preds"])
        self.loo_r2 = float(pack["r2"])
        self.probe_partial_r2 = self.loo_r2 if probe_partial_r2 is None else float(probe_partial_r2)
        self.sample_weights = pack["ws"]
        self.y_mean = pack["y_mean"]
        self.drift_active = bool(drift_active)

        if self.use_remainder:
            tot_ys = [float(r.target_score) for r in usable]  # type: ignore[arg-type]
            t_mean = sum(tot_ys) / len(tot_ys)
            ss_tot = sum((y - t_mean) ** 2 for y in tot_ys)
            ss_err = 0.0
            for r, lp in zip(usable, self.loo_preds):
                y_obs = self._compute_y_obs(r.probe_scalars)
                assert y_obs is not None
                ss_err += (float(r.target_score) - (y_obs + self.w_rem_frac * lp)) ** 2  # type: ignore[arg-type]
            self.total_effective_r2 = 0.0 if ss_tot <= 1e-12 else max(0.0, min(1.0, 1.0 - ss_err / ss_tot))
        else:
            self.total_effective_r2 = self.loo_r2
        return self

    def fit(self, records: Sequence[EvaluationRecord]) -> ConformalSurrogate:
        """Fit standardized Ridge over labeled archive records, pruning uncalibrated sparse keys."""
        self.feature_keys = self.requested_feature_keys
        self.n_samples = 0
        self.means = []
        self.stds = []
        self.z_bounds = []
        self.nl_transforms = []
        self.ctx_levels = []
        self.ctx_slope_col = None
        self.ctx_slope_levels = []
        self.rbf_centers = []
        self.rbf_gamma = 0.5
        self.interact_pairs = []
        self.beta = []
        self.L_chol = []
        self._A_inv_cache = None
        self.best_lambda = 1.0
        self.loo_r2 = 0.0
        self.total_effective_r2 = 0.0
        self.probe_partial_r2 = 0.0
        self.loo_residuals_std = []
        self.loo_preds = []
        self.loo_scales = []
        self.sample_weights = []
        self.usable_records = []
        self.y_mean = 0.0
        self.use_remainder = False
        self.w_obs_frac = 0.0
        self.w_rem_frac = 1.0
        self._hetero_active = False
        self.drift_active = False

        labeled = [
            r
            for r in records
            if not r.invalid and r.target_score is not None and math.isfinite(r.target_score)
        ]
        if not labeled:
            return self

        # Enable exact additive-shard remainder regression when partial target shards are observed
        if self.shard_weights_obs and self.total_shard_weight > 0.0:
            w_obs = sum(self.shard_weights_obs.values()) / self.total_shard_weight
            if 0.01 < w_obs < 0.99:
                rem_labeled = [r for r in labeled if self._compute_y_obs(r.probe_scalars) is not None]
                if len(rem_labeled) >= 4:
                    labeled = rem_labeled
                    self.use_remainder = True
                    self.w_obs_frac = w_obs
                    self.w_rem_frac = 1.0 - w_obs

        def _extract_ys(recs: Sequence[EvaluationRecord]) -> list[float]:
            if not self.use_remainder:
                return [float(r.target_score) for r in recs]  # type: ignore[arg-type]
            return [
                (float(r.target_score) - self._compute_y_obs(r.probe_scalars)) / self.w_rem_frac  # type: ignore[operator,arg-type]
                for r in recs
            ]

        if not self.requested_feature_keys:
            ys = _extract_ys(labeled)
            return self._apply_fitted_subset((), labeled, self._fit_subset((), labeled, ys))

        key_idxs: dict[str, frozenset[int]] = {}
        for k in self.requested_feature_keys:
            probe_prefix = k.split(".", 1)[0]
            idxs = frozenset(
                i
                for i, r in enumerate(labeled)
                if k in r.features
                and math.isfinite(r.features[k])
                and (
                    not self.exclude_in_sample
                    or (k not in r.in_sample_probes and probe_prefix not in r.in_sample_probes)
                )
            )
            if idxs:
                key_idxs[k] = idxs

        if not key_idxs:
            self.feature_keys = ()
            return self

        present_keys = tuple(sorted(key_idxs))
        max_cov = max(len(s) for s in key_idxs.values())
        joint_idxs = frozenset.intersection(*(key_idxs[k] for k in present_keys))

        if len(present_keys) == 1:
            usable = [labeled[i] for i in sorted(joint_idxs)]
            ys = _extract_ys(usable)
            win_ks, pack, pr2, da = self._maybe_upgrade_basis_and_ctx(
                present_keys, usable, ys, self._fit_subset(present_keys, usable, ys), full_keys=present_keys
            )
            return self._apply_fitted_subset(win_ks, usable, pack, pr2, da)

        if len(joint_idxs) >= max_cov:
            usable = [labeled[i] for i in sorted(joint_idxs)]
            ys = _extract_ys(usable)
            pf_ks = self._prefilter_highdim(present_keys, usable, ys)
            win_ks, win_pack = self._prune_dense_features(
                pf_ks, usable, ys, self._fit_subset(pf_ks, usable, ys)
            )
            win_ks, win_pack, pr2, da = self._maybe_upgrade_basis_and_ctx(
                win_ks, usable, ys, win_pack, full_keys=pf_ks
            )
            return self._apply_fitted_subset(win_ks, usable, win_pack, pr2, da)

        grouped: dict[tuple[str, frozenset[int]], list[str]] = {}
        for k in present_keys:
            grouped.setdefault((k.split(".", 1)[0], key_idxs[k]), []).append(k)
        groups = sorted(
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
            scored_drops = []
            for drop_i in range(len(cur_groups)):
                rem = cur_groups[:drop_i] + cur_groups[drop_i + 1 :]
                rem_ks, rem_idxs = _joint(rem)
                scored_drops.append(
                    (len(rem_idxs), -len(cur_groups[drop_i][1]), cur_groups[drop_i][0], rem, rem_ks, rem_idxs)
                )
            best_n = max(x[0] for x in scored_drops)
            for n_rem, _, _, _, rem_ks, rem_idxs in scored_drops:
                if n_rem == best_n and rem_ks not in cand_map:
                    cand_map[rem_ks] = rem_idxs
            scored_drops.sort(key=lambda x: (-x[0], -x[1], x[2]))
            cur_groups = scored_drops[0][3]
            idxs = scored_drops[0][5]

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
            ys = _extract_ys(usable)
            return self._apply_fitted_subset(best_ks, usable, self._fit_subset(best_ks, usable, ys))

        max_valid_n = max(len(c_idxs) for _, c_idxs in valid_cands)
        dense_thresh = max(4, math.ceil(0.75 * max_valid_n))
        dense_cands = [(c_ks, c_idxs) for c_ks, c_idxs in valid_cands if len(c_idxs) >= dense_thresh]
        sparse_cands = [(c_ks, c_idxs) for c_ks, c_idxs in valid_cands if 8 <= len(c_idxs) < dense_thresh]

        best_dense = None
        for c_ks, c_idxs in dense_cands:
            usable = [labeled[i] for i in sorted(c_idxs)]
            ys = _extract_ys(usable)
            pf_ks = self._prefilter_highdim(c_ks, usable, ys)
            pack = self._fit_subset(pf_ks, usable, ys, need_resids=False)
            rank = (round(pack["r2"], 6), -pack["mse"], len(usable), len(pf_ks))
            if best_dense is None or rank > best_dense[0]:
                best_dense = (rank, pf_ks, usable, ys, pack)

        assert best_dense is not None
        winner = best_dense
        best_dense_r2 = best_dense[4]["r2"]

        best_sparse = None
        for c_ks, c_idxs in sparse_cands:
            usable = [labeled[i] for i in sorted(c_idxs)]
            ys = _extract_ys(usable)
            pf_ks = self._prefilter_highdim(c_ks, usable, ys)
            pack = self._fit_subset(pf_ks, usable, ys, need_resids=False)
            if pack["r2"] > best_dense_r2 + 0.05:
                rank = (round(pack["r2"], 6), len(usable), -pack["mse"], len(pf_ks))
                if best_sparse is None or rank > best_sparse[0]:
                    best_sparse = (rank, pf_ks, usable, ys, pack)
        if best_sparse is not None:
            winner = best_sparse

        _, win_ks, win_usable, win_ys, win_pack = winner
        orig_win_ks = win_ks
        win_ks, win_pack = self._prune_dense_features(win_ks, win_usable, win_ys, win_pack)
        if not win_pack["std_resids"]:
            win_pack = self._populate_resids(win_pack, win_ks, win_usable, win_ys)
        win_ks, win_pack, pr2, da = self._maybe_upgrade_basis_and_ctx(
            win_ks, win_usable, win_ys, win_pack, full_keys=orig_win_ks
        )
        return self._apply_fitted_subset(win_ks, win_usable, win_pack, pr2, da)

    def _prefilter_highdim(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
    ) -> tuple[str, ...]:
        """Pre-screen high-dimensional feature sets by winsorized robust correlation before Ridge."""
        k_cap = self.highdim_prefilter_k
        if not self.prune_noisy_features or k_cap <= 0 or len(keys) <= k_cap or len(usable) < 12:
            return keys
        n = len(usable)
        ym, ysc = _robust_scale(ys)
        y_w = [max(-3.0, min(3.0, (y - ym) / max(ysc, 1e-6))) for y in ys]
        ym_w = sum(y_w) / n
        yv_w = sum((v - ym_w) ** 2 for v in y_w)
        if yv_w <= 1e-12:
            return keys[:k_cap]
        scored: list[tuple[float, str]] = []
        for k in keys:
            col = [float(r.features[k]) for r in usable]
            cm, csc = _robust_scale(col)
            if csc <= 1e-9:
                scored.append((0.0, k))
                continue
            cw = [max(-3.0, min(3.0, (v - cm) / csc)) for v in col]
            cmw = sum(cw) / n
            cvw = sum((v - cmw) ** 2 for v in cw)
            if cvw <= 1e-12:
                scored.append((0.0, k))
            else:
                corr = abs(sum((a - cmw) * (b - ym_w) for a, b in zip(cw, y_w)) / math.sqrt(cvw * yv_w))
                scored.append((corr, k))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return tuple(sorted(k for _, k in scored[:k_cap]))

    def _prune_dense_features(
        self,
        keys: tuple[str, ...],
        usable: Sequence[EvaluationRecord],
        ys: Sequence[float],
        pack: dict[str, Any],
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        """Greedily drop noisy superseded probes (testing weakest-|beta| candidates in O(p))."""
        if not self.prune_noisy_features or len(keys) < 2 or len(usable) < 8:
            return keys, pack
        cur_ks = keys
        cur_pack = pack
        dropped = False
        while len(cur_ks) > 1:
            cur_mse, cur_r2 = cur_pack["mse"], cur_pack["r2"]
            if (
                self.prune_max_checks > 0
                and len(cur_ks) > self.prune_max_checks
                and len(cur_pack["beta"]) >= 1 + len(cur_ks)
            ):
                betas = cur_pack["beta"][1 : 1 + len(cur_ks)]
                cand_indices = sorted(range(len(cur_ks)), key=lambda idx: abs(betas[idx]))[
                    : self.prune_max_checks
                ]
            else:
                cand_indices = list(range(len(cur_ks)))
            best_drop: tuple[float, float, tuple[str, ...], dict[str, Any]] | None = None
            for i in cand_indices:
                sub_ks = cur_ks[:i] + cur_ks[i + 1 :]
                sub_pack = self._fit_subset(sub_ks, usable, ys, need_resids=False)
                if sub_pack["mse"] < cur_mse * 0.99 or sub_pack["r2"] > cur_r2 + 0.01:
                    cand = (sub_pack["mse"], -sub_pack["r2"], sub_ks, sub_pack)
                    if best_drop is None or cand < best_drop:
                        best_drop = cand
            if best_drop is None:
                break
            cur_ks = best_drop[2]
            cur_pack = best_drop[3]
            dropped = True
        if dropped and not cur_pack["std_resids"]:
            cur_pack = self._populate_resids(cur_pack, cur_ks, usable, ys)
        return cur_ks, cur_pack

    def max_abs_z(self, features: dict[str, float]) -> float:
        """Maximum standardized deviation |z| across active linear features (dimensionless OOD metric)."""
        if not self.feature_keys:
            return 0.0
        mz = 0.0
        for k, mu, sd in zip(self.feature_keys, self.means, self.stds):
            if k in features and math.isfinite(features[k]) and sd > 1e-9:
                mz = max(mz, abs(float(features[k]) - mu) / sd)
        return mz

    def predict(
        self,
        features: dict[str, float],
        *,
        alpha: float = 0.05,
        hard_bounds: tuple[float, float] | None = None,
        context: str | None = None,
        probe_scalars: dict[str, float] | None = None,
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

        row = self._encode_row(features, context=context, apply_soft_z=True)
        raw_row = (
            self._encode_row(features, context=context, apply_soft_z=False)
            if (self.robust_huber and self.soft_z_cap > 0.0)
            else row
        )
        pred_core = sum(b * x for b, x in zip(self.beta, row))
        lev_quad = max(0.0, forward_solve_norm_sq(self.L_chol, raw_row))
        scale = (math.sqrt(1.0 + lev_quad) if self.use_leverage_scaling else 1.0) * self._hetero_mult(
            pred_core
        )

        wt_ov = 1.0 if self.drift_active else None
        q_hi = weighted_conformal_quantile(
            self.loo_residuals_std,
            self.sample_weights,
            1.0 - alpha,
            strict_finite_sample=self.strict_finite_sample,
            w_test=wt_ov,
        )
        q_lo = weighted_conformal_quantile(
            self.loo_residuals_std,
            self.sample_weights,
            alpha,
            strict_finite_sample=self.strict_finite_sample,
            w_test=wt_ov,
        )

        ucb_core = pred_core + q_hi * scale if math.isfinite(q_hi) else float("inf")
        lcb_core = pred_core + q_lo * scale if math.isfinite(q_lo) else float("-inf")

        if self.use_remainder and probe_scalars is not None:
            y_obs = self._compute_y_obs(probe_scalars)
            if y_obs is not None:
                if self.score_bounds is not None:
                    b_lo, b_hi = self.score_bounds
                    pred_core = min(b_hi, max(b_lo, pred_core))
                    lcb_core = max(b_lo, lcb_core)
                    ucb_core = min(b_hi, ucb_core)
                pred = y_obs + self.w_rem_frac * pred_core
                lcb = y_obs + self.w_rem_frac * lcb_core
                ucb = y_obs + self.w_rem_frac * ucb_core
                if hard_bounds is not None:
                    pred = min(hard_bounds[1], max(hard_bounds[0], pred))
                    lcb = max(hard_bounds[0], lcb)
                    ucb = min(hard_bounds[1], ucb)
                return PredictionInterval(
                    predicted=pred,
                    lcb=lcb,
                    ucb=ucb,
                    leverage=lev_quad,
                    n_samples=self.n_samples,
                    loo_r2=self.total_effective_r2,
                    feature_keys=self.feature_keys,
                )

        pred, lcb, ucb = pred_core, lcb_core, ucb_core
        bounds = hard_bounds or self.score_bounds
        if bounds is not None:
            b_lo, b_hi = bounds
            pred = min(b_hi, max(b_lo, pred))
            lcb = max(b_lo, lcb)
            ucb = min(b_hi, ucb)

        # Report partial probe R^2 when context intercepts are active so dead probes cannot borrow context R^2
        reported_r2 = self.probe_partial_r2 if self.ctx_levels else self.loo_r2
        return PredictionInterval(
            predicted=pred,
            lcb=lcb,
            ucb=ucb,
            leverage=lev_quad,
            n_samples=self.n_samples,
            loo_r2=reported_r2,
            feature_keys=self.feature_keys,
        )

    def predict_dud_probability(
        self,
        features: dict[str, float],
        tau: float,
        *,
        context: str | None = None,
        probe_scalars: dict[str, float] | None = None,
    ) -> float | None:
        """Continuous empirical conformal probability ``P(Y < tau | S, x)`` from LOO residuals."""
        if self.n_samples < 6 or not self.beta or not self.loo_residuals_std:
            return None
        row = self._encode_row(features, context=context, apply_soft_z=True)
        raw_row = (
            self._encode_row(features, context=context, apply_soft_z=False)
            if (self.robust_huber and self.soft_z_cap > 0.0)
            else row
        )
        pred_core = sum(b * x for b, x in zip(self.beta, row))
        lev_quad = max(0.0, forward_solve_norm_sq(self.L_chol, raw_row))
        scale = (math.sqrt(1.0 + lev_quad) if self.use_leverage_scaling else 1.0) * self._hetero_mult(
            pred_core
        )
        if self.use_remainder and probe_scalars is not None:
            y_obs = self._compute_y_obs(probe_scalars)
            if y_obs is None:
                return None
            tau_core = (tau - y_obs) / self.w_rem_frac
        else:
            tau_core = tau
        below = sum(1 for r in self.loo_residuals_std if pred_core + scale * r < tau_core)
        return (below + 0.5) / (self.n_samples + 1.0)

    def predict_expected_improvement(
        self,
        features: dict[str, float],
        tau: float,
        *,
        context: str | None = None,
        probe_scalars: dict[str, float] | None = None,
    ) -> float | None:
        """Distribution-free conformal Expected Improvement ``E[max(0, Y - tau) | S, x]``.

        Uses the exact weighted Studentized LOO residual distribution (with leverage scaling,
        bounded heteroscedasticity, and exact additive-shard remainder accounting) without
        assuming Gaussian residuals.
        """
        if self.n_samples < 6 or not self.beta or not self.loo_residuals_std:
            return None
        row = self._encode_row(features, context=context, apply_soft_z=True)
        raw_row = (
            self._encode_row(features, context=context, apply_soft_z=False)
            if (self.robust_huber and self.soft_z_cap > 0.0)
            else row
        )
        pred_core = sum(b * x for b, x in zip(self.beta, row))
        lev_quad = max(0.0, forward_solve_norm_sq(self.L_chol, raw_row))
        scale = (math.sqrt(1.0 + lev_quad) if self.use_leverage_scaling else 1.0) * self._hetero_mult(
            pred_core
        )
        y_obs = (
            self._compute_y_obs(probe_scalars) if (self.use_remainder and probe_scalars is not None) else None
        )
        if self.use_remainder and y_obs is None:
            return None
        b_lo, b_hi = self.score_bounds if self.score_bounds is not None else (-float("inf"), float("inf"))
        w_sum = 0.0
        ei_sum = 0.0
        for r, w in zip(self.loo_residuals_std, self.sample_weights):
            ww = max(1e-9, float(w))
            y_core = min(b_hi, max(b_lo, pred_core + scale * r))
            y_hat = (
                (y_obs + self.w_rem_frac * y_core) if (self.use_remainder and y_obs is not None) else y_core
            )
            if self.score_bounds is not None:
                y_hat = min(b_hi, max(b_lo, y_hat))
            ei_sum += ww * max(0.0, y_hat - tau)
            w_sum += ww
        return ei_sum / max(w_sum, 1e-12)

    def loo_ucb_for_records(self, alpha: float = 0.05) -> dict[str, float]:
        """Analytical LOO upper bounds per archive record (avoids in-sample optimism in VOI estimation)."""
        if self.n_samples < 5 or not self.usable_records:
            return {}
        q_hi = self.upper_quantile(alpha)
        if not math.isfinite(q_hi):
            return {r.candidate_id: float("inf") for r in self.usable_records}
        out: dict[str, float] = {}
        for r, lp, sc in zip(self.usable_records, self.loo_preds, self.loo_scales):
            ucb_core = lp + q_hi * sc * self._hetero_mult(lp)
            if self.use_remainder:
                y_obs = self._compute_y_obs(r.probe_scalars)
                if y_obs is not None:
                    if self.score_bounds is not None:
                        ucb_core = min(self.score_bounds[1], ucb_core)
                    ucb = y_obs + self.w_rem_frac * ucb_core
                else:
                    ucb = ucb_core
            else:
                ucb = ucb_core
                if self.score_bounds is not None:
                    ucb = min(self.score_bounds[1], ucb)
            out[r.candidate_id] = ucb
        return out

    def predict_loo_record(self, idx: int, alpha: float = 0.05) -> tuple[float, float, float]:
        """Fast leave-one-out (q_lo, q_hi, loo_r2) for archive record idx."""
        if self.n_samples <= 2:
            return self.y_mean, float("-inf"), float("inf")
        r_excl = self.loo_residuals_std[:idx] + self.loo_residuals_std[idx + 1 :]
        w_excl = self.sample_weights[:idx] + self.sample_weights[idx + 1 :]
        wt_ov = 1.0 if self.drift_active else None
        q_hi = weighted_conformal_quantile(
            r_excl,
            w_excl,
            1.0 - alpha,
            strict_finite_sample=self.strict_finite_sample,
            w_test=wt_ov,
        )
        q_lo = weighted_conformal_quantile(
            r_excl,
            w_excl,
            alpha,
            strict_finite_sample=self.strict_finite_sample,
            w_test=wt_ov,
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
            w_test=1.0 if self.drift_active else None,
        )

    def in_small_sample_fallback(self, alpha: float = 0.05) -> bool:
        """Return True when calibration mass is below ``1/alpha - 1`` and hits the small-sample fallback."""
        if self.n_samples == 0 or not self.sample_weights:
            return True
        ws = [max(1e-9, float(w)) for w in self.sample_weights]
        total_w = sum(ws)
        test_w = 1.0 if self.drift_active else (total_w / len(ws))
        return (1.0 - alpha) * (total_w + test_w) > total_w * (1.0 + 1e-12)

    def typical_upper_margin(self, alpha: float = 0.05) -> float:
        """Expected archive-mean conformal upper margin ``q_{1-alpha} * sqrt(1 + d/n)``."""
        q_hi = self.upper_quantile(alpha)
        if not math.isfinite(q_hi):
            return float("inf")
        scale = math.sqrt(1.0 + len(self.beta) / max(1, self.n_samples)) if self.use_leverage_scaling else 1.0
        return q_hi * scale * (self.w_rem_frac if self.use_remainder else 1.0)

    def feature_contributions(self, features: dict[str, float]) -> dict[str, float]:
        """Return signed contribution of each standardized linear feature to (pred - intercept)."""
        if not self.beta or not self.feature_keys:
            return {}
        row = self._encode_row(features)
        out: dict[str, float] = {}
        for k, b, z in zip(
            self.feature_keys, self.beta[1 : 1 + len(self.feature_keys)], row[1 : 1 + len(self.feature_keys)]
        ):
            out[k] = round(b * z, 4)
        return out
