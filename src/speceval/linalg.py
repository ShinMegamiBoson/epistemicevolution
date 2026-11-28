"""Pure-Python numerical linear algebra and weighted conformal quantiles (zero dependencies)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def cholesky_decompose(mat: list[list[float]]) -> list[list[float]]:
    """Compute lower-triangular Cholesky factor L such that mat = L @ L.T."""
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = mat[i]
        L_i = L[i]
        for j in range(i + 1):
            L_j = L[j]
            s = 0.0
            for k in range(j):
                s += L_i[k] * L_j[k]
            if i == j:
                diag = row_i[i] - s
                diag = max(1e-12, diag)
                L_i[j] = math.sqrt(diag)
            else:
                L_i[j] = (row_i[j] - s) / L_j[j]
    return L


def cholesky_solve(L: list[list[float]], b: Sequence[float]) -> list[float]:
    """Solve (L @ L.T) x = b via forward/backward substitution."""
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        L_i = L[i]
        s = b[i]
        for k in range(i):
            s -= L_i[k] * y[k]
        y[i] = s / L_i[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def forward_solve_norm_sq(L: list[list[float]], v: Sequence[float]) -> float:
    """Compute ``v^T (L @ L.T)^{-1} v = ||L^{-1} v||_2^2`` in ``O(d^2 / 2)`` without matrix inversion."""
    n = len(L)
    y = [0.0] * n
    total = 0.0
    for i in range(n):
        L_i = L[i]
        s = v[i]
        for k in range(i):
            s -= L_i[k] * y[k]
        yi = s / L_i[i]
        y[i] = yi
        total += yi * yi
    return total


def cholesky_inverse(L: list[list[float]]) -> list[list[float]]:
    """Compute (L @ L.T)^{-1} cleanly by solving against identity columns."""
    n = len(L)
    inv = [[0.0] * n for _ in range(n)]
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        col = cholesky_solve(L, e)
        for i in range(n):
            inv[i][j] = col[i]
    return inv


def quad_form(v: Sequence[float], mat: list[list[float]]) -> float:
    """Compute v^T mat v."""
    total = 0.0
    n = len(v)
    for i in range(n):
        vi = v[i]
        row = mat[i]
        s = 0.0
        for j in range(n):
            s += row[j] * v[j]
        total += vi * s
    return total


def weighted_conformal_quantile(
    values: Sequence[float],
    weights: Sequence[float] | None,
    q: float,
    *,
    strict_finite_sample: bool = False,
    w_test: float | None = None,
) -> float:
    """Compute finite-sample (weighted) conformal quantile (Tibshirani et al. 2019; Barber et al. 2023).

    For unweighted residuals ``r_1..r_n`` and target level ``q = 1 - alpha``, places an
    extra test-point mass ``w_{n+1} = mean(weights)`` (or explicit ``w_test``, e.g. ``1.0``
    for non-exchangeable NexCP recency weights) at ``+inf`` so the quantile satisfies exact
    finite-sample coverage ``>= q``. When ``strict_finite_sample=False`` and the finite-sample
    rank exceeds the total calibration mass (small ``n < 1/alpha - 1``), returns the empirical
    maximum plus a smooth excess-mass finite-sample tail margin that vanishes continuously at
    the conformal boundary.
    """
    n = len(values)
    if n == 0:
        return float("inf") if q >= 0.5 else float("-inf")
    if weights is None:
        ws = [1.0] * n
    else:
        ws = [max(1e-9, float(w)) for w in weights]

    pairs = sorted(zip(values, ws), key=lambda p: p[0])
    total_w = sum(ws)
    test_w = (total_w / n) if w_test is None else max(1e-9, float(w_test))
    n_eff = max(1.0, min(float(n), total_w / max(test_w, 1e-9)))

    if q >= 0.5:
        # Upper quantile: place test-point weight at +inf
        target_mass = q * (total_w + test_w)
        if target_mass > total_w * (1.0 + 1e-12):
            if strict_finite_sample:
                return float("inf")
            v_max = pairs[-1][0]
            v_med = pairs[n // 2][0]
            spread = max(0.0, v_max - v_med)
            excess = min(1.0, max(0.0, (target_mass - total_w) / max(test_w, 1e-9)))
            factor = excess * (0.65 + 0.85 / math.sqrt(n_eff))
            return v_max + factor * spread
        cum = 0.0
        for val, w in pairs:
            cum += w
            if cum >= target_mass - 1e-12:
                return val
        return pairs[-1][0]
    else:
        # Lower quantile: place test-point weight at -inf
        alpha = q
        target_mass = alpha * (total_w + test_w)
        if target_mass <= test_w:
            if strict_finite_sample:
                return float("-inf")
            v_min = pairs[0][0]
            v_med = pairs[n // 2][0]
            spread = max(0.0, v_med - v_min)
            excess = min(1.0, max(0.0, (test_w - target_mass) / max(test_w, 1e-9)))
            factor = excess * (0.65 + 0.85 / math.sqrt(n_eff))
            return v_min - factor * spread
        cum = test_w
        for val, w in pairs:
            cum += w
            if cum >= target_mass - 1e-12:
                return val
        return pairs[0][0]
