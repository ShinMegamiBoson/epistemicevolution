"""Pure-Python numerical linear algebra and weighted conformal quantiles (zero dependencies)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def cholesky_decompose(mat: list[list[float]]) -> list[list[float]]:
    """Compute lower-triangular Cholesky factor L such that mat = L @ L.T."""
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                diag = mat[i][i] - s
                diag = max(1e-12, diag)
                L[i][j] = math.sqrt(diag)
            else:
                L[i][j] = (mat[i][j] - s) / L[j][j]
    return L


def cholesky_solve(L: list[list[float]], b: Sequence[float]) -> list[float]:
    """Solve (L @ L.T) x = b via forward/backward substitution."""
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = b[i] - sum(L[i][k] * y[k] for k in range(i))
        y[i] = s / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))
        x[i] = s / L[i][i]
    return x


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
) -> float:
    """Compute finite-sample (weighted) conformal quantile (Tibshirani et al. 2019).

    For unweighted residuals ``r_1..r_n`` and target level ``q = 1 - alpha``, places an
    extra test-point mass ``w_{n+1} = mean(weights)`` at ``+inf`` so the quantile satisfies
    exact finite-sample coverage ``>= q``. When ``strict_finite_sample=False`` and the
    finite-sample rank exceeds the total calibration mass (small ``n < 1/alpha - 1``),
    returns the empirical maximum with a conservative finite-sample margin instead of ``+inf``.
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
    mean_w = total_w / n

    if q >= 0.5:
        # Upper quantile: place test-point weight at +inf
        target_mass = q * (total_w + mean_w)
        if target_mass > total_w * (1.0 + 1e-12):
            if strict_finite_sample:
                return float("inf")
            # Conservative small-sample fallback: max + spread / sqrt(n)
            v_max = pairs[-1][0]
            v_med = pairs[n // 2][0]
            spread = max(0.0, v_max - v_med)
            return v_max + spread / math.sqrt(max(1.0, float(n)))
        cum = 0.0
        for val, w in pairs:
            cum += w
            if cum >= target_mass - 1e-12:
                return val
        return pairs[-1][0]
    else:
        # Lower quantile: place test-point weight at -inf
        alpha = q
        target_mass = alpha * (total_w + mean_w)
        if target_mass <= mean_w:
            if strict_finite_sample:
                return float("-inf")
            v_min = pairs[0][0]
            v_med = pairs[n // 2][0]
            spread = max(0.0, v_med - v_min)
            return v_min - spread / math.sqrt(max(1.0, float(n)))
        cum = mean_w
        for val, w in pairs:
            cum += w
            if cum >= target_mass - 1e-12:
                return val
        return pairs[0][0]
