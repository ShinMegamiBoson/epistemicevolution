"""Mathematical verification tests for linalg and Studentized LOO ConformalSurrogate."""

from __future__ import annotations

import math
import random

from speceval.conformal import ConformalSurrogate
from speceval.linalg import (
    cholesky_decompose,
    cholesky_inverse,
    cholesky_solve,
    quad_form,
    weighted_conformal_quantile,
)
from speceval.types import EvaluationRecord


def test_analytical_loo_matches_bruteforce_ridge() -> None:
    """Analytical Sherman-Morrison LOO residual must match brute-force refitting to < 1e-8."""
    rng = random.Random(42)
    n = 28
    records: list[EvaluationRecord] = []
    for i in range(n):
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.5)
        y = 2.0 + 3.0 * x1 - 1.5 * x2 + rng.gauss(0.0, 0.4)
        records.append(
            EvaluationRecord(
                candidate_id=f"c{i}",
                context=None,
                features={"x1": x1, "x2": x2},
                probe_scalars={"x1": x1, "x2": x2},
                probe_costs={},
                target_score=y,
            )
        )

    lam = 1.5
    surr = ConformalSurrogate(["x1", "x2"], ridge_grid=(lam,), use_leverage_scaling=False, robust_huber=False).fit(records)
    assert surr.n_samples == n
    assert surr.loo_r2 > 0.90

    # Brute-force LOO refit with identical global standardization
    X = [surr._encode_row(r.features) for r in records]
    ys = [float(r.target_score) for r in records]  # type: ignore[arg-type]
    d = len(X[0])

    for leave_out in range(n):
        XtX = [[0.0] * d for _ in range(d)]
        Xty = [0.0] * d
        for i in range(n):
            if i == leave_out:
                continue
            row = X[i]
            for a in range(d):
                Xty[a] += row[a] * ys[i]
                for b in range(d):
                    XtX[a][b] += row[a] * row[b]
        XtX[0][0] += 1e-8
        for a in range(1, d):
            XtX[a][a] += lam
        L = cholesky_decompose(XtX)
        beta_loo = cholesky_solve(L, Xty)
        pred_loo = sum(b * x for b, x in zip(beta_loo, X[leave_out]))
        bf_resid = ys[leave_out] - pred_loo
        assert abs(bf_resid - surr.loo_residuals_std[leave_out]) < 1e-7


def test_finite_sample_conformal_coverage_monte_carlo() -> None:
    """Empirical upper-bound coverage P(Y <= UCB) must hold at >= 1 - alpha across trials."""
    rng = random.Random(123)
    alpha = 0.10
    covered = 0
    n_trials = 250

    for t in range(n_trials):
        recs: list[EvaluationRecord] = []
        for i in range(35):
            x = rng.gauss(0.0, 1.0)
            y = 50.0 + 8.0 * x + rng.gauss(0.0, 4.0)
            recs.append(
                EvaluationRecord(
                    candidate_id=f"t{t}_c{i}",
                    context=None,
                    features={"x": x},
                    probe_scalars={"x": x},
                    probe_costs={},
                    target_score=y,
                )
            )
        surr = ConformalSurrogate(["x"], use_leverage_scaling=True, strict_finite_sample=True).fit(recs)
        x_new = rng.gauss(0.0, 1.0)
        y_new = 50.0 + 8.0 * x_new + rng.gauss(0.0, 4.0)
        iv = surr.predict({"x": x_new}, alpha=alpha)
        if y_new <= iv.ucb:
            covered += 1

    emp_cov = covered / n_trials
    # Target is >= 0.90; allow small Monte Carlo tolerance (3*SE for n=250 is ~0.05)
    assert emp_cov >= 0.87, f"Expected empirical coverage >= 0.87 for alpha=0.10, got {emp_cov:.3f}"


def test_leverage_scaling_widens_ood_intervals() -> None:
    """Out-of-distribution inputs far from archive must receive strictly wider conformal intervals."""
    rng = random.Random(7)
    recs = []
    for i in range(40):
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        y = 10.0 + 2.0 * x1 - 3.0 * x2 + rng.gauss(0.0, 1.0)
        recs.append(
            EvaluationRecord(
                candidate_id=f"c{i}",
                context=None,
                features={"x1": x1, "x2": x2},
                probe_scalars={"x1": x1, "x2": x2},
                probe_costs={},
                target_score=y,
            )
        )
    surr = ConformalSurrogate(["x1", "x2"], use_leverage_scaling=True).fit(recs)
    iv_id = surr.predict({"x1": 0.1, "x2": -0.1}, alpha=0.05)
    iv_ood = surr.predict({"x1": 8.0, "x2": -8.0}, alpha=0.05)

    width_id = iv_id.ucb - iv_id.predicted
    width_ood = iv_ood.ucb - iv_ood.predicted
    assert iv_ood.leverage > iv_id.leverage * 10.0
    # For n=40, x=[8,-8], leverage ~= (64+64)/40 = 3.2 -> sqrt(1+3.2) ~= 2.05x wider
    assert width_ood > width_id * 1.9


def test_weighted_conformal_quantile_respects_weights() -> None:
    vals = [1.0, 2.0, 3.0, 10.0]
    q_unweighted = weighted_conformal_quantile(vals, [1.0, 1.0, 1.0, 1.0], 0.70)
    q_heavy_tail = weighted_conformal_quantile(vals, [1.0, 1.0, 1.0, 10.0], 0.70)
    assert q_heavy_tail >= q_unweighted
    assert q_heavy_tail == 10.0


def test_cholesky_inverse_identity() -> None:
    A = [[4.0, 1.2, -0.5], [1.2, 3.0, 0.4], [-0.5, 0.4, 2.5]]
    L = cholesky_decompose(A)
    inv = cholesky_inverse(L)
    for i in range(3):
        for j in range(3):
            dot = sum(A[i][k] * inv[k][j] for k in range(3))
            expected = 1.0 if i == j else 0.0
            assert abs(dot - expected) < 1e-9
    assert math.isfinite(quad_form([1.0, -2.0, 0.5], inv))


def test_huber_resists_catastrophic_collapse_outlier() -> None:
    """One extreme collapsed run (y=1.5%) must not poison the linear slope on healthy candidates."""
    rng = random.Random(314)
    recs: list[EvaluationRecord] = []
    for i in range(25):
        x = rng.uniform(0.0035, 0.0050)
        y = 48.0 + rng.gauss(0.0, 3.0)
        recs.append(EvaluationRecord(f"c{i}", None, {"kl": x}, {"kl": x}, {}, y))
    # Inject one catastrophic collapse outlier near x=0.0056
    recs.append(EvaluationRecord("collapse", None, {"kl": 0.0056}, {"kl": 0.0056}, {}, 1.5))

    surr_ols = ConformalSurrogate(["kl"], robust_huber=False).fit(recs)
    surr_hub = ConformalSurrogate(["kl"], robust_huber=True).fit(recs)

    # At x=0.0049 (healthy high-scoring candidate), Huber prediction stays close to ~48, not dragged down by outlier
    iv_ols = surr_ols.predict({"kl": 0.0049}, alpha=0.05)
    iv_hub = surr_hub.predict({"kl": 0.0049}, alpha=0.05)
    assert iv_hub.predicted > iv_ols.predicted + 2.0
    assert abs(iv_hub.predicted - 48.0) < 4.0


def test_sparse_and_unbackfilled_keys_do_not_blind_surrogate() -> None:
    """Zero-coverage, mid-calibration, noisy sparse, or disjoint keys must not collapse n_samples to 0."""
    rng = random.Random(2026)

    # 1. Well-covered strong feature + zero-coverage dynamic probe subkeys (topline_80k regression)
    recs: list[EvaluationRecord] = []
    for i in range(16):
        x = rng.uniform(0.0, 10.0)
        y = 30.0 + 6.0 * x + rng.gauss(0.0, 1.5)
        recs.append(EvaluationRecord(f"c{i}", None, {"x": x}, {"x": x}, {}, y))

    s_zero = ConformalSurrogate(["x", "dyn.a", "dyn.b"], score_bounds=(0.0, 100.0)).fit(recs)
    assert s_zero.n_samples == 16
    assert s_zero.feature_keys == ("x",)
    assert s_zero.loo_r2 > 0.90
    iv = s_zero.predict({"x": 2.0, "dyn.a": 0.5, "dyn.b": -1.0}, alpha=0.10)
    assert abs(iv.predicted - 42.0) < 3.0
    assert iv.ucb < 55.0

    # Single unseen probe still honestly reports n_samples == 0 (needed by probe_leaderboard)
    s_unseen = ConformalSurrogate(["dyn.a", "dyn.b"]).fit(recs)
    assert s_unseen.n_samples == 0
    assert s_unseen.loo_r2 == 0.0

    # 2. Mid-calibration dynamic probe (only 3 labeled rows) must not collapse calibration to n=3
    for i in range(3):
        recs[i].features["dyn.a"] = rng.uniform(0.0, 1.0)
        recs[i].features["dyn.b"] = rng.uniform(0.0, 1.0)
    s_cal = ConformalSurrogate(["x", "dyn.a", "dyn.b"]).fit(recs)
    assert s_cal.n_samples == 16
    assert s_cal.feature_keys == ("x",)

    # 3. Noisy unbackfilled probe with 8/20 coverage must not beat strong dense feature (20/20)
    recs2: list[EvaluationRecord] = []
    for i in range(20):
        x = rng.uniform(0.0, 10.0)
        y = 20.0 + 7.0 * x + rng.gauss(0.0, 1.5)
        feats = {"x": x}
        if i >= 12:
            feats["dyn_noise"] = rng.uniform(-5.0, 5.0)
        recs2.append(EvaluationRecord(f"n{i}", None, feats, {"x": x}, {}, y))
    s_noisy = ConformalSurrogate(["x", "dyn_noise"]).fit(recs2)
    assert s_noisy.n_samples == 20
    assert s_noisy.feature_keys == ("x",)

    # 4. Sharp unbackfilled probe with 9/20 coverage beats noisy dense proxy by > 0.05 LOO R^2
    recs3: list[EvaluationRecord] = []
    for i in range(20):
        latent = rng.uniform(0.0, 10.0)
        y = 20.0 + 7.0 * latent + rng.gauss(0.0, 1.0)
        feats = {"weak": rng.uniform(0.0, 10.0)}
        if i >= 11:
            feats["sharp"] = latent
        recs3.append(EvaluationRecord(f"s{i}", None, feats, dict(feats), {}, y))
    s_sharp = ConformalSurrogate(["weak", "sharp"]).fit(recs3)
    assert s_sharp.n_samples == 9
    assert "sharp" in s_sharp.feature_keys
    assert s_sharp.loo_r2 > 0.90

    # 5. Completely disjoint probes across two halves of the archive pick the informative one
    recs4: list[EvaluationRecord] = []
    for i in range(24):
        latent = rng.uniform(0.0, 10.0)
        y = 20.0 + 7.0 * latent + rng.gauss(0.0, 1.0)
        if i < 12:
            feats = {"p_noise.a": rng.uniform(0.0, 1.0), "p_noise.b": rng.uniform(0.0, 1.0)}
        else:
            feats = {"p_sharp": latent}
        recs4.append(EvaluationRecord(f"d{i}", None, feats, {}, {}, y))
    s_disjoint = ConformalSurrogate(["p_noise.a", "p_noise.b", "p_sharp"]).fit(recs4)
    assert s_disjoint.n_samples == 12
    assert s_disjoint.feature_keys == ("p_sharp",)
    assert s_disjoint.loo_r2 > 0.90
