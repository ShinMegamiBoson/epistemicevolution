"""Mathematical verification tests for linalg and Studentized LOO ConformalSurrogate."""

from __future__ import annotations

import math
import random

from speceval.conformal import ConformalSurrogate
from speceval.linalg import (
    cholesky_decompose,
    cholesky_inverse,
    cholesky_solve,
    forward_solve_norm_sq,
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
    surr = ConformalSurrogate(
        ["x1", "x2"], ridge_grid=(lam,), use_leverage_scaling=False, robust_huber=False
    ).fit(records)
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

    # 1. Well-covered strong feature + zero-coverage dynamic probe subkeys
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


def test_mallows_x_outlier_resists_leverage_collapse() -> None:
    """A single extreme X-space outlier must not flatten slope or collapse LOO R^2 under robust_huber=True."""
    rng = random.Random(101)
    recs: list[EvaluationRecord] = []
    for i in range(18):
        x = rng.uniform(-1.0, 3.0)
        y = 3.5 + 0.8 * x + rng.gauss(0.0, 0.25)
        recs.append(EvaluationRecord(f"h{i}", "hybrid", {"early": x}, {"early": x}, {}, y))
    # Inject a 10-MAD X-space leverage outlier with mild y
    recs.append(EvaluationRecord("x_monster", "hybrid", {"early": -30.0}, {"early": -30.0}, {}, 1.0))

    s_rob = ConformalSurrogate(["early"], robust_huber=True).fit(recs)
    s_raw = ConformalSurrogate(["early"], robust_huber=False).fit(recs)
    assert s_rob.loo_r2 > 0.70, f"Expected Mallows robust LOO R^2 > 0.70, got {s_rob.loo_r2}"
    assert s_rob.loo_r2 > s_raw.loo_r2 + 0.25
    # Verify healthy-cloud prediction accuracy under Mallows weights
    iv_rob = s_rob.predict({"early": 2.5}, alpha=0.10)
    iv_raw = s_raw.predict({"early": 2.5}, alpha=0.10)
    assert abs(iv_rob.predicted - (3.5 + 0.8 * 2.5)) < 0.35
    assert abs(iv_rob.predicted - (3.5 + 0.8 * 2.5)) < abs(iv_raw.predicted - (3.5 + 0.8 * 2.5))


def test_noisy_feature_pruning_drops_superseded_probe_and_keeps_complementary() -> None:
    """Dense superseded noise probes are pruned by LOO MSE, while complementary probes are retained."""
    rng = random.Random(202)
    # 1. Pure-noise early_probe + strong mid_probe (100% dense coverage on both)
    recs: list[EvaluationRecord] = []
    for i in range(22):
        mid = rng.uniform(-2.0, 4.0)
        early_noise = rng.uniform(-10.0, 10.0)
        y = 4.0 + 1.2 * mid + rng.gauss(0.0, 0.25)
        feats = {"early": early_noise, "mid": mid}
        recs.append(EvaluationRecord(f"c{i}", None, feats, dict(feats), {}, y))

    s_pruned = ConformalSurrogate(["early", "mid"], prune_noisy_features=True).fit(recs)
    s_unpruned = ConformalSurrogate(["early", "mid"], prune_noisy_features=False).fit(recs)
    assert s_pruned.feature_keys == ("mid",)
    assert s_unpruned.feature_keys == ("early", "mid")
    assert s_pruned.loo_r2 >= s_unpruned.loo_r2
    iv_p = s_pruned.predict({"early": -9.0, "mid": 1.0}, alpha=0.10)
    iv_u = s_unpruned.predict({"early": -9.0, "mid": 1.0}, alpha=0.10)
    assert (iv_p.ucb - iv_p.lcb) < (iv_u.ucb - iv_u.lcb)

    # 2. Two genuinely complementary features must both be kept
    recs_comp: list[EvaluationRecord] = []
    for i in range(24):
        a = rng.uniform(-2.0, 2.0)
        b = rng.uniform(-2.0, 2.0)
        y = 5.0 + 2.0 * a + 2.0 * b + rng.gauss(0.0, 0.2)
        recs_comp.append(EvaluationRecord(f"k{i}", None, {"a": a, "b": b}, {"a": a, "b": b}, {}, y))
    s_comp = ConformalSurrogate(["a", "b"], prune_noisy_features=True).fit(recs_comp)
    assert s_comp.feature_keys == ("a", "b")
    assert s_comp.loo_r2 > 0.95


def test_huber_loo_r2_is_zero_for_constant_and_noise_probes_under_outliers() -> None:
    """Downweighted y-outliers (crash sentinels or skewed seed tails) must not inflate LOO R^2
    on constant or zero-signal probes."""
    rng = random.Random(20261127)

    # 1. Single catastrophic y-outlier (-362.37) alongside 31 healthy points in [54, 62]
    recs_crash: list[EvaluationRecord] = []
    for i in range(31):
        y = 58.0 + rng.gauss(0.0, 2.0)
        recs_crash.append(
            EvaluationRecord(
                f"pg_{i:02d}",
                None,
                {"contract": 1.0, "noise": rng.gauss(0.0, 1.0), "signal": y + rng.gauss(0.0, 0.8)},
                {"contract": 1.0, "noise": 0.0, "signal": y},
                {},
                y,
            )
        )
    recs_crash.append(
        EvaluationRecord(
            "pg_crash",
            None,
            {"contract": 1.0, "noise": 0.2, "signal": 60.0},
            {"contract": 1.0, "noise": 0.2, "signal": 60.0},
            {},
            -362.37,
        )
    )
    assert ConformalSurrogate(["contract"], robust_huber=True).fit(recs_crash).loo_r2 == 0.0
    assert ConformalSurrogate(["noise"], robust_huber=True).fit(recs_crash).loo_r2 < 0.05
    assert ConformalSurrogate(["signal"], robust_huber=True).fit(recs_crash).loo_r2 > 0.70

    # 2. Clean skewed seed tail (4 weak seeds in [22, 43] + 26 strong in [47, 53])
    ys_skew = [22.14, 32.51, 37.0, 43.27] + [47.0 + 6.3 * (i / 25.0) for i in range(26)]
    recs_skew = [
        EvaluationRecord(
            f"s_{i:02d}",
            None,
            {"validate": 1.0, "shard_fast": y + 1.5 + rng.gauss(0.0, 0.4)},
            {"validate": 1.0, "shard_fast": y + 1.5},
            {},
            y,
        )
        for i, y in enumerate(ys_skew)
    ]
    assert ConformalSurrogate(["validate"], robust_huber=True).fit(recs_skew).loo_r2 == 0.0
    assert ConformalSurrogate(["shard_fast"], robust_huber=True).fit(recs_skew).loo_r2 > 0.80

    # 3. Winner-heavy truncated archive (16 winners + 4 genuine linear duds): Schweppe IRLS keeps
    #    regression-inlier duds at full weight so LOO R^2 does not collapse once winners exceed 50%.
    recs_trunc = [
        EvaluationRecord(
            f"w{i}",
            "agg",
            {"kl": -(k := rng.uniform(0.002, 0.008))},
            {"kl": -k},
            {},
            80.0 - 900.0 * k + rng.gauss(0.0, 2.0),
        )
        for i in range(16)
    ] + [
        EvaluationRecord(
            f"d{i}",
            "agg",
            {"kl": -(k := rng.uniform(0.025, 0.080))},
            {"kl": -k},
            {},
            80.0 - 900.0 * k + rng.gauss(0.0, 2.0),
        )
        for i in range(4)
    ]
    assert ConformalSurrogate(["kl"], robust_huber=True).fit(recs_trunc).loo_r2 > 0.90


def test_forward_solve_norm_sq_matches_quad_form_inverse() -> None:
    """Triangular forward-solve norm ||L^{-1} v||^2 must match v^T (L L^T)^{-1} v to < 1e-11."""
    A = [[5.0, 1.3, -0.7, 0.2], [1.3, 4.1, 0.6, -0.4], [-0.7, 0.6, 3.2, 0.5], [0.2, -0.4, 0.5, 2.8]]
    L = cholesky_decompose(A)
    inv = cholesky_inverse(L)
    for v in ([1.0, -2.0, 0.5, 3.0], [0.1, 0.2, -0.3, 0.4], [1.0, 0.0, 0.0, 0.0]):
        assert abs(forward_solve_norm_sq(L, v) - quad_form(v, inv)) < 1e-11


def test_additive_shard_remainder_surrogate_eliminates_observed_shrinkage() -> None:
    """Remainder surrogate predicts unobserved remainder only, keeping observed shard weight exact."""
    rng = random.Random(303)
    recs: list[EvaluationRecord] = []
    for i in range(24):
        s1 = rng.uniform(10.0, 90.0)
        s2 = 50.0 + rng.gauss(0.0, 4.0)  # completely independent remaining half
        y = 0.5 * s1 + 0.5 * s2
        recs.append(EvaluationRecord(f"r{i}", None, {"s1": s1}, {"s1": s1}, {}, y))

    s_rem = ConformalSurrogate(
        ["s1"],
        score_bounds=(0.0, 100.0),
        shard_weights_obs={"s1": 0.5},
        total_shard_weight=1.0,
    ).fit(recs)
    assert s_rem.use_remainder is True
    assert s_rem.total_effective_r2 > 0.85

    iv_lo = s_rem.predict({"s1": 10.0}, alpha=0.05, probe_scalars={"s1": 10.0})
    iv_hi = s_rem.predict({"s1": 90.0}, alpha=0.05, probe_scalars={"s1": 90.0})
    # Exact 0.5 weight on s1: shifting s1 by +80 shifts predicted score by ~+40 with zero Ridge shrinkage
    assert abs((iv_hi.predicted - iv_lo.predicted) - 40.0) < 3.0
    assert iv_lo.ucb < 45.0


def test_monotone_first_nonlinearity_handles_saturating_and_inverted_u_safely() -> None:
    """Monotone saturating curves use signed_log1p (never bending downward in extreme tails),
    while interior-vertex inverted-U curves unlock natural-boundary quadratic basis cleanly."""
    rng = random.Random(404)

    # 1. Heavy-tailed log-normal monotone saturating curve (must NOT suffer negative quadratic cliff!)
    recs_sat: list[EvaluationRecord] = []
    for i in range(40):
        x = math.exp(rng.uniform(-3.5, 2.5))
        y = 20.0 + 70.0 / (1.0 + math.exp(-1.2 * (math.log(x) - 0.5))) + rng.gauss(0.0, 1.5)
        recs_sat.append(EvaluationRecord(f"s{i}", None, {"x": x}, {"x": x}, {}, y))
    surr_sat = ConformalSurrogate(["x"], score_bounds=(0.0, 100.0)).fit(recs_sat)
    assert all(kind != "sq" for _, kind in surr_sat.nl_transforms)
    # Extreme high-x winner must stay high & cover the ceiling (~89), never dragged down by a parabola!
    iv_low = surr_sat.predict({"x": 0.1}, alpha=0.05)
    iv_top = surr_sat.predict({"x": 20.0}, alpha=0.05)
    assert iv_top.predicted > iv_low.predicted + 40.0
    assert iv_top.ucb >= 88.0

    # 2. Genuine interior-vertex inverted-U curve (sweet spot at x=0) unlocks quadratic basis
    recs_u: list[EvaluationRecord] = []
    for i in range(40):
        x = rng.uniform(-2.5, 2.5)
        y = max(0.0, 85.0 - 14.0 * x * x + rng.gauss(0.0, 2.0))
        recs_u.append(EvaluationRecord(f"u{i}", None, {"x": x}, {"x": x}, {}, y))
    surr_u = ConformalSurrogate(["x"], score_bounds=(0.0, 100.0)).fit(recs_u)
    assert (0, "sq") in surr_u.nl_transforms
    assert surr_u.loo_r2 > 0.85
    assert surr_u.predict({"x": 0.0}).predicted > surr_u.predict({"x": 2.2}).predicted + 40.0


def test_hierarchical_context_intercepts_and_partial_probe_r2_guard() -> None:
    """Context intercepts improve multi-context offset accuracy without letting dead probes
    borrow context R^2 to pass min_surrogate_r2."""
    rng = random.Random(505)
    offsets = {"c0": -18.0, "c1": -6.0, "c2": 6.0, "c3": 18.0}
    recs: list[EvaluationRecord] = []
    for i in range(40):
        ctx = f"c{i % 4}"
        sig = rng.uniform(0.0, 1.0)
        dead = rng.gauss(0.0, 1.0)
        y = 50.0 + offsets[ctx] + 25.0 * sig + rng.gauss(0.0, 1.5)
        recs.append(
            EvaluationRecord(f"h{i}", ctx, {"sig": sig, "dead": dead}, {"sig": sig, "dead": dead}, {}, y)
        )

    # Informative probe gains huge accuracy & high partial probe R^2
    s_plain = ConformalSurrogate(["sig"], use_context_intercepts=False).fit(recs)
    s_hier = ConformalSurrogate(["sig"], use_context_intercepts=True).fit(recs)
    assert len(s_hier.ctx_levels) == 4
    assert s_hier.loo_r2 > s_plain.loo_r2 + 0.35
    assert s_hier.probe_partial_r2 > 0.85
    assert (
        s_hier.predict({"sig": 0.5}, context="c3").predicted
        > s_hier.predict({"sig": 0.5}, context="c0").predicted + 25.0
    )

    # Dead noise probe MUST report near-zero partial R^2 even when contexts have huge offsets!
    s_dead = ConformalSurrogate(["dead"], use_context_intercepts=True).fit(recs)
    iv_dead = s_dead.predict({"dead": 0.0}, context="c0")
    assert iv_dead.loo_r2 < 0.10, f"Dead probe borrowed context R^2: {iv_dead.loo_r2}"


def test_smooth_schweppe_tukey_rejects_dual_xy_bad_leverage_spikes() -> None:
    """Simultaneous extreme X+Y crash/spike outliers must be suppressed to near-zero influence
    so slope and LOO R^2 remain accurate while good leverage inliers are retained."""
    rng = random.Random(606)
    recs: list[EvaluationRecord] = []
    for i in range(42):
        z = rng.gauss(0.0, 1.0)
        y = 55.0 + 12.0 * z + rng.gauss(0.0, 1.5)
        px = z + rng.gauss(0.0, 0.15)
        if i in (5, 13, 21, 29, 36):
            # Catastrophic dual X+Y bad-leverage crash points
            px = 30.0 if i % 2 == 0 else -30.0
            y = -180.0
        recs.append(EvaluationRecord(f"c{i}", None, {"px": px}, {"px": px}, {}, y))
    surr = ConformalSurrogate(["px"], robust_huber=True).fit(recs)
    assert surr.loo_r2 > 0.85
    # Prediction for clean high-z vs low-z must preserve positive ~12/sigma slope
    iv_hi = surr.predict({"px": 1.5}, alpha=0.05)
    iv_lo = surr.predict({"px": -1.5}, alpha=0.05)
    assert iv_hi.predicted > iv_lo.predicted + 25.0


def test_highdim_robust_prefilter_recovers_signal_in_noisy_20d_bag() -> None:
    """High-dimensional robust-correlation prefilter caps feature count and recovers true signals."""
    rng = random.Random(707)
    keys = [f"bag.f{j:02d}" for j in range(20)]
    recs: list[EvaluationRecord] = []
    for i in range(45):
        xs = [rng.gauss(0.0, 1.0) for _ in range(20)]
        y = 50.0 + 10.0 * xs[0] + 7.0 * xs[1] + rng.gauss(0.0, 1.8)
        feats = {k: xs[j] for j, k in enumerate(keys)}
        recs.append(EvaluationRecord(f"h{i}", None, feats, {"bag": xs[0]}, {}, y))
    surr = ConformalSurrogate(keys, highdim_prefilter_k=8).fit(recs)
    assert len(surr.feature_keys) <= 8
    assert "bag.f00" in surr.feature_keys and "bag.f01" in surr.feature_keys
    assert surr.loo_r2 > 0.90


def test_soft_z_compression_prevents_x_spike_conformal_poisoning() -> None:
    """Extreme negative X-spikes on normal-Y calibration points must not explode linear
    extrapolation or poison q95, while raw max_abs_z still detects OOD inputs."""
    rng = random.Random(808)
    recs: list[EvaluationRecord] = []
    for i in range(44):
        z = rng.gauss(0.0, 1.0)
        y = 55.0 + 10.0 * z + rng.gauss(0.0, 1.5)
        px = z + rng.gauss(0.0, 0.15)
        if i in (6, 17, 28, 38):
            # Extreme negative X-spike with normal Y (would yield r = +350 without soft_z_cap!)
            px = -35.0
        recs.append(EvaluationRecord(f"x{i}", None, {"px": px}, {"px": px}, {}, y))
    surr = ConformalSurrogate(["px"], robust_huber=True, soft_z_cap=4.0).fit(recs)
    # Conformal half-width on clean in-distribution point stays tight (not poisoned to +100+)
    iv_clean = surr.predict({"px": -1.5}, alpha=0.05)
    assert iv_clean.ucb - iv_clean.predicted < 25.0
    # Raw max_abs_z remains uncompressed so OOD guard still detects extreme inputs
    assert surr.max_abs_z({"px": -35.0}) > 20.0


def test_changepoint_nexcp_adapts_to_regime_flip_and_ignores_crashes() -> None:
    """Crash-immune Welch change-point NexCP triggers on genuine regime shifts (lifting post-flip
    predictions) while staying inactive under stationary extreme negative crashes."""
    rng = random.Random(909)
    # 1. Abrupt +20 upward regime shift after candidate 24
    recs_shift: list[EvaluationRecord] = []
    for i in range(42):
        z = rng.gauss(0.0, 1.0)
        y = (45.0 if i < 24 else 65.0) + 8.0 * z + rng.gauss(0.0, 1.5)
        recs_shift.append(EvaluationRecord(f"s{i}", None, {"x": z}, {"x": z}, {}, y))
    s_adapt = ConformalSurrogate(["x"], drift_adaptation=True).fit(recs_shift)
    s_static = ConformalSurrogate(["x"], drift_adaptation=False).fit(recs_shift)
    assert s_adapt.drift_active is True
    assert s_adapt.predict({"x": 0.0}).predicted > s_static.predict({"x": 0.0}).predicted + 8.0
    assert s_adapt.predict({"x": 0.0}).predicted > 60.0

    # 2. Stationary sweep with severe -350 crashes must NOT trigger a fake change-point
    recs_crash: list[EvaluationRecord] = []
    for i in range(42):
        z = rng.gauss(0.0, 1.0)
        y = 50.0 + 8.0 * z + rng.gauss(0.0, 1.5)
        if i in (3, 9, 14):
            y = -350.0
        recs_crash.append(EvaluationRecord(f"c{i}", None, {"x": z}, {"x": z}, {}, y))
    s_crash = ConformalSurrogate(["x"], drift_adaptation=True).fit(recs_crash)
    assert s_crash.drift_active is False


def test_weighted_quantile_small_n_uses_effective_sample_size() -> None:
    """When NexCP recency weights shrink total_w / w_test below 1/alpha - 1, small-n fallback
    must scale with effective sample size n_eff = total_w / w_test rather than raw n."""
    from speceval.linalg import weighted_conformal_quantile

    vals = [float(i) for i in range(50)]
    # 40 stale points downweighted to 0.05 + 10 fresh points at 1.0 -> total_w = 12.0 (< 19 for alpha=0.05)
    rec_ws = [0.05] * 40 + [1.0] * 10
    q_nexcp = weighted_conformal_quantile(vals, rec_ws, 0.95, w_test=1.0)
    # Must exceed max(vals)=49.0 because total_w=12 < 19, with full student-t small-n safety margin
    assert q_nexcp > 49.0 + 5.0


def test_hierarchical_partial_pooling_context_slopes_handles_opposing_signs() -> None:
    """Strict-gated hierarchical ctx x slope recovers opposing within-context slopes (+14 vs -14)
    even when global linear slope cancels to zero, while keeping pooled n-sample calibration."""
    rng = random.Random(1001)
    recs: list[EvaluationRecord] = []
    for i in range(72):
        c_idx = i % 6
        ctx = f"ctx_{c_idx}"
        slope = 14.0 if (c_idx % 2 == 0) else -14.0
        x = rng.gauss(0.0, 1.0)
        noise = rng.gauss(0.0, 1.0)
        y = 50.0 + (c_idx - 2.5) * 4.0 + slope * x + rng.gauss(0.0, 1.8)
        recs.append(EvaluationRecord(f"c{i}", ctx, {"sig": x, "noi": noise}, {"sig": x, "noi": noise}, {}, y))

    s_int = ConformalSurrogate(["sig", "noi"], use_context_intercepts=True, use_context_slopes=False).fit(
        recs
    )
    s_slp = ConformalSurrogate(["sig", "noi"], use_context_intercepts=True, use_context_slopes=True).fit(recs)
    assert s_slp.ctx_slope_col is not None
    assert len(s_slp.ctx_slope_levels) == 6
    assert s_slp.n_samples == 72
    assert s_slp.loo_r2 > 0.88
    assert s_slp.loo_r2 > s_int.loo_r2 + 0.50
    # Positive-slope context (ctx_0: 40 + 14*1.5 = 61) vs negative-slope context (ctx_1: 44 - 14*1.5 = 23)
    p_pos = s_slp.predict({"sig": 1.5, "noi": 0.0}, context="ctx_0").predicted
    p_neg = s_slp.predict({"sig": 1.5, "noi": 0.0}, context="ctx_1").predicted
    assert p_pos > 55.0
    assert p_neg < 30.0
    assert p_pos > p_neg + 30.0


def test_bounded_bernoulli_heteroscedasticity_and_homoscedastic_unbounded_default() -> None:
    """Bounded targets [lo, hi] use the concave Bernoulli variance envelope (tight near bounds),
    while unbounded targets stay cleanly homoscedastic without heuristic log-scale assumptions."""
    rng = random.Random(1002)
    recs_bounded: list[EvaluationRecord] = []
    recs_unbounded: list[EvaluationRecord] = []
    for i in range(60):
        x = rng.uniform(-2.5, 2.5)
        p = 1.0 / (1.0 + math.exp(-1.6 * x))
        sig_b = 22.0 * math.sqrt(max(0.01, p * (1.0 - p)))
        yb = min(100.0, max(0.0, 100.0 * p + rng.gauss(0.0, sig_b)))
        recs_bounded.append(EvaluationRecord(f"b{i}", None, {"x": x}, {"x": x}, {}, yb))

        sig_u = 0.5 + 3.5 * math.exp(0.7 * x)
        yu = 20.0 + 10.0 * x + rng.gauss(0.0, sig_u)
        recs_unbounded.append(EvaluationRecord(f"u{i}", None, {"x": x}, {"x": x}, {}, yu))

    sb = ConformalSurrogate(["x"], score_bounds=(0.0, 100.0), heteroscedastic_bounds=True).fit(recs_bounded)
    assert sb._hetero_active is True
    assert sb._hetero_kind == "bounded"
    # Interior (p~0.5) has strictly larger multiplier than near the 0/100 boundaries
    assert sb._hetero_mult(50.0) > sb._hetero_mult(5.0) * 1.3
    assert sb._hetero_mult(50.0) > sb._hetero_mult(95.0) * 1.3

    su = ConformalSurrogate(["x"], score_bounds=None, heteroscedastic_bounds=True).fit(recs_unbounded)
    assert su._hetero_active is False
    assert su._hetero_kind == "none"
    assert su._hetero_mult(10.0) == 1.0
    assert su._hetero_mult(100.0) == 1.0


def test_anticollinear_pairwise_interaction_and_bounded_nystrom_rbf_basis() -> None:
    """Pairwise interaction captures 2D x1*x2, refuses collinear z^2 forgery, and Nystrom RBF captures
    2D multimodal hills with strictly bounded [0, 1] tail behavior."""
    rng = random.Random(1003)

    # 1. Pure 2D multiplicative interaction (linear R^2 ~ 0 -> pairwise unlocks R^2 > 0.85)
    recs_xor: list[EvaluationRecord] = []
    for i in range(48):
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        y = 50.0 + 18.0 * (x1 * x2) + 3.0 * x1 - 2.0 * x2 + rng.gauss(0.0, 2.0)
        recs_xor.append(EvaluationRecord(f"x{i}", None, {"a": x1, "b": x2}, {"a": x1, "b": x2}, {}, y))
    s_xor = ConformalSurrogate(["a", "b"], nonlinear_basis=True, kernel_basis=True).fit(recs_xor)
    assert len(s_xor.interact_pairs) == 1
    assert s_xor.loo_r2 > 0.85
    assert (
        s_xor.predict({"a": 1.5, "b": 1.5}).predicted > s_xor.predict({"a": 1.5, "b": -1.5}).predicted + 40.0
    )

    # 2. Collinear monotone proxies (corr > 0.90) must NOT activate pairwise interaction (prevents z^2 cliff)
    recs_col: list[EvaluationRecord] = []
    for i in range(40):
        z = rng.uniform(-2.0, 2.0)
        a = z + rng.gauss(0.0, 0.15)
        b = z + rng.gauss(0.0, 0.15)
        y = 50.0 + 15.0 * z + rng.gauss(0.0, 1.5)
        recs_col.append(EvaluationRecord(f"l{i}", None, {"a": a, "b": b}, {"a": a, "b": b}, {}, y))
    s_col = ConformalSurrogate(["a", "b"], nonlinear_basis=True, kernel_basis=True).fit(recs_col)
    assert not s_col.interact_pairs

    # 3. 2D multimodal Gaussian hills unlock bounded Nystrom RBF basis cleanly
    recs_rbf: list[EvaluationRecord] = []
    for i in range(64):
        u = rng.uniform(-2.2, 2.2)
        v = rng.uniform(-2.2, 2.2)
        y = (
            25.0
            + 55.0 * math.exp(-0.55 * ((u - 0.9) ** 2 + (v + 0.7) ** 2))
            + 38.0 * math.exp(-0.65 * ((u + 1.1) ** 2 + (v - 0.9) ** 2))
            + rng.gauss(0.0, 1.8)
        )
        recs_rbf.append(EvaluationRecord(f"r{i}", None, {"u": u, "v": v}, {"u": u, "v": v}, {}, y))
    s_rbf = ConformalSurrogate(["u", "v"], nonlinear_basis=True, kernel_basis=True).fit(recs_rbf)
    assert len(s_rbf.rbf_centers) >= 4
    assert s_rbf.loo_r2 > 0.75
    assert (
        s_rbf.predict({"u": 0.9, "v": -0.7}).predicted
        > s_rbf.predict({"u": -1.8, "v": -1.8}).predicted + 25.0
    )


def test_online_cusum_drift_reset_and_cost_rational_warmup_aux_guard() -> None:
    """Page CUSUM OOS tracker stays quiet on isolated stationary draws, resets immediately on
    audited false-exit alarms, and warmup aux guard skips expensive optional auxiliary probes."""
    from speceval.policy import AdaptiveVOIPolicy, ThresholdSpec
    from speceval.replay import ReplayItem, replay_archive
    from speceval.types import Probe

    # 1. Cost-rational warmup aux guard skips optional probe costing 1.6x target cost during warmup
    rng = random.Random(1004)
    probes = [
        Probe("cheap_proxy", cost_prior=1.5),
        Probe("expensive_aux", cost_prior=24.0),
        Probe("target", cost_prior=15.0, is_target=True),
    ]
    items = [
        ReplayItem(
            f"w{i}",
            "default",
            y := 50.0 + 14.0 * (z := rng.gauss(0.0, 1.0)) + rng.gauss(0.0, 2.0),
            {"cheap_proxy": z + rng.gauss(0.0, 0.2), "expensive_aux": z + rng.gauss(0.0, 0.1), "target": y},
            {"cheap_proxy": 1.5, "expensive_aux": 24.0, "target": 15.0},
        )
        for i in range(24)
    ]
    pol_guarded = AdaptiveVOIPolicy(
        alpha=0.05, threshold=ThresholdSpec(mode="top_k", top_k=3), min_warmup=10, warmup_aux_cost_cap=0.45
    )
    pol_unguarded = AdaptiveVOIPolicy(
        alpha=0.05, threshold=ThresholdSpec(mode="top_k", top_k=3), min_warmup=10, warmup_aux_cost_cap=0.0
    )
    rep_g = replay_archive(items, probes, policy=pol_guarded, top_k=3, seed=1004)
    rep_u = replay_archive(items, probes, policy=pol_unguarded, top_k=3, seed=1004)
    assert rep_g.top1_found
    assert rep_g.cost_saved_pct > rep_u.cost_saved_pct + 25.0

    # 2. Default policy keeps online_drift_adaptation=False (passive NexCP only); opt-in CUSUM
    # stays at exact nominal alpha after 1 isolated exceedance and triggers only on clustered misses.
    assert AdaptiveVOIPolicy(alpha=0.05).online_drift_adaptation is False
    pol_cusum = AdaptiveVOIPolicy(alpha=0.05, online_drift_adaptation=True)
    recs_hist: list[EvaluationRecord] = []
    for i in range(5):
        cid = f"n{i}"
        pol_cusum._pending_oos[cid] = (0.8, 50.0, 56.0, 6.0)
        recs_hist.append(EvaluationRecord(cid, None, {"x": 0.0}, {"x": 0.0}, {}, 51.0))
    pol_cusum._update_oos_drift_tracker(recs_hist)
    assert pol_cusum._aci_alpha == 0.05
    assert pol_cusum._forced_reset_cid is None

    # One isolated miss (even audited) must NOT tighten alpha or force a reset
    pol_cusum._pending_oos["c0"] = (0.8, 50.0, 56.0, 6.0)
    pol_cusum._update_oos_drift_tracker(
        [EvaluationRecord("c0", None, {"x": 0.0}, {"x": 0.0}, {}, 60.0, audited=True, audit_weight=10.0)]
    )
    assert pol_cusum._aci_alpha == 0.05
    assert pol_cusum._forced_reset_cid is None

    # A second consecutive OOS exceedance indicates genuine clustered shift -> tightens & resets
    pol_cusum._pending_oos["c1"] = (0.8, 50.0, 56.0, 6.0)
    pol_cusum._update_oos_drift_tracker(
        [EvaluationRecord("c1", None, {"x": 0.0}, {"x": 0.0}, {}, 64.0, audited=False, audit_weight=1.0)]
    )
    assert pol_cusum._aci_alpha < 0.05
    assert pol_cusum._forced_reset_cid is not None


def test_nexcp_basis_dof_guard_preserves_rbf_fit_under_small_post_reset_tail() -> None:
    """When a drift reset leaves fewer post-reset points than RBF basis DoF, the NexCP DoF guard
    preserves the stable nonlinear mean fit with recency-weighted conformal calibration instead of
    collapsing LOO R^2 to 0."""
    rng = random.Random(5051)
    recs: list[EvaluationRecord] = []
    for i in range(36):
        u = rng.uniform(-2.0, 2.0)
        v = rng.uniform(-2.0, 2.0)
        y = 30.0 + 60.0 * math.exp(-0.7 * (u * u + v * v)) + rng.gauss(0.0, 2.0)
        recs.append(EvaluationRecord(f"r{i:02d}", "default", {"u": u, "v": v}, {}, {}, y))

    # Baseline without reset learns strong Nystrom RBF fit
    s_base = ConformalSurrogate(["u", "v"], kernel_basis=True, nonlinear_basis=True).fit(recs)
    assert s_base.loo_r2 > 0.60
    assert len(s_base.rbf_centers) >= 4

    # Append 3 post-reset points far in the flat skirt so naive 10-param RBF refit collapses R^2 -> 0
    recs_reset = list(recs) + [
        EvaluationRecord("r36", "default", {"u": 1.9, "v": 1.9}, {}, {}, 31.0),
        EvaluationRecord("r37", "default", {"u": -1.9, "v": 1.8}, {}, {}, 30.2),
        EvaluationRecord("r38", "default", {"u": 1.8, "v": -1.9}, {}, {}, 30.8),
    ]
    s_reset = ConformalSurrogate(
        ["u", "v"],
        kernel_basis=True,
        nonlinear_basis=True,
        drift_adaptation=True,
        forced_reset_cid="r36",
    ).fit(recs_reset)
    assert s_reset.drift_active is True
    assert s_reset.loo_r2 > 0.55
    # NexCP recency weighting still downweights old records relative to recent ones
    assert s_reset.sample_weights[-1] > s_reset.sample_weights[0] * 5.0
