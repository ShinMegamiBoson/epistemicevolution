"""End-to-end tests for SpecEval engine, AdaptiveVOIPolicy, shards, sans-I/O mode, and ASI."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from speceval import (
    AdaptiveVOIPolicy,
    AlwaysFullPolicy,
    FixedCascadePolicy,
    Probe,
    ProbeOutput,
    SpecEval,
    ThresholdSpec,
    format_batch_asi,
)


def _make_context_flip_candidate(rng: random.Random, ctx: str, is_good: bool) -> dict[str, float | str]:
    """Synthetic candidate where the optimal cheap probe FLIPS depending on context."""
    if ctx == "aggressive":
        # KL probe strongly predicts score; NLL probe is pure noise
        kl = rng.uniform(0.002, 0.008) if is_good else rng.uniform(0.025, 0.080)
        nll = rng.uniform(0.0, 1.0)
        score = 80.0 - 900.0 * kl + rng.gauss(0.0, 2.0)
    else:
        # NLL probe strongly predicts score; KL probe is pure noise
        kl = rng.uniform(0.002, 0.008)
        nll = rng.uniform(0.75, 0.98) if is_good else rng.uniform(0.05, 0.45)
        score = 20.0 + 65.0 * nll + rng.gauss(0.0, 2.0)
    return {"ctx": ctx, "kl": kl, "nll": nll, "score": score}


def test_adaptive_policy_flips_probe_order_by_context() -> None:
    """Signature test: policy must learn probe_kl first for 'aggressive' and probe_nll first for 'conservative'."""
    rng = random.Random(2026)
    probes = [
        Probe("probe_kl", fn=lambda c, _: ProbeOutput({"probe_kl": -c["kl"]}, cost=2.0), cost_prior=2.0),
        Probe("probe_nll", fn=lambda c, _: ProbeOutput({"probe_nll": c["nll"]}, cost=2.0), cost_prior=2.0),
        Probe("full_eval", fn=lambda c, _: ProbeOutput({"full_eval": c["score"]}, cost=50.0), cost_prior=50.0, is_target=True),
    ]
    policy = AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=6),
        min_warmup=16,
        audit_rate=0.05,
        context_prior_strength=2.0,
        explore_bonus=0.01,
    )
    se = SpecEval(probes, policy=policy, seed=7)

    # Generate 80 candidates alternating contexts (25% good, 75% duds)
    cands = []
    for i in range(80):
        ctx = "aggressive" if i % 2 == 0 else "conservative"
        is_good = (i % 4 == 0)
        cands.append(_make_context_flip_candidate(rng, ctx, is_good))

    results = se.evaluate_batch(cands, context_fn=lambda c: str(c["ctx"]))
    # Check learned first probe AFTER warmup (last 40 candidates)
    post = results[40:]
    agg_first = [r.probe_order[0] for r in post if r.context == "aggressive"]
    con_first = [r.probe_order[0] for r in post if r.context == "conservative"]

    assert agg_first.count("probe_kl") >= int(0.75 * len(agg_first)), f"Expected probe_kl first for aggressive, got {agg_first}"
    assert con_first.count("probe_nll") >= int(0.75 * len(con_first)), f"Expected probe_nll first for conservative, got {con_first}"

    st = se.stats()
    assert st["speedup_x"] > 1.8, f"Expected >1.8x speedup, got {st}"
    assert st["early_exits"] >= 25


def test_zero_overhead_additive_shards_and_exact_reconstruction() -> None:
    """Additive shards must reconstruct exact full score with 0% overhead on survivors."""
    rng = random.Random(11)
    probes = [
        Probe("shard_1", fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=10.0), cost_prior=10.0, shard_weight=0.25),
        Probe("shard_2", fn=lambda c, _: ProbeOutput({"shard_2": c["s2"]}, cost=10.0), cost_prior=10.0, shard_weight=0.25, depends_on=("shard_1",)),
        Probe("shard_3", fn=lambda c, _: ProbeOutput({"shard_3": c["s3"]}, cost=20.0), cost_prior=20.0, shard_weight=0.50, depends_on=("shard_2",)),
    ]
    se = SpecEval(
        probes,
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=5),
        min_warmup=12,
        audit_rate=0.0,
        score_bounds=(0.0, 100.0),
        seed=3,
    )

    cands = []
    for i in range(45):
        base = 82.0 if i % 5 == 0 else rng.uniform(20.0, 50.0)
        s1 = min(100.0, max(0.0, base + rng.gauss(0.0, 3.0)))
        s2 = min(100.0, max(0.0, base + rng.gauss(0.0, 3.0)))
        s3 = min(100.0, max(0.0, base + rng.gauss(0.0, 3.0)))
        cands.append({"s1": s1, "s2": s2, "s3": s3, "true": 0.25 * s1 + 0.25 * s2 + 0.50 * s3})

    results = se.evaluate_batch(cands)
    for cand, res in zip(cands, results):
        if not res.exited_early:
            assert res.score is not None
            assert abs(res.score - cand["true"]) < 1e-9
            # Exact zero overhead: total cost equals sum of shards (40.0)
            assert abs(res.total_cost - 40.0) < 1e-9

    # Post-warmup speedup (excluding the 12 mandatory warmup full runs) must exceed 2.0x,
    # and overall speedup including warmup must exceed 1.6x with zero accuracy loss on survivors.
    assert se.stats()["speedup_x"] > 1.6
    post_cost = sum(r.total_cost for r in results[12:])
    post_full = sum(r.full_cost_estimate for r in results[12:])
    assert post_full / post_cost > 2.0


def test_sans_io_matches_callback_mode_identically() -> None:
    """Sans-I/O distributed API must produce identical decisions and scores to callback mode."""
    rng = random.Random(55)
    data = []
    for i in range(30):
        x = rng.uniform(0.0, 10.0)
        y = 5.0 * x + rng.gauss(0.0, 1.5)
        data.append({"id": f"c{i}", "x": x, "y": y})

    probes_cb = [
        Probe("cheap", fn=lambda c, _: ProbeOutput({"cheap": c["x"]}, cost=1.0), cost_prior=1.0),
        Probe("target", fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=20.0), cost_prior=20.0, is_target=True),
    ]
    probes_io = [
        Probe("cheap", fn=None, cost_prior=1.0),
        Probe("target", fn=None, cost_prior=20.0, is_target=True),
    ]

    se_cb = SpecEval(probes_cb, min_warmup=10, audit_rate=0.1, seed=9)
    se_io = SpecEval(probes_io, min_warmup=10, audit_rate=0.1, seed=9)

    for d in data:
        r_cb = se_cb.evaluate(d, candidate_id=d["id"])

        sess = se_io.start(candidate_id=d["id"])
        while True:
            act = se_io.next_action(sess)
            if act.kind == "finish":
                break
            if act.probe_name == "cheap":
                se_io.record_probe(sess, "cheap", d["x"], cost=1.0)
            else:
                se_io.record_probe(sess, "target", d["y"], cost=20.0)
        r_io = se_io.finish(sess)

        assert r_cb.exited_early == r_io.exited_early
        assert r_cb.probe_order == r_io.probe_order
        assert r_cb.score == r_io.score
        assert abs(r_cb.total_cost - r_io.total_cost) < 1e-9


def test_new_context_protection_hard_bounds_audit_and_persistence(tmp_path: Path) -> None:
    probes = [
        Probe("kl", fn=lambda c, _: ProbeOutput({"kl": c["kl"]}, cost=1.0), cost_prior=1.0, hard_max=0.05),
        Probe("target", fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=20.0), cost_prior=20.0, is_target=True),
    ]
    se = SpecEval(probes, min_warmup=12, audit_rate=0.0, protect_new_context=True, seed=0)

    # Warmup in context "A"
    for i in range(14):
        se.evaluate({"kl": 0.005 + 0.001 * i, "y": 80.0 - 1500.0 * (0.005 + 0.001 * i)}, context="A")

    # Hard bound triggers immediately even on brand-new context "B_bad"
    r_hard = se.evaluate({"kl": 0.12, "y": 99.0}, context="B_bad")
    assert r_hard.hard_failed and r_hard.exited_early and r_hard.score is None

    # Brand-new context "B_ood" with bad-looking KL (still under hard_max) must NOT exit early
    r_new = se.evaluate({"kl": 0.045, "y": 92.0}, context="B_ood")
    assert not r_new.exited_early and r_new.score == 92.0

    # Format ASI & batch ASI
    asi_txt = se.format_asi(r_hard)
    assert "EARLY_EXIT" in asi_txt and "hard_max" in asi_txt
    assert "B_ood" in format_batch_asi([r_hard, r_new])

    # Persistence roundtrip
    save_p = tmp_path / "ledger.jsonl"
    se.save(save_p)
    restored = SpecEval.load(save_p, probes=probes)
    assert len(restored.records) == len(se.records)
    assert abs(restored.cost_estimates["kl"] - se.cost_estimates["kl"]) < 1e-9


def test_invalid_probe_dag_raises() -> None:
    with pytest.raises(ValueError, match="Cycle"):
        SpecEval(
            [
                Probe("a", depends_on=("b",)),
                Probe("b", depends_on=("a",), is_target=True),
            ]
        )


def test_fixed_and_always_full_policies_run() -> None:
    probes = [
        Probe("p1", fn=lambda c, _: ProbeOutput({"p1": c["p1"]}, cost=1.0), cost_prior=1.0),
        Probe("t", fn=lambda c, _: ProbeOutput({"t": c["t"]}, cost=10.0), cost_prior=10.0, is_target=True),
    ]
    se_fixed = SpecEval(probes, policy=FixedCascadePolicy(["p1", "t"], static_cutoffs={"p1": (0.5, None)}))
    r1 = se_fixed.evaluate({"p1": 0.2, "t": 10.0})
    r2 = se_fixed.evaluate({"p1": 0.8, "t": 90.0})
    assert r1.exited_early and not r2.exited_early

    se_full = SpecEval(probes, policy=AlwaysFullPolicy())
    rf = se_full.evaluate({"p1": 0.1, "t": 10.0})
    assert not rf.exited_early and rf.score == 10.0


def test_anthropic_model_warning_runtime_and_asi() -> None:
    probes = [
        Probe("p1", fn=lambda c, _: ProbeOutput({"p1": c["p1"]}, cost=1.0), cost_prior=1.0),
        Probe("t", fn=lambda c, _: ProbeOutput({"t": c["t"]}, cost=10.0), cost_prior=10.0, is_target=True),
    ]
    se = SpecEval(probes, policy=AlwaysFullPolicy())

    with pytest.warns(UserWarning, match="untrustworthy for ML-related tasks"):
        res = se.evaluate({"p1": 0.5, "t": 50.0}, model="claude-sonnet-5-5")

    with pytest.warns(UserWarning, match="untrustworthy for ML-related tasks"):
        se.evaluate({"p1": 0.5, "t": 50.0, "provider": "anthropic"})

    # Non-Anthropic models emit no warning, and ASI prompt stays clean (no prompt contamination)
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        se.evaluate({"p1": 0.5, "t": 50.0}, model="gemini-4-neon", context="dora|lion")
    assert len(caught) == 0

    asi_text = se.format_asi(res)
    assert "Anthropic models" not in asi_text
    assert "Anthropic models" not in format_batch_asi([res])


def test_dynamic_probe_registration_backfill_retire_and_blindspots() -> None:
    """Models can inspect surrogate_blindspots(), register a new probe mid-run, backfill it, and watch it win."""
    rng = random.Random(77)
    probes = [
        Probe("weak_proxy", fn=lambda c, _: ProbeOutput({"weak_proxy": c["noise"]}, cost=2.0), cost_prior=2.0),
        Probe("target", fn=lambda c, _: ProbeOutput({"target": c["score"]}, cost=50.0), cost_prior=50.0, is_target=True),
    ]
    se = SpecEval(probes, min_warmup=12, audit_rate=0.0, seed=1)

    history = []
    for i in range(18):
        latent = rng.uniform(0.0, 1.0)
        cand = {"id": f"c{i:02d}", "noise": rng.uniform(0.0, 1.0), "latent": latent, "score": 20.0 + 70.0 * latent + rng.gauss(0.0, 1.5)}
        history.append(cand)
        se.evaluate(cand, candidate_id=cand["id"])

    # Existing weak_proxy has blindspots (false passes & surprise winners)
    spots = se.surrogate_blindspots(top_k=5)
    assert len(spots) == 5
    assert spots[0]["abs_error"] > 10.0

    # Reflection model proposes a brand-new sharp metric and backfills it on history!
    new_probe = Probe("model_proposed_signal", fn=lambda c, _: ProbeOutput({"model_proposed_signal": c["latent"]}, cost=1.5), cost_prior=1.5)
    se.register_probe(new_probe, trial_budget=6)
    n_upd = se.backfill_probe("model_proposed_signal", {c["id"]: c["latent"] for c in history})
    assert n_upd == len(history)

    # Leaderboard immediately ranks the model-proposed signal #1 with high LOO R^2!
    lb = se.probe_leaderboard()
    assert lb[0]["probe"] == "model_proposed_signal"
    assert lb[0]["loo_r2"] > 0.90

    # New evaluations immediately pick the model-proposed signal and start early-exiting duds!
    exits = 0
    for i in range(18, 40):
        latent = 0.95 if i % 5 == 0 else rng.uniform(0.0, 0.35)
        cand = {"id": f"c{i:02d}", "noise": rng.uniform(0.0, 1.0), "latent": latent, "score": 20.0 + 70.0 * latent + rng.gauss(0.0, 1.5)}
        r = se.evaluate(cand, candidate_id=cand["id"])
        assert r.probe_order[0] == "model_proposed_signal"
        if r.exited_early:
            exits += 1
    assert exits >= 12

    # Soft-retiring weak_proxy keeps archive history intact and removes it from future schedules
    se.retire_probe("weak_proxy")
    r_after = se.evaluate({"noise": 0.5, "latent": 0.95, "score": 88.0}, candidate_id="c_final")
    assert "weak_proxy" not in r_after.probe_order


def test_mandatory_prerequisite_closure_cost_and_speedup() -> None:
    """When target shards depend on mandatory training stages, full_cost_estimate and cost_saved include them."""
    rng = random.Random(13)
    probes = [
        Probe("early_train", fn=lambda c, _: ProbeOutput({"early_train": c["early"]}, cost=5.0), cost_prior=5.0),
        Probe(
            "full_train",
            fn=lambda c, _: ProbeOutput({"full_train": c["early"]}, cost=15.0),
            cost_prior=15.0,
            depends_on=("early_train",),
        ),
        Probe(
            "shard_1",
            fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=2.0),
            cost_prior=2.0,
            shard_weight=0.5,
            depends_on=("full_train",),
        ),
        Probe(
            "shard_2",
            fn=lambda c, _: ProbeOutput({"shard_2": c["s2"]}, cost=2.0),
            cost_prior=2.0,
            shard_weight=0.5,
            depends_on=("shard_1",),
        ),
    ]
    se = SpecEval(probes, min_warmup=10, audit_rate=0.0, alpha=0.05, seed=3)
    for i in range(28):
        good = i % 4 == 0
        base = rng.uniform(82.0, 92.0) if good else rng.uniform(40.0, 58.0)
        cand = {
            "early": base + rng.gauss(0.0, 1.5),
            "s1": base + rng.gauss(0.0, 1.0),
            "s2": base + rng.gauss(0.0, 1.0),
        }
        r = se.evaluate(cand, candidate_id=f"tr_{i:02d}")
        assert abs(r.full_cost_estimate - 24.0) < 1e-6
    st = se.stats()
    assert st["early_exits"] >= 8
    assert st["speedup_x"] > 1.5
    assert st["cost_saved_pct"] > 33.0


def test_unbackfilled_dynamic_probe_preserves_conformal_exits_and_blindspots() -> None:
    """Registering a dynamic probe WITHOUT backfill must not blind conformal early-exits or blindspots."""
    rng = random.Random(42)
    probes = [
        Probe("kl", fn=lambda c, _: ProbeOutput({"kl": c["kl"]}, cost=1.0), cost_prior=1.0),
        Probe("shard_1", fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=10.0), cost_prior=10.0, shard_weight=0.5),
        Probe(
            "shard_2",
            fn=lambda c, _: ProbeOutput({"shard_2": c["s2"]}, cost=20.0),
            cost_prior=20.0,
            shard_weight=0.5,
            depends_on=("shard_1",),
        ),
    ]
    se = SpecEval(
        probes,
        alpha=0.10,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=8,
        audit_rate=0.0,
        score_bounds=(0.0, 100.0),
        seed=0,
    )

    # 8 warmup runs (mix of strong ~80 and weak ~45)
    for i in range(8):
        base = 82.0 if i < 4 else 45.0
        s1 = base + rng.gauss(0.0, 2.0)
        s2 = base + rng.gauss(0.0, 2.0)
        se.evaluate({"kl": -0.001 * i, "s1": s1, "s2": s2, "dyn": rng.random()}, candidate_id=f"w{i}")

    # Register a multi-feature dynamic probe WITHOUT calling backfill_probe()
    se.register_probe(
        Probe(
            "dyn_probe",
            fn=lambda c, _: ProbeOutput({"a": c["dyn"], "b": c["dyn"] * 0.5, "c": 1.0 - c["dyn"]}, cost=1.0),
            cost_prior=1.0,
        ),
        trial_budget=4,
    )

    # Clear dud evaluated immediately after registration (0 historical dyn_probe rows) must STILL exit at shard_1!
    dud = se.evaluate({"kl": -0.002, "s1": 30.0, "s2": 32.0, "dyn": 0.4}, candidate_id="dud_0")
    assert "dyn_probe" in dud.probe_order
    assert dud.exited_early, f"Unbackfilled dyn_probe blinded conformal early-exit: {dud}"
    assert dud.exit_stage == "shard_1"
    assert dud.predicted_score is not None and dud.predicted_score > 10.0
    assert dud.ucb is not None and dud.ucb < 75.0

    # Winner evaluated next must survive and increment dyn_probe labeled count
    win = se.evaluate({"kl": -0.001, "s1": 86.0, "s2": 84.0, "dyn": 0.9}, candidate_id="win_0")
    assert not win.exited_early and win.score == pytest.approx(85.0)
    lb = {row["probe"]: row for row in se.probe_leaderboard()}
    assert lb["dyn_probe"]["n_labeled"] == 1
    assert len(se.surrogate_blindspots(top_k=5)) == 5


def test_full_cost_accounting_no_phantom_savings_and_variable_cost_honesty() -> None:
    """Full evaluations must use exact measured required-probe costs (no phantom EMA savings or inverted speedups)."""
    # A. Zero early exits + costs falling below cost_prior (topline_80k regression):
    #    must book 0.0 saved on every full run and negative net saved_pct for aux-probe overhead.
    probes_a = [
        Probe("aux", fn=lambda c, _: ProbeOutput({"aux": c["x"]}, cost=2.0), cost_prior=2.0),
        Probe("shard_1", fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=c["c1"]), cost_prior=200.0, shard_weight=0.5),
        Probe(
            "shard_2",
            fn=lambda c, _: ProbeOutput({"shard_2": c["s2"]}, cost=c["c2"]),
            cost_prior=400.0,
            shard_weight=0.5,
            depends_on=("shard_1",),
        ),
    ]
    se_a = SpecEval(probes_a, min_warmup=99, audit_rate=0.0, seed=0)
    for i, (c1, c2) in enumerate([(150.0, 350.0), (140.0, 320.0), (90.0, 210.0), (80.0, 190.0)]):
        r = se_a.evaluate({"x": float(i), "s1": 75.0, "s2": 75.0, "c1": c1, "c2": c2}, candidate_id=f"f{i}")
        assert not r.exited_early
        assert r.cost_saved == 0.0
        assert abs(r.full_cost_estimate - (c1 + c2)) < 1e-9
        assert abs(r.total_cost - (c1 + c2 + 2.0)) < 1e-9
    st_a = se_a.stats()
    assert st_a["early_exits"] == 0
    assert st_a["speedup_x"] < 1.0
    assert st_a["cost_saved_pct"] < 0.0

    # B. Growing per-candidate training costs (Track 2 regression):
    #    lagging EMA must not turn genuine hard/conformal exits into speedup_x < 1.0!
    probes_b = [
        Probe("train", fn=lambda c, _: ProbeOutput({"train": c["fgt"]}, cost=c["t_cost"]), cost_prior=20.0, hard_min=-3.0),
        Probe(
            "eval_s",
            fn=lambda c, _: ProbeOutput({"eval_s": c["score"]}, cost=5.0),
            cost_prior=5.0,
            is_target=True,
            depends_on=("train",),
        ),
    ]
    se_b = SpecEval(probes_b, min_warmup=10, audit_rate=0.0, seed=0)
    for i in range(12):
        # Training cost ramps linearly from 20s to 75s across candidates
        t_cost = 20.0 + 5.0 * i
        fgt = -4.0 if i in (8, 10) else -1.0
        r = se_b.evaluate({"t_cost": t_cost, "fgt": fgt, "score": 80.0}, candidate_id=f"tr{i}")
        if fgt < -3.0:
            assert r.hard_failed and r.exited_early
            assert abs(r.cost_saved - 5.0) < 1e-6
        else:
            assert r.cost_saved == 0.0
            assert abs(r.full_cost_estimate - (t_cost + 5.0)) < 1e-6
    st_b = se_b.stats()
    assert st_b["early_exits"] == 2
    assert st_b["speedup_x"] > 1.0
    assert st_b["cost_saved_pct"] > 0.0
