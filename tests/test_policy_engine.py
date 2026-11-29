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
        Probe(
            "full_eval",
            fn=lambda c, _: ProbeOutput({"full_eval": c["score"]}, cost=50.0),
            cost_prior=50.0,
            is_target=True,
        ),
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
        is_good = i % 4 == 0
        cands.append(_make_context_flip_candidate(rng, ctx, is_good))

    results = se.evaluate_batch(cands, context_fn=lambda c: str(c["ctx"]))
    # Check learned first probe AFTER warmup (last 40 candidates)
    post = results[40:]
    agg_first = [r.probe_order[0] for r in post if r.context == "aggressive"]
    con_first = [r.probe_order[0] for r in post if r.context == "conservative"]

    assert agg_first.count("probe_kl") >= int(0.75 * len(agg_first)), (
        f"Expected probe_kl first for aggressive, got {agg_first}"
    )
    assert con_first.count("probe_nll") >= int(0.75 * len(con_first)), (
        f"Expected probe_nll first for conservative, got {con_first}"
    )

    st = se.stats()
    assert st["speedup_x"] > 1.8, f"Expected >1.8x speedup, got {st}"
    assert st["early_exits"] >= 25


def test_zero_overhead_additive_shards_and_exact_reconstruction() -> None:
    """Additive shards must reconstruct exact full score with 0% overhead on survivors."""
    rng = random.Random(11)
    probes = [
        Probe(
            "shard_1",
            fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=10.0),
            cost_prior=10.0,
            shard_weight=0.25,
        ),
        Probe(
            "shard_2",
            fn=lambda c, _: ProbeOutput({"shard_2": c["s2"]}, cost=10.0),
            cost_prior=10.0,
            shard_weight=0.25,
            depends_on=("shard_1",),
        ),
        Probe(
            "shard_3",
            fn=lambda c, _: ProbeOutput({"shard_3": c["s3"]}, cost=20.0),
            cost_prior=20.0,
            shard_weight=0.50,
            depends_on=("shard_2",),
        ),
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
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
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
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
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


def test_dynamic_probe_registration_backfill_retire_and_blindspots() -> None:
    """Models can inspect surrogate_blindspots(), register a new probe mid-run, backfill it, and watch it win."""
    rng = random.Random(77)
    probes = [
        Probe(
            "weak_proxy", fn=lambda c, _: ProbeOutput({"weak_proxy": c["noise"]}, cost=2.0), cost_prior=2.0
        ),
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["score"]}, cost=50.0),
            cost_prior=50.0,
            is_target=True,
        ),
    ]
    se = SpecEval(probes, min_warmup=12, audit_rate=0.0, seed=1)

    history = []
    for i in range(18):
        latent = rng.uniform(0.0, 1.0)
        cand = {
            "id": f"c{i:02d}",
            "noise": rng.uniform(0.0, 1.0),
            "latent": latent,
            "score": 20.0 + 70.0 * latent + rng.gauss(0.0, 1.5),
        }
        history.append(cand)
        se.evaluate(cand, candidate_id=cand["id"])

    # Existing weak_proxy has blindspots (false passes & surprise winners)
    spots = se.surrogate_blindspots(top_k=5)
    assert len(spots) == 5
    assert spots[0]["abs_error"] > 10.0

    # Reflection model proposes a brand-new exogenous sharp metric and backfills it on history!
    new_probe = Probe(
        "model_proposed_signal",
        fn=lambda c, _: ProbeOutput({"model_proposed_signal": c["latent"]}, cost=1.5),
        cost_prior=1.5,
    )
    se.register_probe(new_probe, trial_budget=6)
    n_upd = se.backfill_probe(
        "model_proposed_signal", {c["id"]: c["latent"] for c in history}, in_sample=False
    )
    assert n_upd == len(history)

    # Leaderboard immediately ranks the model-proposed signal #1 with high LOO R^2!
    lb = se.probe_leaderboard()
    assert lb[0]["probe"] == "model_proposed_signal"
    assert lb[0]["loo_r2"] > 0.90

    # New evaluations immediately pick the model-proposed signal and start early-exiting duds!
    exits = 0
    for i in range(18, 40):
        latent = 0.95 if i % 5 == 0 else rng.uniform(0.0, 0.35)
        cand = {
            "id": f"c{i:02d}",
            "noise": rng.uniform(0.0, 1.0),
            "latent": latent,
            "score": 20.0 + 70.0 * latent + rng.gauss(0.0, 1.5),
        }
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
        Probe(
            "early_train", fn=lambda c, _: ProbeOutput({"early_train": c["early"]}, cost=5.0), cost_prior=5.0
        ),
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
        Probe(
            "shard_1",
            fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=10.0),
            cost_prior=10.0,
            shard_weight=0.5,
        ),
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
    # A. Zero early exits + costs falling below cost_prior:
    #    must book 0.0 saved on every full run and negative net saved_pct for aux-probe overhead.
    probes_a = [
        Probe("aux", fn=lambda c, _: ProbeOutput({"aux": c["x"]}, cost=2.0), cost_prior=2.0),
        Probe(
            "shard_1",
            fn=lambda c, _: ProbeOutput({"shard_1": c["s1"]}, cost=c["c1"]),
            cost_prior=200.0,
            shard_weight=0.5,
        ),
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
        Probe(
            "train",
            fn=lambda c, _: ProbeOutput({"train": c["fgt"]}, cost=c["t_cost"]),
            cost_prior=20.0,
            hard_min=-3.0,
        ),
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


def test_validation_and_invalid_candidates_do_not_inflate_savings(tmp_path: Path) -> None:
    """Syntax/contract failures must be tracked as invalid, not as early-exit speedup savings."""
    # A. Probe(is_validation=True): failing contract crashes must book 0 savings and speedup_x == 1.0
    probes_a = [
        Probe(
            "contract",
            fn=lambda c, _: ProbeOutput(
                {"contract": 1.0 if c["valid"] else 0.0}, cost=0.05 if not c["valid"] else 5.0
            ),
            cost_prior=5.0,
            hard_min=0.5,
            is_validation=True,
        ),
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["score"]}, cost=95.0),
            cost_prior=95.0,
            is_target=True,
            depends_on=("contract",),
        ),
    ]
    se_a = SpecEval(probes_a, min_warmup=99, audit_rate=0.0, seed=0)
    for i in range(6):
        r_ok = se_a.evaluate({"valid": True, "score": 55.0 + i}, candidate_id=f"ok_{i}")
        assert not r_ok.invalid and not r_ok.exited_early and r_ok.cost_saved == 0.0
    for i in range(5):
        r_bad = se_a.evaluate({"valid": False, "score": 0.0}, candidate_id=f"bad_{i}")
        assert r_bad.invalid and r_bad.hard_failed
        assert not r_bad.exited_early
        assert r_bad.cost_saved == 0.0
        assert abs(r_bad.full_cost_estimate - r_bad.total_cost) < 1e-9
        assert "INVALID" in se_a.format_asi(r_bad)

    st_a = se_a.stats()
    assert st_a["total_evaluated"] == 6
    assert st_a["full_evaluations"] == 6
    assert st_a["early_exits"] == 0
    assert st_a["conformal_exits"] == 0
    assert st_a["hard_gate_exits"] == 0
    assert st_a["invalid_candidates"] == 5
    assert abs(st_a["invalid_cost"] - 0.25) < 1e-6
    assert abs(st_a["speedup_x"] - 1.0) < 1e-9
    assert abs(st_a["cost_saved_pct"]) < 1e-9
    # Instant 0.05s invalid crashes must not drag down valid contract cost EMA (5.0s)
    assert abs(se_a.cost_estimates["contract"] - 5.0) < 1e-6

    # B. Mixed probe (AST crash -> invalid=True; slow-kernel timeout -> failed=True, invalid=False)
    def _mixed_contract(c: dict[str, object], _st: object) -> ProbeOutput:
        if c["kind"] == "ast_crash":
            return ProbeOutput(
                {"contract": 0.0}, cost=0.01, failed=True, invalid=True, fail_reason="Forbidden call"
            )
        if c["kind"] == "timeout":
            return ProbeOutput(
                {"contract": 0.0}, cost=15.0, failed=True, invalid=False, fail_reason="Too slow >12s"
            )
        return ProbeOutput({"contract": 1.0}, cost=5.0)

    probes_b = [
        Probe("contract", fn=_mixed_contract, cost_prior=5.0, hard_min=0.5),
        Probe(
            "s1",
            fn=lambda c, _: ProbeOutput({"s1": float(c["s1"])}, cost=20.0),
            cost_prior=20.0,
            shard_weight=0.5,
            depends_on=("contract",),
        ),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": float(c["s2"])}, cost=80.0),
            cost_prior=80.0,
            shard_weight=0.5,
            depends_on=("s1",),
        ),
    ]
    se_b = SpecEval(probes_b, min_warmup=6, audit_rate=0.0, alpha=0.10, score_bounds=(0.0, 100.0), seed=0)
    for i in range(6):
        base = 80.0 if i < 3 else 50.0
        se_b.evaluate({"kind": "ok", "s1": base, "s2": base}, candidate_id=f"w{i}")
    r_ast = se_b.evaluate({"kind": "ast_crash", "s1": 0.0, "s2": 0.0}, candidate_id="ast_1")
    r_to = se_b.evaluate({"kind": "timeout", "s1": 0.0, "s2": 0.0}, candidate_id="to_1")
    r_conf = se_b.evaluate({"kind": "ok", "s1": 20.0, "s2": 20.0}, candidate_id="dud_1")

    assert r_ast.invalid and not r_ast.exited_early and r_ast.cost_saved == 0.0
    assert not r_to.invalid and r_to.hard_failed and r_to.exited_early and r_to.cost_saved > 80.0
    assert not r_conf.invalid and not r_conf.hard_failed and r_conf.exited_early and r_conf.exit_stage == "s1"

    st_b = se_b.stats()
    assert st_b["total_evaluated"] == 8  # 6 warmup + 1 timeout + 1 conformal (AST excluded!)
    assert st_b["invalid_candidates"] == 1
    assert st_b["early_exits"] == 2
    assert st_b["conformal_exits"] == 1
    assert st_b["hard_gate_exits"] == 1

    # C. Lossless save/load resume preserves full stats (warmup + exits + invalid + audits)
    ledger = tmp_path / "mixed_ledger.jsonl"
    se_b.save(ledger)
    resumed = SpecEval.load(
        ledger, probes=probes_b, min_warmup=6, audit_rate=0.0, alpha=0.10, score_bounds=(0.0, 100.0), seed=0
    )
    st_res = resumed.stats()
    for key in (
        "total_evaluated",
        "full_evaluations",
        "early_exits",
        "conformal_exits",
        "hard_gate_exits",
        "invalid_candidates",
        "archive_records",
        "uncounted_archive_records",
        "total_cost",
        "estimated_full_cost",
        "speedup_x",
        "cost_saved_pct",
    ):
        assert st_res[key] == st_b[key], f"Mismatch on {key}: resumed={st_res[key]} vs live={st_b[key]}"

    # Warm-start load with include_in_stats=False keeps archive for conformal warmup without counting prior session in stats
    warm_only = SpecEval.load(
        ledger,
        probes=probes_b,
        include_in_stats=False,
        min_warmup=6,
        audit_rate=0.0,
        alpha=0.10,
        score_bounds=(0.0, 100.0),
        seed=0,
    )
    assert len(warm_only.records) == len(se_b.records)
    assert warm_only.stats()["total_evaluated"] == 0
    assert warm_only.stats()["archive_records"] == len(se_b.records)
    assert warm_only.stats()["uncounted_archive_records"] == len(se_b.records)


def test_gate_only_probe_enforces_hard_bounds_without_conformal_exit_or_pollution() -> None:
    """gate_only=True probes still enforce hard_min/hard_max yet never trigger conformal exits or enter X."""
    from speceval.replay import ReplayItem, replay_archive

    with pytest.raises(ValueError, match="gate_only"):
        Probe("bad", is_target=True, gate_only=True)
    with pytest.raises(ValueError, match="gate_only"):
        Probe("bad_shard", shard_weight=0.5, gate_only=True)

    probes = [
        Probe("early_gate", fn=lambda c, _: c["early"], cost_prior=50.0, hard_min=-12.0, gate_only=True),
        Probe("mid", fn=lambda c, _: c["mid"], cost_prior=60.0, depends_on=("early_gate",)),
        Probe(
            "fold_gate",
            fn=lambda c, _: c["fold"],
            cost_prior=100.0,
            depends_on=("mid",),
            hard_min=-0.05,
            gate_only=True,
        ),
        Probe("target", fn=lambda c, _: c["y"], cost_prior=10.0, depends_on=("fold_gate",), is_target=True),
    ]
    pol = AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="best_minus", margin=0.0),
        min_warmup=8,
        audit_rate=0.0,
        score_bounds=(-50.0, 80.0),
    )
    se = SpecEval(probes, policy=pol, seed=0)

    # Warmup: early_gate is tightly correlated on warmup seeds, while mid also predicts y well
    for i in range(8):
        v = float(i)
        se.evaluate({"early": v, "mid": v, "fold": -0.001, "y": 1.0 + v}, candidate_id=f"w{i}")

    # 1. Hard-bound catastrophe on early_gate STILL exits immediately
    r_cat = se.evaluate({"early": -20.0, "mid": 0.0, "fold": 0.0, "y": -5.0}, candidate_id="catastrophe")
    assert r_cat.exited_early and r_cat.hard_failed and r_cat.exit_stage == "early_gate"

    # 2. High-upside winner that dips on early_gate (-8.0 > -12.0) MUST NOT be killed at early_gate!
    r_win = se.evaluate({"early": -8.0, "mid": 8.5, "fold": -0.002, "y": 9.5}, candidate_id="winner_dip")
    assert not r_win.exited_early, f"Winner was falsely killed at {r_win.exit_stage}: {r_win.exit_reason}"
    assert r_win.score == pytest.approx(9.5)

    # 3. Genuine dud that is weak at mid IS killed at mid (without early_gate polluting X)
    r_dud = se.evaluate({"early": 5.0, "mid": -2.0, "fold": -0.001, "y": -1.0}, candidate_id="mid_dud")
    assert r_dud.exited_early and not r_dud.hard_failed and r_dud.exit_stage == "mid"

    # 4. probe_leaderboard marks gate_only cleanly & surrogate_blindspots excludes gate_only probes
    lb = {row["probe"]: row for row in se.probe_leaderboard()}
    assert lb["early_gate"]["gate_only"] is True
    assert lb["fold_gate"]["gate_only"] is True
    assert lb["mid"]["gate_only"] is False
    spots = se.surrogate_blindspots(top_k=3)
    assert spots and all("early_gate" not in s["observed_features"] for s in spots)

    # 5. replay_archive preserves gate_only=True
    items = [
        ReplayItem(
            f"r{i}",
            None,
            1.0 + i,
            {"early_gate": float(i), "mid": float(i), "fold_gate": -0.001, "target": 1.0 + i},
            {"early_gate": 50.0, "mid": 60.0, "fold_gate": 100.0, "target": 10.0},
        )
        for i in range(8)
    ] + [
        ReplayItem(
            "dip_winner",
            None,
            9.5,
            {"early_gate": -8.0, "mid": 8.5, "fold_gate": -0.001, "target": 9.5},
            {"early_gate": 50.0, "mid": 60.0, "fold_gate": 100.0, "target": 10.0},
        )
    ]
    rep = replay_archive(
        items,
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05, threshold=ThresholdSpec(mode="best_minus", margin=0.0), min_warmup=8, audit_rate=0.0
        ),
        top_k=1,
    )
    assert rep.top1_found


def test_context_switch_at_six_and_stats_speedup_ceiling() -> None:
    """Context surrogate activates at n_ctx=6 when R^2 beats global by >0.10, and stats() reports DAG ceiling."""
    from speceval.types import EvaluationRecord

    rng = random.Random(303)
    recs: list[EvaluationRecord] = []
    # 6 clean records in context "good" (R^2 ~ 0.99) + 10 inverted-slope records in "other" (global R^2 ~ 0)
    for i in range(6):
        x = float(i)
        recs.append(
            EvaluationRecord(f"g{i}", "good", {"m": x}, {"m": x}, {}, 2.0 + 1.5 * x + rng.gauss(0.0, 0.05))
        )
    for i in range(10):
        x = float(i % 6)
        recs.append(
            EvaluationRecord(f"o{i}", "other", {"m": x}, {"m": x}, {}, 10.0 - 1.5 * x + rng.gauss(0.0, 0.05))
        )

    pol = AdaptiveVOIPolicy(min_warmup=10)
    surr = pol._select_surrogate(["m"], recs, "good")
    assert surr.n_samples == 6
    assert surr.loo_r2 > 0.95

    # Ceiling diagnostic on staged training DAG (early_gate=55 -> mid=68 -> fold_gate=112 -> shard1=1.5 -> shard2=1.5 -> rest=3.1)
    staged_probes = [
        Probe("early", cost_prior=55.0, gate_only=True),
        Probe("mid", cost_prior=68.0, depends_on=("early",)),
        Probe("fold", cost_prior=112.0, depends_on=("mid",), gate_only=True),
        Probe("s1", cost_prior=1.5, shard_weight=0.25, depends_on=("fold",)),
        Probe("s2", cost_prior=1.5, shard_weight=0.25, depends_on=("s1",)),
        Probe("s3", cost_prior=3.1, shard_weight=0.50, depends_on=("s2",)),
    ]
    st_staged = SpecEval(staged_probes).stats()
    # Full = 241.1; earliest non-gate screening probe is mid (55 + 68 = 123) -> skippable = 118.1 / 241.1 = 48.98%, ceiling = 1.96x
    assert st_staged["skippable_cost_pct"] == pytest.approx(48.98, abs=0.1)
    assert st_staged["max_speedup_ceiling"] == pytest.approx(1.96, abs=0.02)

    # Pure shard cascade (16/16/32): earliest exit at 16 / 64 -> 75% skippable, 4.0x ceiling
    shard_probes = [
        Probe("s1", cost_prior=16.0, shard_weight=0.25),
        Probe("s2", cost_prior=16.0, shard_weight=0.25, depends_on=("s1",)),
        Probe("s3", cost_prior=32.0, shard_weight=0.50, depends_on=("s2",)),
    ]
    st_shards = SpecEval(shard_probes).stats()
    assert st_shards["skippable_cost_pct"] == pytest.approx(75.0, abs=0.1)
    assert st_shards["max_speedup_ceiling"] == pytest.approx(4.0, abs=0.02)


def test_small_sample_context_width_guard_and_fallback_diagnostics() -> None:
    """Small-n context surrogates must not widen conformal upper bounds over a healthy global surrogate,
    and stats() accurately reports conformal_min_n / in_small_sample_fallback."""
    from speceval.types import EvaluationRecord

    # 1. Global surrogate has n=36 (out of alpha=0.05 fallback) with solid R^2 and tight upper bound,
    #    while context "noisy_ctx" (n=6, inside fallback!) has >0.10 higher R^2 (steeper slope) yet
    #    a wider conformal upper margin from one positive outlier magnified by small-n fallback ->
    #    MUST stay on global_surr!
    recs: list[EvaluationRecord] = []
    for i in range(30):
        x = float(i % 10)  # 0..9
        y = 10.0 + 0.6 * x + (1.2 if i % 2 == 0 else -1.2)
        recs.append(EvaluationRecord(f"b{i}", "base", {"m": x}, {"m": x}, {}, y))
    # 6 context points with steeper slope + lower intercept (so global residuals stay mostly <= 1.2)
    # and one positive outlier (+2.6) that small-n fallback (n=6 < 19) magnifies past global's q_0.95
    ctx_errs = [0.0, -0.2, 0.2, -0.2, 0.2, 2.6]
    for i, err in enumerate(ctx_errs):
        x = float(i) * 1.8  # 0..9
        y = 4.0 + 1.8 * (x - 4.5) + err
        recs.append(EvaluationRecord(f"n{i}", "noisy_ctx", {"m": x}, {"m": x}, {}, y))

    pol = AdaptiveVOIPolicy(alpha=0.05, min_warmup=10)
    g_surr = pol._fit_surrogate(["m"], recs)
    c_surr = pol._fit_surrogate(["m"], [r for r in recs if r.context == "noisy_ctx"])
    assert c_surr.in_small_sample_fallback(0.05)
    assert not g_surr.in_small_sample_fallback(0.05)
    assert g_surr.loo_r2 >= pol.min_surrogate_r2
    assert c_surr.loo_r2 > g_surr.loo_r2 + 0.10
    assert c_surr.typical_upper_margin(0.05) > g_surr.typical_upper_margin(0.05)
    chosen = pol._select_surrogate(["m"], recs, "noisy_ctx")
    assert chosen.n_samples == g_surr.n_samples, (
        "Should stay on tighter global surrogate instead of widening bounds"
    )

    # 2. stats() small-sample fallback diagnostic tracks exact 1/alpha - 1 boundary
    probes = [
        Probe("p", fn=lambda c, _: c["x"], cost_prior=1.0),
        Probe("t", fn=lambda c, _: c["y"], cost_prior=10.0, is_target=True),
    ]
    se = SpecEval(probes, policy=AdaptiveVOIPolicy(alpha=0.10, min_warmup=10, audit_rate=0.0), seed=0)
    assert se.stats()["conformal_min_n"] == 9
    assert se.stats()["in_small_sample_fallback"] is True
    for i in range(8):
        se.evaluate({"x": float(i), "y": float(i)}, candidate_id=f"c{i}")
    assert se.stats()["labeled_records"] == 8
    assert se.stats()["in_small_sample_fallback"] is True
    se.evaluate({"x": 8.0, "y": 8.0}, candidate_id="c8")
    assert se.stats()["labeled_records"] == 9
    assert se.stats()["in_small_sample_fallback"] is False


def test_in_sample_backfill_blocks_overfit_dynamic_probe_until_oos_calibrated(tmp_path) -> None:
    """Default backfill_probe(in_sample=True) prevents LLM-synthesized blindspot probes from
    poisoning conformal calibration or killing winners via post-selection overfitting."""
    rng = random.Random(2026)
    probes = [
        Probe("weak_proxy", fn=lambda c, _: ProbeOutput({"weak_proxy": c["weak"]}, cost=1.0), cost_prior=1.0),
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["score"]}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
    ]
    se = SpecEval(
        probes,
        alpha=0.10,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=10,
        audit_rate=0.0,
        score_bounds=(0.0, 100.0),
        seed=0,
    )

    # 12 warmup candidates where weak_proxy is uninformative
    hist = []
    for i in range(12):
        cand = {
            "id": f"h{i:02d}",
            "weak": rng.uniform(0.0, 1.0),
            "score": 55.0 + 0.5 * i,
            "overfit": 0.0,
        }
        # Simulate an LLM-synthesized dynamic probe that memorizes historical scores perfectly in-sample
        # yet outputs a terrible low score on out-of-sample winners!
        cand["overfit"] = cand["score"]
        hist.append(cand)
        se.evaluate(cand, candidate_id=cand["id"])

    se.register_probe(
        Probe(
            "dyn_overfit",
            fn=lambda c, _: ProbeOutput({"dyn_overfit": c["overfit"]}, cost=0.1),
            cost_prior=0.1,
        ),
        trial_budget=8,
    )
    se.backfill_probe("dyn_overfit", {c["id"]: c["overfit"] for c in hist})  # default in_sample=True

    # Leaderboard must report honest out-of-sample n_labeled=0 / loo_r2=0.0 alongside in_sample preview
    lb = {row["probe"]: row for row in se.probe_leaderboard()}
    assert lb["dyn_overfit"]["n_labeled"] == 0
    assert lb["dyn_overfit"]["loo_r2"] == 0.0
    assert lb["dyn_overfit"]["n_in_sample"] == 12
    assert lb["dyn_overfit"]["in_sample_r2"] > 0.95
    assert lb["dyn_overfit"]["trials_remaining"] == 8

    # Out-of-sample #1 winner where overfit dynamic probe predicts disaster (overfit=10.0, true=72.0):
    # MUST NOT be falsely early-exited!
    winner = {"id": "pg_c40_winner", "weak": 0.5, "overfit": 10.0, "score": 72.0}
    r_win = se.evaluate(winner, candidate_id=winner["id"])
    assert not r_win.exited_early, f"Overfit backfilled probe falsely killed winner: {r_win.exit_reason}"
    assert r_win.score == pytest.approx(72.0)

    # Save/load must preserve in_sample_probes tags across resume
    ledger = tmp_path / "in_sample_ledger.jsonl"
    se.save(ledger)
    resumed = SpecEval.load(ledger, probes=list(se.probes.values()), min_warmup=10, audit_rate=0.0, seed=0)
    assert all("dyn_overfit" in r.in_sample_probes for r in resumed.records[:12])
    assert "dyn_overfit" not in resumed.records[12].in_sample_probes

    # Conversely, a genuinely predictive dynamic probe (in_sample=True backfill) earns real OOS calibration
    # after trial_budget=8 fresh labeled runs and then starts early-exiting duds cleanly!
    se.register_probe(
        Probe("dyn_true", fn=lambda c, _: ProbeOutput({"dyn_true": c["true_sig"]}, cost=0.1), cost_prior=0.1),
        trial_budget=8,
    )
    se.backfill_probe("dyn_true", {c["id"]: c["score"] for c in hist})
    for i in range(8):
        val = 52.0 + 2.0 * i
        r = se.evaluate(
            {"weak": rng.uniform(0.0, 1.0), "overfit": rng.uniform(0.0, 80.0), "true_sig": val, "score": val},
            candidate_id=f"oos_{i}",
        )
        assert not r.exited_early
    r_dud = se.evaluate(
        {"weak": 0.5, "overfit": 60.0, "true_sig": 20.0, "score": 20.0},
        candidate_id="oos_dud",
    )
    assert r_dud.exited_early and r_dud.exit_stage == "dyn_true"


def test_direct_shard_requires_min_surrogate_r2_unless_deterministically_impossible() -> None:
    """An uninformative additive shard (LOO R^2 < min_surrogate_r2) must not bypass min_surrogate_r2
    unless deterministic score_bounds prove reaching tau is mathematically impossible."""
    rng = random.Random(77)
    probes = [
        Probe(
            "s1", fn=lambda c, _: ProbeOutput({"s1": c["s1"]}, cost=1.0), cost_prior=1.0, shard_weight=0.25
        ),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": c["s2"]}, cost=10.0),
            cost_prior=10.0,
            shard_weight=0.75,
            depends_on=("s1",),
        ),
    ]
    pol = AdaptiveVOIPolicy(
        alpha=0.10,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=12,
        audit_rate=0.0,
        min_surrogate_r2=0.15,
        score_bounds=(0.0, 100.0),
    )
    se = SpecEval(probes, policy=pol, seed=0)

    # Warmup: s1 has narrow range (60..64) while s2 varies widely (45..78) -> s1 LOO R^2 < 0.05
    for i in range(14):
        s1 = rng.uniform(60.0, 64.0)
        s2 = rng.uniform(45.0, 78.0)
        se.evaluate({"s1": s1, "s2": s2}, candidate_id=f"w{i:02d}")

    # 1. Low s1=40.0 still has deterministic upper bound 0.25*40 + 0.75*100 = 85.0 >> tau (~69).
    #    Because s1 has LOO R^2 < 0.15, it must NOT trigger a conformal early exit!
    r_ok = se.evaluate({"s1": 40.0, "s2": 80.0}, candidate_id="low_s1_strong_s2")
    assert not r_ok.exited_early, f"R^2~0 shard bypassed min_surrogate_r2: {r_ok.exit_reason}"

    # 2. If s1 has weight 0.50 and scores 0.0 when tau > 50.0, deterministic max is 50.0 < tau -> MUST exit!
    probes_det = [
        Probe(
            "s1", fn=lambda c, _: ProbeOutput({"s1": c["s1"]}, cost=1.0), cost_prior=1.0, shard_weight=0.50
        ),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": c["s2"]}, cost=10.0),
            cost_prior=10.0,
            shard_weight=0.50,
            depends_on=("s1",),
        ),
    ]
    pol_det = AdaptiveVOIPolicy(
        alpha=0.10,
        threshold=ThresholdSpec(mode="fixed", value=60.0),
        min_warmup=8,
        audit_rate=0.50,  # deterministic impossibility should not waste audits either
        min_surrogate_r2=0.90,
        score_bounds=(0.0, 100.0),
    )
    se_det = SpecEval(probes_det, policy=pol_det, seed=0)
    for i in range(8):
        se_det.evaluate({"s1": 70.0 + (i % 3), "s2": 70.0 - (i % 3)}, candidate_id=f"d{i}")
    r_imp = se_det.evaluate({"s1": 0.0, "s2": 100.0}, candidate_id="impossible")
    assert r_imp.exited_early and r_imp.exit_stage == "s1" and not r_imp.audited


def test_score_bounds_propagates_to_policy_and_invalidates_out_of_bounds_sentinel() -> None:
    """SpecEval(..., policy=pol, score_bounds=(0,100)) propagates bounds, rejects out-of-bounds
    crash sentinels (like -999.0) as invalid with target_score=None, and keeps them out of surrogates."""
    probes = [
        Probe("s1", cost_prior=1.0, shard_weight=0.5),
        Probe("s2", cost_prior=5.0, shard_weight=0.5, depends_on=("s1",)),
    ]
    pol = AdaptiveVOIPolicy(min_warmup=6, audit_rate=0.0)  # intentionally omits score_bounds
    se = SpecEval(probes, policy=pol, score_bounds=(0.0, 100.0), seed=0)
    assert se.score_bounds == (0.0, 100.0)
    assert pol.score_bounds == (0.0, 100.0)

    # 1. Out-of-bounds crash sentinel (-999.0) on final shard triggers RuntimeWarning + invalid=True, score=None
    sess = se.start("c_sentinel")
    se.record_probe(sess, "s1", 64.0, cost=1.0)
    with pytest.warns(RuntimeWarning, match="outside configured score_bounds"):
        se.record_probe(sess, "s2", -999.0, cost=0.1)
    res_oob = se.finish(sess)
    assert res_oob.invalid is True
    assert res_oob.score is None
    assert res_oob.exited_early is False
    assert res_oob.cost_saved == 0.0

    # 2. Explicit ProbeOutput(invalid=True) on final shard ALSO produces score=None (never a fake target_score!)
    sess2 = se.start("c_explicit_inv")
    se.record_probe(sess2, "s1", 64.0, cost=1.0)
    se.record_probe(sess2, "s2", ProbeOutput({"s2": 0.0}, cost=0.1, invalid=True, fail_reason="KeyError"))
    res_inv = se.finish(sess2)
    assert res_inv.invalid is True
    assert res_inv.score is None
    assert res_inv.cost_saved == 0.0

    st = se.stats()
    assert st["invalid_candidates"] == 2
    assert st["labeled_records"] == 0
    assert st["total_evaluated"] == 0


def test_in_context_mahalanobis_ood_guard_saves_known_context_breakthrough() -> None:
    """Extreme OOD breakthroughs (|z| > 4) inside an already-known context must survive early-exit
    on indirect proxies even at large n where 1/n leverage shrinks."""
    rng = random.Random(606)
    probes = [
        Probe("proxy", fn=lambda c, _: ProbeOutput({"proxy": c["x"]}, cost=1.0), cost_prior=1.0),
        Probe(
            "full", fn=lambda c, _: ProbeOutput({"full": c["y"]}, cost=40.0), cost_prior=40.0, is_target=True
        ),
    ]
    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=15,
            audit_rate=0.0,
            score_bounds=(0.0, 100.0),
        ),
        seed=0,
    )
    for i in range(60):
        x = rng.gauss(0.0, 1.0)
        y = max(0.0, min(100.0, 50.0 + 10.0 * x + rng.gauss(0.0, 2.5)))
        se.evaluate({"x": x, "y": y}, candidate_id=f"c{i:02d}", context="known")

    # Breakthrough inside the SAME known context with extreme x=-4.8 yet true score 97.0
    r_ood = se.evaluate({"x": -4.8, "y": 97.0}, candidate_id="ood_known", context="known")
    assert not r_ood.exited_early, f"In-context OOD breakthrough was killed: {r_ood.exit_reason}"
    assert r_ood.score == pytest.approx(97.0)


def test_concave_net_ev_skips_near_zero_cost_distractors_and_empty_probe_values() -> None:
    """Near-zero-cost noise probes must not hijack probe ordering, and empty ProbeOutput.values stays safe."""
    rng = random.Random(707)
    probes = [
        Probe(
            "junk_tiny", fn=lambda c, _: ProbeOutput({"junk_tiny": c["junk"]}, cost=0.001), cost_prior=0.001
        ),
        Probe("real_sig", fn=lambda c, _: ProbeOutput({"real_sig": c["x"]}, cost=2.0), cost_prior=2.0),
        Probe(
            "full", fn=lambda c, _: ProbeOutput({"full": c["y"]}, cost=50.0), cost_prior=50.0, is_target=True
        ),
    ]
    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=14,
            audit_rate=0.0,
            score_bounds=(0.0, 100.0),
        ),
        seed=1,
    )
    results = []
    for i in range(55):
        x = rng.uniform(0.0, 1.0)
        y = max(0.0, min(100.0, 20.0 + 70.0 * x + rng.gauss(0.0, 3.0)))
        results.append(se.evaluate({"junk": rng.gauss(0.0, 1.0), "x": x, "y": y}, candidate_id=f"d{i:02d}"))

    # Post-warmup: real_sig must be chosen first overwhelmingly over junk_tiny despite 2000x higher cost
    post_first = [r.probe_order[0] for r in results[20:]]
    assert post_first.count("real_sig") >= int(0.85 * len(post_first)), (
        f"junk_tiny hijacked order: {post_first}"
    )
    assert se.stats()["speedup_x"] > 1.7

    # Empty ProbeOutput.values on an invalid probe cleanly records NaN without raising StopIteration
    sess = se.start("empty_out")
    se.record_probe(sess, "real_sig", ProbeOutput({}, cost=0.1, invalid=True, fail_reason="empty"))
    res_emp = se.finish(sess)
    assert res_emp.invalid is True and res_emp.score is None


def test_multistage_alpha_spending_controls_deep_cascade_fnr() -> None:
    """Deep 6-stage sequential cascade with stage_alpha_power > 0 preserves Top-1 and tight FNR
    while achieving strong speedup."""
    rng = random.Random(2027)
    costs = [1.5, 3.0, 6.0, 12.0, 24.0, 50.0]
    probes = [
        Probe(
            f"st{k}",
            fn=(lambda c, _, kk=f"st{k}": ProbeOutput({kk: c[kk]}, cost=c[f"c{kk}"])),
            cost_prior=costs[k],
            depends_on=(f"st{k - 1}",) if k > 0 else (),
        )
        for k in range(5)
    ]
    probes.append(
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=costs[5]),
            cost_prior=costs[5],
            depends_on=("st4",),
            is_target=True,
        )
    )
    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=14,
            audit_rate=0.05,
            stage_alpha_power=0.25,
        ),
        seed=3,
    )
    items = []
    for i in range(75):
        q = rng.gauss(50.0, 12.0)
        cand: dict[str, float] = {}
        for k in range(5):
            cand[f"st{k}"] = q + rng.gauss(0.0, 5.5 - 0.9 * k)
            cand[f"cst{k}"] = costs[k]
        cand["y"] = q + rng.gauss(0.0, 1.2)
        items.append((f"m{i:02d}", cand))

    results = [se.evaluate(cand, candidate_id=cid) for cid, cand in items]
    best_true_cid = max(items, key=lambda x: x[1]["y"])[0]
    best_res = next(r for r in results if r.candidate_id == best_true_cid)
    assert not best_res.exited_early, "Deep cascade alpha-spending falsely exited the Top-1 winner"
    assert se.stats()["speedup_x"] > 1.8


def test_default_passive_nexcp_protects_ood_without_stationary_online_resets() -> None:
    """By default, AdaptiveVOIPolicy relies on passive NexCP (online_drift_adaptation=False),
    protecting OOD breakthroughs and unseen contexts without spurious online CUSUM resets."""
    rng = random.Random(5053)
    probes = [
        Probe("p0", fn=lambda c, _: ProbeOutput({"p0": c["p0"]}, cost=1.0), cost_prior=1.0),
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": c["y"]}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
    ]
    pol = AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=16,
        audit_rate=0.0,
        ood_z_thresh=3.5,
    )
    se = SpecEval(probes, policy=pol, seed=1)
    for i in range(18):
        x = rng.gauss(0.0, 1.0)
        se.evaluate(
            {"p0": x, "y": 50.0 + 10.0 * x + rng.gauss(0.0, 1.0)}, candidate_id=f"in_{i}", context="ctx_a"
        )

    r_ood = se.evaluate({"p0": -12.0, "y": 300.0}, candidate_id="ood_spike", context="ctx_a")
    r_ctx = se.evaluate({"p0": -3.0, "y": 250.0}, candidate_id="new_ctx_spike", context="ctx_unseen")
    assert not r_ood.exited_early
    assert not r_ctx.exited_early
    assert pol._forced_reset_cid is None
    assert pol._aci_alpha == 0.05


def test_persistent_and_subset_caches_preserve_exact_parity() -> None:
    """Exact usable-subset and subset-fit caches must match uncached decisions bit for bit."""
    from speceval.replay import ReplayItem, replay_archive

    rng = random.Random(5055)
    probes = [
        Probe("good", cost_prior=1.0),
        Probe("junk1", cost_prior=0.5),
        Probe("junk2", cost_prior=0.5),
        Probe("target", cost_prior=20.0, is_target=True),
    ]
    items = []
    for i in range(48):
        g = rng.gauss(0.0, 1.0)
        y = 50.0 + 14.0 * g + rng.gauss(0.0, 2.0)
        items.append(
            ReplayItem(
                f"c{i:02d}",
                "ctx_a" if i % 2 == 0 else "ctx_b",
                y,
                {"good": g, "junk1": rng.gauss(0, 1), "junk2": rng.gauss(0, 1), "target": y},
                {"good": 1.0, "junk1": 0.5, "junk2": 0.5, "target": 20.0},
            )
        )

    pol_cached = AdaptiveVOIPolicy(alpha=0.05, threshold=ThresholdSpec(mode="top_k", top_k=4), min_warmup=12)

    class UncachedPolicy(AdaptiveVOIPolicy):
        def decide(self, *args, **kwargs):  # type: ignore[override]
            self._persist_cache.clear()
            self._subset_fit_cache.clear()
            return super().decide(*args, **kwargs)

    pol_uncached = UncachedPolicy(alpha=0.05, threshold=ThresholdSpec(mode="top_k", top_k=4), min_warmup=12)
    rep_c = replay_archive(items, probes, policy=pol_cached, top_k=4, seed=5055)
    rep_u = replay_archive(items, probes, policy=pol_uncached, top_k=4, seed=5055)
    assert rep_c.early_exits == rep_u.early_exits
    assert abs(rep_c.cost_saved_pct - rep_u.cost_saved_pct) < 1e-12
    assert rep_c.top1_found == rep_u.top1_found
    assert rep_c.topk_recall == rep_u.topk_recall
    assert len(pol_cached._persist_cache) > 0
    assert len(pol_cached._subset_fit_cache) > 0


def test_expected_value_exit_mode_prunes_low_upside_clones_and_weighs_remaining_cost() -> None:
    """Cost-aware expected_value mode must prune low-EI clones early while keeping high-upside winners."""
    probes = [
        Probe(
            "s1", fn=lambda c, _: ProbeOutput({"s1": c["s1"]}, cost=1.0), cost_prior=1.0, shard_weight=0.10
        ),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": c["s2"]}, cost=2.0),
            cost_prior=2.0,
            shard_weight=0.20,
            depends_on=("s1",),
        ),
        Probe(
            "s3",
            fn=lambda c, _: ProbeOutput({"s3": c["s3"]}, cost=7.0),
            cost_prior=7.0,
            shard_weight=0.70,
            depends_on=("s2",),
        ),
    ]

    def _run(exit_mode: str):
        pol = AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=4),
            min_warmup=14,
            audit_rate=0.0,
            exit_mode=exit_mode,  # type: ignore[arg-type]
            ev_ratio=0.35,
            score_bounds=(0.0, 100.0),
        )
        se = SpecEval(probes, policy=pol, score_bounds=(0.0, 100.0), seed=7)
        # 14 warmup candidates spanning 30..75
        r2 = random.Random(99)
        for i in range(14):
            base = 30.0 + 3.5 * i
            se.evaluate(
                {"s1": base + r2.gauss(0, 3.5), "s2": base + r2.gauss(0, 2.5), "s3": base + r2.gauss(0, 1.5)},
                candidate_id=f"w{i:02d}",
            )
        # 20 near-frontier candidates clustered slightly below top-4 (~64..68 vs top-4 ~68) + 2 clear breakthroughs (~82)
        cands = []
        for i in range(20):
            base = 60.0 + (i % 4) * 1.5
            cands.append((f"cl_{i:02d}", {"s1": base, "s2": base, "s3": base}))
        cands.insert(8, ("win_0", {"s1": 84.0, "s2": 83.0, "s3": 82.0}))
        cands.insert(17, ("win_1", {"s1": 86.0, "s2": 85.0, "s3": 85.0}))
        outs = {cid: se.evaluate(c, candidate_id=cid) for cid, c in cands}
        return se.stats(), outs

    st_conf, out_conf = _run("conformal")
    st_ev, out_ev = _run("expected_value")
    # Both recover both true breakthroughs
    assert not out_conf["win_0"].exited_early and not out_conf["win_1"].exited_early
    assert not out_ev["win_0"].exited_early and not out_ev["win_1"].exited_early
    # Expected-value mode prunes strictly more low-upside near-threshold clones than strict conformal
    assert st_ev["early_exits"] > st_conf["early_exits"]
    assert st_ev["speedup_x"] > st_conf["speedup_x"]
    assert any("expected-value early-exit" in r.exit_reason for r in out_ev.values() if r.exited_early)


def test_diversity_stats_and_asi_detect_proposal_clustering() -> None:
    """diversity_stats() and format_asi() must flag tight zero-gain clustering and stay quiet on diverse progress."""
    from speceval import EvaluationRecord

    probes = [
        Probe("s1", fn=lambda c, _: ProbeOutput({"s1": c["x"]}, cost=1.0), cost_prior=1.0, shard_weight=0.5),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": c["y"]}, cost=1.0),
            cost_prior=1.0,
            shard_weight=0.5,
            depends_on=("s1",),
        ),
    ]
    se = SpecEval(
        probes,
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=8,
        audit_rate=0.0,
        seed=1,
    )
    # Warmup spanning 20..80 (wide std ~ 20)
    for i in range(8):
        v = 20.0 + 8.5 * i
        se.add_record(
            EvaluationRecord(
                candidate_id=f"g0_{i}",
                context="default",
                features={"s1": v, "s2": v},
                probe_scalars={"s1": v, "s2": v},
                probe_costs={"s1": 1.0, "s2": 1.0},
                target_score=v,
                full_cost_estimate=2.0,
            ),
            include_in_stats=False,
        )
    # Feed 10 tightly clustered near-clone candidates (77.0..78.5, none beating warmup max 79.5)
    last_res = None
    for i in range(10):
        v = 77.0 + 0.15 * i
        last_res = se.evaluate({"x": v, "y": v}, candidate_id=f"clone_{i}")
    assert last_res is not None
    div = se.diversity_stats()
    assert div["clustering_detected"] is True
    assert div["recent_spread_ratio"] is not None and div["recent_spread_ratio"] < 0.25
    assert "Diversity Alert:" in se.format_asi(last_res)

    # A genuine frontier breakthrough clears the clustering alert immediately
    win = se.evaluate({"x": 92.0, "y": 92.0}, candidate_id="breakthrough")
    assert se.diversity_stats()["clustering_detected"] is False
    assert "Diversity Alert:" not in se.format_asi(win)


def test_diversity_stats_ignores_weak_gen0_seed_outliers() -> None:
    """Healthy evolved diversity in a competitive band must not false-trigger clustering due to weak Gen-0 seeds."""
    from speceval import EvaluationRecord

    probes = [
        Probe("s1", fn=lambda c, _: ProbeOutput({"s1": c["x"]}, cost=1.0), cost_prior=1.0, shard_weight=0.5),
        Probe(
            "s2",
            fn=lambda c, _: ProbeOutput({"s2": c["y"]}, cost=1.0),
            cost_prior=1.0,
            shard_weight=0.5,
            depends_on=("s1",),
        ),
    ]
    se = SpecEval(probes, policy=AdaptiveVOIPolicy(min_warmup=12, alpha=0.05), seed=2)
    # Gen-0 includes weak naive baselines (18..36) alongside strong seeds (65..67)
    for idx, v in enumerate([18.0, 18.0, 36.0, 52.0, 54.0, 58.0, 60.0, 65.4, 65.7, 65.9, 66.6, 66.0]):
        se.add_record(
            EvaluationRecord(
                candidate_id=f"g0_{idx}",
                context="cvrp",
                features={"s1": v, "s2": v},
                probe_scalars={"s1": v, "s2": v},
                probe_costs={"s1": 1.0, "s2": 1.0},
                target_score=v,
                full_cost_estimate=2.0,
            ),
            include_in_stats=False,
        )
    # 16 diverse evolved candidates in [60..67] (rec_sd ~ 2.2, all_sd ~ 14 -> spread_ratio ~ 0.16, live_spread_ratio ~ 0.95)
    vals = [67.4, 66.5, 61.0, 67.3, 66.8, 63.0, 67.1, 64.0, 66.7, 62.5, 66.9, 65.0, 67.2, 62.0, 66.6, 63.5]
    for i, v in enumerate(vals):
        se.evaluate({"x": v, "y": v}, candidate_id=f"ev_{i}")
    div = se.diversity_stats()
    assert div["clustering_detected"] is False
    assert div["live_spread_ratio"] is not None and div["live_spread_ratio"] > 0.6

    # If live proposals THEN genuinely collapse into tight tweaks (<0.45 of live_sd), clustering DOES trigger
    for i in range(12):
        v = 66.80 + 0.05 * (i % 3)
        se.evaluate({"x": v, "y": v}, candidate_id=f"stalled_{i}")
    assert se.diversity_stats()["clustering_detected"] is True
