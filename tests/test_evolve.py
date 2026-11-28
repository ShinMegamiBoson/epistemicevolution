"""Tests for SpecEvolve: built-in MAP-Elites + anti-clustering evolution loop."""

from __future__ import annotations

import math
import random

from speceval import (
    AdaptiveVOIPolicy,
    Candidate,
    Probe,
    ProbeOutput,
    ProposalContext,
    SpecEval,
    SpecEvolve,
    ThresholdSpec,
)


def _deceptive_probes() -> list[Probe]:
    """Two-basin deceptive problem:
    - Local trap around x=0.20, y=0.20 (peaks at 68.0)
    - True global peak around x=0.85, y=0.82 (peaks at 96.0)
    - Cheap proxy correlates strongly with true score (cost=1.0 vs full cost=25.0).
    """

    def true_score(p: dict[str, float]) -> float:
        x, y = p["x"], p["y"]
        trap = 68.0 * math.exp(-((x - 0.20) ** 2 + (y - 0.20) ** 2) / 0.045)
        peak = 96.0 * math.exp(-((x - 0.85) ** 2 + (y - 0.82) ** 2) / 0.028)
        return max(5.0, min(100.0, max(trap, peak)))

    def cheap_proxy(p: dict[str, float], _state) -> ProbeOutput:
        sc = true_score(p)
        # Small deterministic pseudo-noise from coordinates
        jitter = 2.0 * math.sin(47.0 * p["x"] + 31.0 * p["y"])
        return ProbeOutput({"proxy": max(0.0, min(100.0, sc + jitter))}, cost=1.0)

    def full_eval(p: dict[str, float], _state) -> ProbeOutput:
        return ProbeOutput({"full_eval": true_score(p)}, cost=25.0)

    return [
        Probe("proxy", fn=cheap_proxy, cost_prior=1.0),
        Probe("full_eval", fn=full_eval, cost_prior=25.0, is_target=True),
    ]


def test_specevolve_escapes_local_trap_and_achieves_high_speedup() -> None:
    rng = random.Random(7)
    probes = _deceptive_probes()
    seeds = [
        Candidate(
            payload={"x": round(0.15 + 0.03 * i, 3), "y": round(0.15 + 0.02 * i, 3)},
            context="basin_a",
            hypothesis=f"seed_{i}",
        )
        for i in range(6)
    ]

    def niche_fn(cand: Candidate, _res) -> str:
        x, y = cand.payload["x"], cand.payload["y"]
        return f"q{int(x >= 0.5)}{int(y >= 0.5)}"

    def propose(ctx: ProposalContext) -> Candidate:
        if ctx.role == "explore":
            assert ctx.hide_champion is True
            assert ctx.parents == ()
            x, y = round(rng.uniform(0.0, 1.0), 3), round(rng.uniform(0.0, 1.0), 3)
            return Candidate(
                {"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}", hypothesis="explore"
            )
        if ctx.role == "crossover" and len(ctx.parents) >= 2:
            p1, p2 = ctx.parents[0].candidate.payload, ctx.parents[1].candidate.payload
            x = round(min(1.0, max(0.0, 0.5 * (p1["x"] + p2["x"]) + rng.gauss(0.0, 0.06))), 3)
            y = round(min(1.0, max(0.0, 0.5 * (p1["y"] + p2["y"]) + rng.gauss(0.0, 0.06))), 3)
            return Candidate({"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}", hypothesis="xover")
        base = ctx.parents[0].candidate.payload if ctx.parents else {"x": 0.2, "y": 0.2}
        step = 0.05 if ctx.role == "exploit" else 0.14
        x = round(min(1.0, max(0.0, base["x"] + rng.gauss(0.0, step))), 3)
        y = round(min(1.0, max(0.0, base["y"] + rng.gauss(0.0, step))), 3)
        return Candidate({"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}", hypothesis=ctx.role)

    evo = SpecEvolve(
        probes,
        seeds=seeds,
        batch_size=4,
        niche_fn=niche_fn,
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=10,
        audit_rate=0.05,
        score_bounds=(0.0, 100.0),
        seed=7,
    )
    out = evo.run(propose, generations=18)

    assert out.best_result is not None and out.best_result.score is not None
    # Escapes the 68.0 local trap and climbs the 96.0 global peak
    assert out.best_result.score > 88.0, f"expected global peak >88, got {out.best_result.score}"
    # SpecEval prunes failed diverse swings cheaply
    assert out.eval_stats["early_exits"] >= 10
    assert out.eval_stats["speedup_x"] > 1.35
    # Multiple niches populated in MAP-Elites archive
    assert len(out.elites) >= 3
    assert out.role_counts.get("explore", 0) >= 10


def test_specevolve_anticlustering_escalation_and_prompt_hiding() -> None:
    probes = [
        Probe("cheap", fn=lambda c, _: ProbeOutput({"cheap": float(c["v"])}, cost=1.0), cost_prior=1.0),
        Probe(
            "target",
            fn=lambda c, _: ProbeOutput({"target": float(c["v"])}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
    ]
    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(alpha=0.05, min_warmup=10, exit_mode="conformal"),
        seed=1,
    )
    # Wide initial spread (10..80), then 12 tightly clustered stagnant proposals around 78.0..78.5
    evo = SpecEvolve(se, batch_size=4, explore_fraction=0.25, clustered_explore_fraction=0.75, seed=1)
    wide_seeds = [Candidate({"v": 10.0 + 10.0 * i}, candidate_id=f"w{i}") for i in range(8)]
    evo.seed(wide_seeds)

    for j in range(12):
        val = 78.0 + 0.04 * (j % 4)
        cand = Candidate({"v": val}, candidate_id=f"c{j}", hypothesis="tiny tweak")
        res = se.evaluate(cand.payload, candidate_id=cand.candidate_id)
        evo.tell(cand, res, role="exploit", generation=1)

    batch = evo.ask(batch_size=4)
    assert evo.clustering_triggers >= 1
    explore_slots = [c for c in batch if c.role == "explore"]
    # Escalated from 1/4 (25%) to 3/4 (75%) explore slots!
    assert len(explore_slots) == 3
    for ctx in explore_slots:
        assert ctx.hide_champion is True
        assert ctx.parents == ()
        prompt = ctx.to_prompt_context()
        assert "DIVERSITY ALERT" in prompt
        assert "Champion payload intentionally hidden" in prompt


def test_specevolve_clone_rejection_parallel_and_ask_tell_budget() -> None:
    probes = [
        Probe("p", fn=lambda c, _: ProbeOutput({"p": float(len(c))}, cost=1.0), cost_prior=1.0),
        Probe(
            "t", fn=lambda c, _: ProbeOutput({"t": float(len(c))}, cost=10.0), cost_prior=10.0, is_target=True
        ),
    ]
    evo = SpecEvolve(probes, batch_size=4, max_clone_retries=2, min_warmup=6, seed=3)
    evo.seed([Candidate("alpha"), Candidate("beta_long")])

    calls = {"n": 0}

    def noisy_proposer(ctx: ProposalContext) -> Candidate:
        calls["n"] += 1
        # Slot 0 always repeats "alpha" (must be rejected & skipped at zero eval cost!)
        if ctx.slot == 0 and "CLONE REJECTED" not in "\n".join(ctx.recent_asi):
            return Candidate("alpha")
        if ctx.slot == 0:
            return Candidate("alpha")  # keeps cloning -> skipped after retries
        return Candidate(f"cand_g{ctx.generation}_s{ctx.slot}_n{calls['n']}")

    res = evo.run(noisy_proposer, generations=3, cost_budget=60.0, max_workers=2)
    assert res.clone_skips >= 1
    assert res.stopped_reason in ("cost_budget_reached", "completed_generations")
    # Budget enforcement stops promptly once total_cost reaches budget
    assert res.total_cost <= 75.0

    # Verify sans-I/O ask()/tell() flow directly
    sans = SpecEvolve(probes, batch_size=2, seed=4)
    sans.seed([Candidate("one"), Candidate("three")])
    ctxs = sans.ask()
    assert len(ctxs) == 2
    for ctx in ctxs:
        c = Candidate(f"remote_{ctx.generation}_{ctx.slot}")
        r = sans.evaluator.evaluate(c.payload, candidate_id=f"r_{ctx.slot}")
        sans.tell(c, r, role=ctx.role, generation=ctx.generation)
    snap = sans.summary()
    assert snap.generations == 1
    assert len(snap.history) == 4
