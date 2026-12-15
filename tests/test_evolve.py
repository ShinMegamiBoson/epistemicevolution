"""Tests for SpecEvolve: built-in MAP-Elites + anti-clustering evolution loop."""

from __future__ import annotations

import math
import random
from dataclasses import replace

from epistemicevolution import (
    AdaptiveVOIPolicy,
    Candidate,
    Probe,
    ProbeOutput,
    ProposalContext,
    SkillCard,
    SkillDeck,
    SpecEval,
    SpecEvolve,
    ThresholdSpec,
    render_measured_lineage,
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


def test_gepa_pareto_frontier_complementary_crossover_and_failure_reflection() -> None:
    # 4 items: A solves q1+q2+q3 (score 75), B solves q4 uniquely (score 25), C is weak copy of A (score 50)
    score_table = {
        "cand_A": {"q1": 1.0, "q2": 1.0, "q3": 1.0, "q4": 0.0},
        "cand_B": {"q1": 0.0, "q2": 0.0, "q3": 0.0, "q4": 1.0},
        "cand_C": {"q1": 1.0, "q2": 1.0, "q3": 0.0, "q4": 0.0},
    }
    fail_table = {
        "cand_A": ["q4: missed 3-hop bridge entity"],
        "cand_B": ["q1: dropped BM25 exact title", "q2: truncated passage"],
        "cand_C": ["q3: timeout", "q4: missed bridge"],
    }

    def full_eval(name: str, _state) -> ProbeOutput:
        items = score_table[name]
        avg = 100.0 * sum(items.values()) / len(items)
        return ProbeOutput(
            {"full_eval": avg},
            cost=10.0,
            meta={"item_scores": items, "failure_traces": fail_table[name]},
        )

    probes = [Probe("full_eval", fn=full_eval, cost_prior=10.0, is_target=True)]
    evo = SpecEvolve(probes, batch_size=4, seed=2)
    evo.seed([Candidate("cand_A"), Candidate("cand_B"), Candidate("cand_C")])

    # Instance-level GEPA Pareto front keeps cand_A (wins q1,q2,q3) and cand_B (wins q4), drops dominated cand_C
    front_ids = {e.candidate.payload for e in evo.pareto_front()}
    assert front_ids == {"cand_A", "cand_B"}

    batch = evo.ask(batch_size=4)
    xover = next(c for c in batch if c.role == "crossover")
    # Complementary crossover MUST pair #1 (cand_A) with cand_B (the unique solver of q4), NOT cand_C!
    assert len(xover.parents) == 2
    assert xover.parents[0].candidate.payload == "cand_A"
    assert xover.parents[1].candidate.payload == "cand_B"
    assert xover.complementary_items == ("q4",)
    assert xover.parent_failures == ("q4: missed 3-hop bridge entity",)
    assert xover.worst_items[0] == ("q4", 0.0)

    prompt = xover.to_prompt_context()
    assert "COMPLEMENTARY ADVANTAGE" in prompt and "q4" in prompt
    assert "PARENT FAILURE TRACES" in prompt and "3-hop bridge" in prompt
    assert "LOWEST-SCORING ITEMS ON PARENT" in prompt

    # Also check explicit multi-objective Pareto (accuracy vs speed)
    obj_evo = SpecEvolve(
        probes,
        objectives_fn=lambda c, r: {
            "acc": float(r.score or 0.0),
            "speed": 100.0 if c.payload == "cand_B" else 40.0,
        },
        seed=2,
    )
    obj_evo.seed([Candidate("cand_A"), Candidate("cand_B"), Candidate("cand_C")])
    assert {e.candidate.payload for e in obj_evo.pareto_front()} == {"cand_A", "cand_B"}


def test_gepa_component_focused_mutation_cycles_components() -> None:
    probes = [
        Probe(
            "full_eval",
            fn=lambda c, _: ProbeOutput(
                {"full_eval": float(len(c["retriever"]) + len(c["prompt"]))}, cost=5.0
            ),
            cost_prior=5.0,
            is_target=True,
        )
    ]
    evo = SpecEvolve(probes, batch_size=4, component_keys=("retriever", "reranker", "prompt"), seed=0)
    evo.seed([Candidate({"retriever": "bm25", "reranker": "rrf", "prompt": "cot"})])

    seen_components: list[str] = []
    for _ in range(3):
        batch = evo.ask(batch_size=4)
        for ctx in batch:
            if ctx.role in ("exploit", "niche"):
                assert ctx.focus_component is not None
                seen_components.append(ctx.focus_component)
                assert f"FOCUS COMPONENT: Primarily modify '{ctx.focus_component}'" in ctx.to_prompt_context()
            else:
                assert ctx.focus_component is None
    # All 3 components cycled fairly
    assert set(seen_components) == {"retriever", "reranker", "prompt"}


def test_optuna_journal_crash_resume_timeout_and_exception_guard(tmp_path) -> None:
    import time

    journal = tmp_path / "study.jsonl"
    probes = [
        Probe("cheap", fn=lambda c, _: ProbeOutput({"cheap": float(c["v"])}, cost=1.0), cost_prior=1.0),
        Probe(
            "full",
            fn=lambda c, _: ProbeOutput({"full": float(c["v"])}, cost=10.0),
            cost_prior=10.0,
            is_target=True,
        ),
    ]
    seeds = [Candidate({"v": 10.0 + 5.0 * i}) for i in range(4)]

    evo1 = SpecEvolve(probes, seeds=seeds, batch_size=2, journal_path=journal, min_warmup=4, seed=5)
    step_calls = {"n": 0}

    def flaky_proposer(ctx: ProposalContext) -> Candidate:
        step_calls["n"] += 1
        if step_calls["n"] == 1:
            raise ValueError("simulated malformed LLM output")
        return Candidate({"v": 40.0 + step_calls["n"] * 3.0})

    res1 = evo1.run(flaky_proposer, generations=2, catch_exceptions=True)
    assert res1.failed_proposals == 1
    assert any("simulated malformed LLM output" in msg for msg in evo1._recent_asi)
    assert journal.exists()
    assert (tmp_path / "study.jsonl.speceval.jsonl").exists()

    # Resume from disk with the same seeds -> seeds MUST NOT be re-evaluated!
    evo2 = SpecEvolve(
        probes, seeds=seeds, batch_size=2, journal_path=journal, resume=True, min_warmup=4, seed=5
    )
    assert len(evo2.history) == len(evo1.history)
    assert evo2.generation == evo1.generation
    assert evo2.failed_proposals == 1
    assert len(evo2.evaluator.records) == len(evo1.evaluator.records)
    assert evo2.best_entry is not None and evo1.best_entry is not None
    assert evo2.best_entry.score == evo1.best_entry.score

    # Verify timeout_s stops cleanly
    def slow_proposer(ctx: ProposalContext) -> Candidate:
        time.sleep(0.04)
        return Candidate({"v": 70.0 + ctx.generation + 0.1 * ctx.slot})

    res2 = evo2.run(slow_proposer, generations=50, timeout_s=0.06)
    assert res2.stopped_reason == "timeout_reached"
    assert res2.generations < 50


def test_shinkaevolve_near_duplicate_novelty_rejection_and_intrabatch_curation() -> None:
    base_code = (
        "def retrieve(query, docs):\n"
        "    scores = [bm25_score(query, d) + dense_score(query, d) for d in docs]\n"
        "    return sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:6]\n"
    )
    near_clone_1 = base_code.replace("[:6]", "[:7]")  # 1-token tweak -> high shingle Jaccard!
    distinct_code = (
        "def graph_walk(question, wiki_graph, embeddings):\n"
        "    anchors = extract_entities(question)\n"
        "    return pagerank_multihop(wiki_graph, anchors, embeddings, hops=3)\n"
    )

    eval_calls = {"n": 0}

    def target_fn(code: str, _state) -> ProbeOutput:
        eval_calls["n"] += 1
        return ProbeOutput({"score": 80.0 if "pagerank" in code else 50.0}, cost=10.0)

    probes = [Probe("score", fn=target_fn, cost_prior=10.0, is_target=True)]
    evo = SpecEvolve(
        probes,
        seeds=[Candidate(base_code, candidate_id="seed_0")],
        batch_size=3,
        max_similarity=0.80,
        max_clone_retries=0,
        seed=0,
    )

    # Slot 0 proposes near_clone_1 (rejected vs archive); Slot 1 proposes distinct_code (accepted);
    # Slot 2 proposes near_clone_2 (rejected vs archive) AND Slot 1b tests intra-batch curation.
    proposals = [near_clone_1, distinct_code, distinct_code.replace("hops=3", "hops=4")]

    def proposer(ctx: ProposalContext) -> Candidate:
        return Candidate(proposals[ctx.slot])

    res = evo.run(proposer, generations=1)
    # Only seed_0 + distinct_code should have been evaluated; both near-duplicates skipped at $0 cost!
    assert eval_calls["n"] == 2
    assert res.novelty_rejections == 2
    assert res.best_result is not None and res.best_result.score == 80.0

    # Also verify optional GEPA-Curator curate_batch_fn hook filters batch before evaluation
    curated_seen = {"n": 0}

    def keep_only_first(cands, ctxs):
        curated_seen["n"] += len(cands)
        return [cands[0]] + [None] * (len(cands) - 1)

    evo_cur = SpecEvolve(
        [
            Probe(
                "score",
                fn=lambda c, _: ProbeOutput({"score": float(len(c))}, cost=5.0),
                cost_prior=5.0,
                is_target=True,
            )
        ],
        seeds=[Candidate("seed_alpha")],
        batch_size=3,
        max_similarity=None,
        curate_batch_fn=keep_only_first,
        seed=1,
    )
    out_cur = evo_cur.run(lambda ctx: Candidate(f"unique_variant_{ctx.generation}_{ctx.slot}"), generations=1)
    assert curated_seen["n"] == 3
    assert len(out_cur.history) == 2  # 1 seed + 1 curated survivor


def test_adaevolve_velocity_adaptation_ucb1_proposer_bandit_and_meta_guidance() -> None:
    probes = [
        Probe("cheap", fn=lambda c, _: ProbeOutput({"cheap": float(c["score"])}, cost=1.0), cost_prior=1.0),
        Probe(
            "full",
            fn=lambda c, _: ProbeOutput({"full": float(c["score"])}, cost=10.0),
            cost_prior=10.0,
            is_target=True,
        ),
    ]
    meta_calls = {"n": 0}

    def meta_fn(summary, blindspots) -> str:
        meta_calls["n"] += 1
        return f"PIVOT #{meta_calls['n']}: abandon low-gain tweaks after gen {summary.generations}"

    evo = SpecEvolve(
        probes,
        seeds=[Candidate({"id": f"s{i}", "score": 40.0 + 2.0 * i}) for i in range(4)],
        batch_size=4,
        max_similarity=None,
        meta_guidance_fn=meta_fn,
        meta_guidance_cooldown=2,
        proposer_costs={"strong_cheap": 1.0, "weak_expensive": 4.0},
        explore_fraction=0.25,
        clustered_explore_fraction=0.75,
        velocity_beta=0.5,
        min_warmup=4,
        seed=11,
    )

    counter = {"n": 0}

    def strong_cheap(ctx: ProposalContext) -> Candidate:
        counter["n"] += 1
        # Steady modest scores in gens 1..3 so velocity cools & triggers meta_guidance,
        # then jumps after receiving STRATEGIC META-GUIDANCE!
        sc = 85.0 + counter["n"] * 0.5 if ctx.meta_guidance else 45.0 + 0.05 * counter["n"]
        return Candidate({"id": f"sc_{counter['n']}", "score": sc})

    def weak_expensive(ctx: ProposalContext) -> Candidate:
        counter["n"] += 1
        return Candidate({"id": f"we_{counter['n']}", "score": 15.0 + 0.01 * counter["n"]})

    res = evo.run({"strong_cheap": strong_cheap, "weak_expensive": weak_expensive}, generations=6)

    # 1) Multi-proposer cost-normalized UCB1 bandit routed heavily to strong_cheap over weak_expensive
    assert "strong_cheap" in res.proposer_stats and "weak_expensive" in res.proposer_stats
    assert res.proposer_stats["strong_cheap"]["calls"] > res.proposer_stats["weak_expensive"]["calls"]
    # 2) Velocity decay triggered strategic meta_guidance, which unlocked the 85+ breakthrough!
    assert res.meta_guidance_calls >= 1
    assert res.best_result is not None and res.best_result.score is not None and res.best_result.score >= 85.0
    # 3) Breakthrough clears stale meta-guidance memo automatically
    assert evo._active_meta_guidance is None


def test_adaevolve_slice_specialist_islands_local_velocity_and_protected_niche_slot(tmp_path) -> None:
    """Per-slice specialist islands prevent niche collapse, track local island velocity,
    blend cleanly with GEPA item_scores, and stay protected during mild velocity cooling."""
    slice_table = {
        "champ": {"alpha": 80.0, "beta": 60.0, "gamma": 95.0},  # avg 78.33 (overall #1)
        "spec_alpha": {"alpha": 94.0, "beta": 40.0, "gamma": 92.0},  # avg 75.33 (alpha specialist)
        "spec_beta": {"alpha": 50.0, "beta": 93.0, "gamma": 90.0},  # avg 77.67 (beta specialist)
        "weak_item_outlier": {"alpha": 30.0, "beta": 30.0, "gamma": 85.0},  # avg 48.33
    }

    def eval_fn(name: str, _state) -> ProbeOutput:
        sl = slice_table.get(name, {"alpha": 55.0, "beta": 55.0, "gamma": 88.0})
        avg = sum(sl.values()) / len(sl)
        # Include noisy item_scores where weak_item_outlier wins 1 outlier item
        items = {
            "i_a": sl["alpha"],
            "i_b": sl["beta"],
            "i_outlier": 99.0 if name == "weak_item_outlier" else 10.0,
        }
        return ProbeOutput({"score": avg}, cost=5.0, meta={"slice_scores": sl, "item_scores": items})

    journal = tmp_path / "slices.jsonl"
    probes = [Probe("score", fn=eval_fn, cost_prior=5.0, is_target=True)]
    evo = SpecEvolve(
        probes,
        seeds=[Candidate(k, candidate_id=k) for k in slice_table],
        # Deliberately collapsing niche_fn (every candidate's argmax is gamma!)
        niche_fn=lambda _c, _r: "gamma",
        batch_size=4,
        explore_fraction=0.25,
        clustered_explore_fraction=0.90,
        velocity_beta=0.5,
        journal_path=journal,
        seed=7,
    )

    # MAP-Elites collapsed to 1 niche ("gamma"), yet slice_elites tracks all 3 distinct specialists!
    assert list(evo.elites.keys()) == ["gamma"]
    assert set(evo.slice_elites.keys()) == {"alpha", "beta", "gamma"}
    assert evo.slice_elites["alpha"].candidate.payload == "spec_alpha"
    assert evo.slice_elites["beta"].candidate.payload == "spec_beta"
    assert evo.slice_elites["gamma"].candidate.payload == "champ"

    # Mild cooling (velocity=0, NOT clustered) must cap explore <= 50% and protect BOTH exploit and niche!
    evo.generation = 4
    evo._velocity_ema = 0.0
    assert evo._effective_explore_fraction(clustered=False) <= 0.50
    roles = evo._plan_roles(batch_size=4, clustered=False)
    assert "exploit" in roles and "niche" in roles
    assert roles.count("explore") <= 2

    # UCB1 slice specialist islands must be selected (not starved 100% by GEPA item_scores!)
    seen_targets: list[str] = []
    for _ in range(10):
        batch = evo.ask(batch_size=4)
        niche_ctx = next(c for c in batch if c.role == "niche")
        assert niche_ctx.niche_target is not None
        assert niche_ctx.island_velocity is not None
        seen_targets.append(niche_ctx.niche_target)
        # Report a non-improving trial on this island to verify local island velocity decays
        r_fail = evo.evaluator.evaluate("stalled_try", candidate_id=f"fail_{len(seen_targets)}")
        evo.tell(
            Candidate(f"stalled_try_{len(seen_targets)}", candidate_id=f"fail_{len(seen_targets)}"),
            r_fail,
            role="niche",
            generation=evo.generation,
            niche_target=niche_ctx.niche_target,
        )

    assert "slice:alpha" in seen_targets and "slice:beta" in seen_targets
    # Local island velocity should have decayed below 0.25 on stalled islands and show in prompt context
    low_vel_island = min(evo._niche_velocity, key=lambda k: evo._niche_velocity[k])
    assert evo._niche_velocity[low_vel_island] < 0.50
    evo._niche_velocity["slice:alpha"] = 0.10
    ctx_sample = ProposalContext(
        generation=5,
        slot=1,
        batch_size=4,
        role="niche",
        directive="Mutate slice alpha",
        parents=(evo.slice_elites["alpha"],),
        champion_metrics={},
        leaderboard=(),
        recent_asi=(),
        diversity={},
        niche_target="slice:alpha",
        island_velocity=0.10,
    )
    prompt_txt = ctx_sample.to_prompt_context()
    assert "ISLAND MOMENTUM (slice:alpha)" in prompt_txt
    assert "slices={alpha=94" in prompt_txt

    # Summary exposes slice_elites and journal resume preserves slice_scores/slice_elites
    snap = evo.summary()
    assert set(snap.slice_elites.keys()) == {"alpha", "beta", "gamma"}
    evo_reloaded = SpecEvolve(probes, batch_size=4, journal_path=journal, resume=True, seed=7)
    assert evo_reloaded.slice_elites["alpha"].candidate.payload == "spec_alpha"
    assert evo_reloaded.slice_elites["beta"].candidate.payload == "spec_beta"


def _measured_chain():
    measurements = {
        "seed": (8, {"clean": 6, "original": 1}),
        "edit": (6, {"clean": 7, "defects": 4}),
        "best": (9, {"clean": 5, "defects": 8}),
        "trial": (6, {"clean": 5, "defects": 4}),
    }

    def measure(payload, state):
        score, slices = measurements[state.candidate_id]
        return ProbeOutput({"score": score}, cost=1, meta={"slice_scores": slices})

    card = SkillCard("units", "Units", "Values differ", "Check the scale.")
    seed = SkillDeck("Checks", cards=(card,))
    edit = replace(seed, cards=(card, replace(card, skill_id="source")))
    best = replace(seed, cards=(replace(card, guidance="Compare both scales."),))
    evo = SpecEvolve([Probe("score", fn=measure, is_target=True)], auto_ast_niches=False, max_similarity=None)
    evo.seed(
        [
            Candidate(seed.to_json(), "seed"),
            Candidate(edit.to_json(), "edit", meta={"parent_id": "seed"}),
        ]
    )
    evo.step(lambda ctx: Candidate(best.to_json(), "best", meta={"parent_cid": "edit"}), batch_size=1)
    return evo


def test_measured_lineage_follows_both_links_and_compares_only_shared_slices():
    evo = _measured_chain()
    seed, edit, best = evo.history
    lineage = render_measured_lineage(best, evo.history)
    assert lineage.splitlines() == [
        "  - seed (score=8) -> edit (score=6, delta=-2) | slice deltas: clean=+1 | cards: +source",
        "  - edit (score=6) -> best (score=9, delta=+3) | slice deltas: clean=-2, defects=+4 | cards: -source ~units",
    ]
    assert render_measured_lineage(best, evo.history, max_hops=1) == lineage.splitlines()[-1]
    assert render_measured_lineage(best, evo.history, max_hops=0) == ""
    assert render_measured_lineage(seed, evo.history) == ""
    assert render_measured_lineage(best, [seed]) == ""
    partial = replace(edit, result=replace(edit.result, exited_early=True, predicted_score=100))
    assert render_measured_lineage(best, [seed, partial]) == ""
    seed.candidate.meta["parent_cid"] = "best"
    assert render_measured_lineage(best, evo.history) == lineage


def test_lineage_displays_measured_history_once_and_respects_hidden_parents(monkeypatch):
    evo = _measured_chain()
    exploit, explore = evo.ask(batch_size=2)
    assert exploit.parent_lineages == (render_measured_lineage(evo.history[-1], evo.history),)
    prompt = exploit.to_prompt_context()
    heading = "MEASURED ANCESTOR LINEAGE (anti-recency check)"
    instruction = (
        "Judge parent edits strictly by measured score and slice deltas above; never assume a later edit "
        "improved over an earlier checkpoint unless its measured score confirms it."
    )
    assert f"{heading}\n{exploit.parent_lineages[0]}\n{instruction}" in prompt
    assert heading not in replace(exploit, hide_champion=True).to_prompt_context()
    assert not explore.parent_lineages and heading not in explore.to_prompt_context()

    def broken_diff(self, parent):
        raise ValueError("malformed card")

    monkeypatch.setattr(SkillDeck, "diff_summary", broken_diff)
    lineage = render_measured_lineage(evo.history[-1], evo.history)
    assert "delta=-2" in lineage and "delta=+3" in lineage


def test_crossover_shows_shared_hop_once_before_both_branches():
    evo = _measured_chain()
    best = evo.history[-1]
    sibling = Candidate("alternative", "trial", meta={"parent_id": "edit"})
    (trial,) = evo.step(lambda ctx: sibling, batch_size=1)
    parents = (best, trial)
    lineages = tuple(render_measured_lineage(parent, evo.history) for parent in parents)
    ctx = ProposalContext(2, 0, 1, "crossover", "Combine.", parents, {}, (), (), {}, parent_lineages=lineages)
    shared, first = lineages[0].splitlines()
    repeated, second = lineages[1].splitlines()
    assert shared == repeated
    hops = [line for line in ctx.to_prompt_context().splitlines() if " -> " in line]
    assert hops == [shared, first, second]


def test_step_links_deck_proposals_without_explicit_parent_metadata():
    evo = _measured_chain()
    best = evo.history[-1]
    new_deck = replace(SkillDeck.from_json(best.candidate.payload), name="Revised")
    (entry,) = evo.step(lambda ctx: Candidate(new_deck.to_json(), "trial"), batch_size=1)
    assert entry.candidate.meta["parent_id"] == "best"
    assert "best (score=9) -> trial (score=6, delta=-3)" in render_measured_lineage(entry, evo.history)


def test_unlinked_code_prompt_is_byte_exact():
    evo = SpecEvolve(
        [Probe("score", fn=lambda code, _: ProbeOutput({"score": 7}, cost=1), is_target=True)],
        auto_ast_niches=False,
    )
    (parent,) = evo.seed([Candidate("return 42", "root")])
    ctx = ProposalContext(1, 0, 1, "exploit", "Improve.", (parent,), {}, (), (), {})
    assert ctx.to_prompt_context() == (
        "Generation 1, Slot 1/1 | Role: EXPLOIT\nDIRECTIVE: Improve.\n\n"
        "PARENT (root, niche=default, score=7):\nreturn 42"
    )
    assert evo.ask(batch_size=1)[0].parent_lineages == ()


def test_prompt_context_preserves_full_algorithm_and_default_clustering_keeps_niche() -> None:
    """Default to_prompt_context renders a parent whole at any length; default clustering keeps exploit+niche alive."""
    # Longer than any fixed limit the default has had (4,000, then 24,000): evolved programs outgrew both.
    long_code = "def solve(x):\n" + ("    x += 1\n" * 6000) + "    return x\n"
    assert len(long_code) > 60000
    probes = [
        Probe("p", fn=lambda c, _: ProbeOutput({"p": float(len(c) % 100)}, cost=1.0), cost_prior=1.0),
        Probe(
            "t",
            fn=lambda c, _: ProbeOutput({"t": float(len(c) % 100)}, cost=10.0),
            cost_prior=10.0,
            is_target=True,
        ),
    ]
    evo = SpecEvolve(probes, batch_size=4, min_warmup=4, seed=5)
    evo.seed([Candidate(long_code, candidate_id="long_champ")])
    batch = evo.ask(batch_size=4)
    exploit_ctx = next(c for c in batch if c.role == "exploit")
    prompt = exploit_ctx.to_prompt_context()
    assert "... [truncated]" not in prompt
    assert long_code.rstrip("\n") in prompt

    # A caller can still ask for a cut, and the prompt then says the parent is incomplete
    cut_prompt = exploit_ctx.to_prompt_context(max_payload_chars=1000)
    assert "... [truncated]" in cut_prompt
    assert "return x" not in cut_prompt

    # Default clustered_explore_fraction=0.50 keeps exploit+niche every gen and keeps crossover alive on even gens
    evo.generation = 1
    roles_odd = evo._plan_roles(4, clustered=True)
    assert roles_odd.count("explore") == 2
    assert "exploit" in roles_odd and "niche" in roles_odd
    evo.generation = 2
    roles_even = evo._plan_roles(4, clustered=True)
    assert roles_even.count("explore") == 1
    assert {"exploit", "niche", "crossover", "explore"} == set(roles_even)


def test_specevolve_primary_and_speceval_compat_alias() -> None:
    """``epistemicevolution`` is primary and ``specevolve``/``speceval`` remain exact compatibility aliases."""
    import speceval.evolve as speceval_evolve
    import specevolve.evolve as specevolve_evolve

    import epistemicevolution
    import epistemicevolution.evolve as ee_evolve
    import speceval
    import specevolve

    assert epistemicevolution.SpecEvolve is specevolve.SpecEvolve is speceval.SpecEvolve
    assert epistemicevolution.SpecEval is specevolve.SpecEval is speceval.SpecEval
    assert epistemicevolution.EpistemicEvolution is specevolve.EpistemicEvolution is speceval.EpistemicEvolution
    assert (
        epistemicevolution.PortfolioEvolutionScheduler
        is specevolve.PortfolioEvolutionScheduler
        is speceval.PortfolioEvolutionScheduler
    )
    assert epistemicevolution.__version__ == specevolve.__version__ == speceval.__version__ == "0.15.0"
    assert epistemicevolution.portfolio is specevolve.portfolio is speceval.portfolio
    assert ee_evolve is specevolve_evolve is speceval_evolve
    assert ee_evolve._shingle_jaccard is specevolve_evolve._shingle_jaccard is speceval_evolve._shingle_jaccard
    for name in epistemicevolution.__all__:
        assert getattr(specevolve, name) is getattr(epistemicevolution, name)
        assert getattr(speceval, name) is getattr(epistemicevolution, name)


def test_substantive_surgical_edit_on_large_parent_is_not_rejected_as_near_dup() -> None:
    """On a 20+ KB parent, a multi-line exploit/niche edit passes while 1-token tweaks and explore copies reject."""
    large_parent = "\n".join(
        f"def stage_{i}(buf_{i}):\n    acc_{i} = buf_{i} ^ {i * 17 + 3}\n    return acc_{i} + {i}\n"
        for i in range(180)
    )
    cosmetic_tweak = large_parent.replace("acc_5 = buf_5 ^ 88", "acc_5 = buf_5 ^ 89", 1)
    surgical_edit_a = (
        large_parent
        + "\ndef custom_float32_predictor(arr):\n"
        + "    planes = deinterleave_ieee754_lanes(arr, channels=4)\n"
        + "    residuals = second_order_delta_zigzag(planes)\n"
        + "    return encode_order1_rans_segments(residuals, table_bits=12)\n"
    )
    surgical_edit_b = (
        large_parent
        + "\ndef custom_ndjson_dictionary_lz(raw_bytes):\n"
        + "    keys = harvest_repeated_json_fields(raw_bytes, min_len=6)\n"
        + "    tokens = greedy_rep_distance_lz77(raw_bytes, dictionary=keys)\n"
        + "    return pack_split_literal_distance_streams(tokens)\n"
    )

    probes = [
        Probe(
            "score",
            fn=lambda c, _: ProbeOutput({"score": float(len(c) % 97)}, cost=5.0),
            cost_prior=5.0,
            is_target=True,
        )
    ]
    evo = SpecEvolve(
        probes,
        seeds=[Candidate(large_parent, candidate_id="large_champ")],
        batch_size=4,
        max_similarity=0.88,
        max_clone_retries=0,
        seed=9,
    )

    batch_fps: set = set()
    batch_shingles: list = []
    # 1. Cosmetic 1-token tweak on exploit -> still rejected!
    st_tweak, _ = evo._check_novelty(Candidate(cosmetic_tweak), batch_fps, batch_shingles, role="exploit")
    assert st_tweak == "near_dup"

    # 2. Substantive surgical edit on exploit -> ACCEPTED even though raw Jaccard > 0.95!
    st_a, _ = evo._check_novelty(Candidate(surgical_edit_a), batch_fps, batch_shingles, role="exploit")
    assert st_a == "ok"
    evo._accept_into_batch(Candidate(surgical_edit_a), batch_fps, batch_shingles)

    # 3. Independent surgical edit on niche in the SAME batch -> ACCEPTED!
    st_b, _ = evo._check_novelty(Candidate(surgical_edit_b), batch_fps, batch_shingles, role="niche")
    assert st_b == "ok"

    # 4. Explore slot copying the large parent (+ surgical edit) -> still REJECTED as near_dup!
    st_exp, _ = evo._check_novelty(Candidate(surgical_edit_b), batch_fps, batch_shingles, role="explore")
    assert st_exp == "near_dup"


def test_weakest_slice_first_champion_led_slice_velocity_spread_and_retry_role() -> None:
    """Verify three evolution fixes:
    1) Unpulled slice islands prioritize the weakest (highest-headroom) slice first, even when #1 leads it.
    2) Weak Gen-0 baseline seeds do not inflate _archive_score_spread() and suppress breakthrough velocity.
    3) Novelty retry fallback to explore records role='explore' instead of the original slot role.
    """
    slice_map = {
        "zero_seed": {"hard": 0.0, "easy": 0.0},
        "champ": {"hard": 50.0, "easy": 88.0},  # avg 69.0 (#1 overall AND leads weak 'hard' slice!)
        "easy_spec": {"hard": 30.0, "easy": 92.0},  # avg 61.0 (leads already-strong 'easy' slice)
    }

    def eval_fn(name: str, _state) -> ProbeOutput:
        sl = slice_map.get(name, {"hard": 70.0, "easy": 72.0})
        return ProbeOutput({"score": sum(sl.values()) / len(sl)}, cost=5.0, meta={"slice_scores": sl})

    evo = SpecEvolve(
        [Probe("score", fn=eval_fn, cost_prior=5.0, is_target=True)],
        seeds=[Candidate(k, candidate_id=k) for k in slice_map],
        batch_size=4,
        max_similarity=None,
        seed=0,
    )

    # 1) First unpulled slice island must target the weakest slice ('hard' = 50.0), even though #1 leads it!
    nkey, nparent = evo._pick_niche_elite()
    assert nkey == "slice:hard"
    assert nparent is not None and nparent.candidate.payload == "champ"

    # 2) Add 4 evolved entries around 70..75 and check _archive_score_spread ignores the 0.0 Gen-0 seed
    for idx, sc in enumerate((70.0, 71.0, 72.0, 74.0)):
        c = Candidate(f"ev_{idx}", candidate_id=f"ev_{idx}")
        r = evo.evaluator.evaluate("ev_dummy", candidate_id=f"ev_{idx}")
        r.score = sc
        evo.tell(c, r, role="exploit", generation=1)
    assert evo._archive_score_spread() < 10.0  # NOT inflated to 74.0 by zero_seed!

    # 3) Retry fallback to explore records role='explore' on the returned entry
    base_code = "def f(x):\n    y = x + 1\n    z = y * 2\n    return z + 3\n"
    evo_r = SpecEvolve(
        [
            Probe(
                "score",
                fn=lambda c, _: ProbeOutput({"score": float(len(c))}, cost=1.0),
                cost_prior=1.0,
                is_target=True,
            )
        ],
        seeds=[Candidate(base_code, candidate_id="s0")],
        batch_size=1,
        max_similarity=0.80,
        max_clone_retries=2,
        explore_fraction=0.0,
        seed=1,
    )
    calls = {"n": 0}

    def stubborn_then_fresh(ctx: ProposalContext) -> Candidate:
        calls["n"] += 1
        if ctx.role != "explore":
            return Candidate(base_code)  # exact clone -> retry 1 (same role) -> retry 2 (fallback explore)
        return Candidate("def totally_new_algorithm(arr):\n    return sum(v * v for v in arr)\n")

    entries = evo_r.step(stubborn_then_fresh, batch_size=1)
    assert len(entries) == 1
    assert entries[0].role == "explore"
    assert evo_r.role_counts.get("explore", 0) == 1
    assert evo_r.role_counts.get("exploit", 0) == 0


def test_exploit_diversifies_across_pareto_on_stall_and_resets_on_breakthrough():
    probes = [Probe("score", fn=lambda c, _: ProbeOutput({"score": float(c["s"])}, cost=1.0), is_target=True)]
    evo = SpecEvolve(probes, batch_size=4, seed=7)

    def _tell_one(cid: str, score: float, items: dict[str, float], gen: int) -> None:
        cand = Candidate({"id": cid, "s": score}, candidate_id=cid, context=cid)
        res = evo.evaluator.evaluate(cand.payload, candidate_id=cid, context=cid)
        evo.tell(cand, res, role="exploit", generation=gen, item_scores=items)

    _tell_one("champ_g1", 60.0, {"i0": 70.0, "i1": 50.0, "i2": 60.0}, gen=1)
    _tell_one("pareto_a", 59.6, {"i0": 55.0, "i1": 74.0, "i2": 50.0}, gen=1)
    _tell_one("pareto_b", 59.4, {"i0": 55.0, "i1": 52.0, "i2": 71.0}, gen=1)

    ctxs_g2 = evo.ask(generation=2)
    exp_g2 = next(c for c in ctxs_g2 if c.role == "exploit")
    assert exp_g2.parents[0].result.candidate_id == "champ_g1"
    assert "current #1 elite" in exp_g2.directive

    seen_stalled_parents: list[str] = []
    seen_stalled_directives: list[str] = []
    for g in range(4, 10):
        ctxs = evo.ask(generation=g)
        exp = next(c for c in ctxs if c.role == "exploit")
        seen_stalled_parents.append(exp.parents[0].result.candidate_id)
        seen_stalled_directives.append(exp.directive)
    assert any(pid != "champ_g1" for pid in seen_stalled_parents)
    assert any("stalled" in d for d in seen_stalled_directives)

    _tell_one("champ_g9", 64.0, {"i0": 72.0, "i1": 60.0, "i2": 60.0}, gen=9)
    ctxs_g10 = evo.ask(generation=10)
    exp_g10 = next(c for c in ctxs_g10 if c.role == "exploit")
    assert exp_g10.parents[0].result.candidate_id == "champ_g9"
    assert "current #1 elite" in exp_g10.directive


def test_niche_skips_stale_low_score_behavioral_dinosaurs_when_slices_exist():
    probes = [Probe("score", fn=lambda c, _: ProbeOutput({"score": float(c["s"])}, cost=1.0), is_target=True)]
    evo = SpecEvolve(
        probes,
        batch_size=4,
        niche_fn=lambda c, _: str(c.payload["fam"]),
        seed=11,
    )

    def _tell_one(
        cid: str, fam: str, score: float, slices: dict[str, float], items: dict[str, float], gen: int
    ) -> None:
        cand = Candidate({"id": cid, "fam": fam, "s": score}, candidate_id=cid, context=fam)
        res = evo.evaluator.evaluate(cand.payload, candidate_id=cid, context=fam)
        evo.tell(
            cand,
            res,
            role="seed" if gen == 0 else "exploit",
            generation=gen,
            slice_scores=slices,
            item_scores=items,
        )

    _tell_one(
        "dino_1", "old_fifo", 30.0, {"s1": 30.0, "s2": 30.0}, {"a": 30.0, "b": 30.0, "fluke": 99.0}, gen=0
    )
    _tell_one(
        "dino_2", "old_lpt", 35.0, {"s1": 35.0, "s2": 35.0}, {"a": 35.0, "b": 35.0, "fluke": 10.0}, gen=0
    )
    _tell_one("ev_1", "tabu", 60.0, {"s1": 62.0, "s2": 58.0}, {"a": 62.0, "b": 58.0, "fluke": 50.0}, gen=1)
    _tell_one("ev_2", "ils", 59.5, {"s1": 57.0, "s2": 62.0}, {"a": 57.0, "b": 62.0, "fluke": 50.0}, gen=1)
    _tell_one("ev_3", "sa", 58.8, {"s1": 59.0, "s2": 58.6}, {"a": 59.0, "b": 58.6, "fluke": 50.0}, gen=1)
    _tell_one("ev_4", "lns", 58.4, {"s1": 58.5, "s2": 58.3}, {"a": 58.5, "b": 58.3, "fluke": 50.0}, gen=1)

    picked = [evo._pick_niche_elite()[1].result.candidate_id for _ in range(12)]
    assert "dino_1" not in picked
    assert "dino_2" not in picked


def test_ast_structural_features_and_auto_ast_niching(tmp_path) -> None:
    from specevolve import (
        AST_FEATURE_NAMES,
        ast_structural_features,
    )

    assert len(AST_FEATURE_NAMES) == 14
    assert ast_structural_features("") is None
    assert ast_structural_features("def broken(:\n") is None
    assert ast_structural_features("cand_A", require_code=True) is None
    assert ast_structural_features({"x": 1}, require_code=True) is None

    programs = [
        "def flat_sum(xs):\n    return sum(xs)\n",
        (
            "def nested_loops(grid):\n"
            "    total = 0\n"
            "    for row in grid:\n"
            "        for cell in row:\n"
            "            if cell > 0:\n"
            "                total += cell * 2\n"
            "    return total\n"
        ),
        (
            "import math\nimport heapq\n\n"
            "class Cache:\n"
            "    def __init__(self, cap):\n"
            "        self.cap = cap\n"
            "        self.heap = []\n"
            "    def score(self, x):\n"
            "        return math.log1p(x) + (1.0 / (x + 1.0))\n"
        ),
        (
            "def comp_filter(items):\n"
            "    vals = [x * x + 3 for x in items if x > 1]\n"
            "    lookup = {i: v for i, v in enumerate(vals) if v < 100}\n"
            "    return sum(lookup[k] for k in lookup)\n"
        ),
        (
            "def multi_branch(a, b, c):\n"
            "    if a > b and b > c:\n"
            "        return a - c\n"
            "    if a == b or b == c:\n"
            "        return a + b + c\n"
            "    if c > 10:\n"
            "        return c * 3 - 1\n"
            "    return 0\n"
        ),
        (
            "def helpers_chain(xs):\n"
            "    def f1(v):\n"
            "        return v + 1\n"
            "    def f2(v):\n"
            "        return v * 2\n"
            "    def f3(v):\n"
            "        return f2(f1(v))\n"
            "    return [f3(x) for x in xs]\n"
        ),
        (
            "def nested_loops_v2(grid):\n"
            "    total = 1\n"
            "    for row in grid:\n"
            "        for cell in row:\n"
            "            if cell > 2:\n"
            "                total += cell * 3\n"
            "    return total\n"
        ),
    ]
    vec = ast_structural_features(programs[1], require_code=True)
    assert vec is not None and len(vec) == 14
    assert vec[2] > 0.0 and vec[3] > 0.0  # loop_count and loop_nesting_max

    journal = tmp_path / "ast_niches.jsonl"
    probes = [
        Probe(
            "score",
            fn=lambda code, _: ProbeOutput({"score": float(len(code))}, cost=5.0),
            cost_prior=5.0,
            is_target=True,
        )
    ]
    # No niche_fn and no context -> auto AST structural clustering should open multiple ast_* niches!
    evo = SpecEvolve(
        probes,
        seeds=[Candidate(p, candidate_id=f"p{i}") for i, p in enumerate(programs)],
        ast_n_clusters=4,
        journal_path=journal,
        seed=3,
    )
    assert len(evo.elites) >= 3
    assert all(k.startswith("ast_") for k in evo.elites)
    assert evo.best_entry is not None and evo.best_entry.niche.startswith("ast_")

    # Reload from journal -> exact same AST niches restored deterministically
    evo2 = SpecEvolve(probes, ast_n_clusters=4, journal_path=journal, resume=True, seed=3)
    assert set(evo2.elites.keys()) == set(evo.elites.keys())

    # Opt-out auto_ast_niches=False collapses to single "default" niche as before
    evo_off = SpecEvolve(
        probes,
        seeds=[Candidate(p, candidate_id=f"p{i}") for i, p in enumerate(programs[:3])],
        auto_ast_niches=False,
        seed=3,
    )
    assert list(evo_off.elites.keys()) == ["default"]


def test_recurring_error_knowledge_deduplication_prompt_and_resume(tmp_path) -> None:
    from specevolve import error_signature

    s1 = error_signature(
        "ERROR (evaluate) at gen=2 slot=0 role=exploit: ValueError: Job 14 op 3 violates precedence"
    )
    s2 = error_signature("ValueError: Job 9 op 1 violates precedence")
    assert s1 == s2 and "precedence" in s1

    def eval_fn(cand: dict, _state) -> ProbeOutput:
        if cand.get("bad_prec"):
            return ProbeOutput(
                {},
                cost=1.0,
                invalid=True,
                fail_reason=f"ValueError: Job {cand['job']} op {cand['op']} violates precedence",
            )
        if cand.get("boom"):
            raise RuntimeError(f"ZeroDivisionError at /tmp/run_{cand['id']}/kernel.py line {cand['id']}")
        return ProbeOutput(
            {"score": float(cand["score"])},
            cost=5.0,
            meta={"failure_traces": cand.get("traces", [])},
        )

    journal = tmp_path / "errors.jsonl"
    probes = [Probe("score", fn=eval_fn, cost_prior=5.0, is_target=True)]
    evo = SpecEvolve(
        probes,
        batch_size=2,
        asi_window=2,
        max_error_knowledge=4,
        journal_path=journal,
        seed=5,
    )
    evo.seed([Candidate({"id": 0, "score": 50.0}, candidate_id="s0")])

    # Trigger 3 variable-numbered precedence errors, 2 runtime crash errors, and 2 recurring traces
    for i in range(3):
        c = Candidate({"id": i + 1, "bad_prec": True, "job": 10 + i, "op": i}, candidate_id=f"bad_{i}")
        r = evo.evaluator.evaluate(c.payload, candidate_id=c.candidate_id)
        evo.tell(c, r, role="exploit", generation=1)

    evo.step(
        lambda ctx: Candidate({"id": 90 + ctx.slot, "boom": True}, candidate_id=f"boom_{ctx.slot}"),
        batch_size=2,
        catch_exceptions=True,
    )

    for i in range(2):
        c = Candidate(
            {
                "id": 20 + i,
                "score": 55.0 + i,
                "traces": [
                    "weakest_regimes:prefill_std=60.5, odd_unaligned=66.6",
                    f"dev_prefill_std_0{i}=52.5",
                    f"case_{i}: missed cache eviction cap 64",
                ],
            }
        )
        r = evo.evaluator.evaluate(c.payload, candidate_id=f"tr_{i}")
        evo.tell(c, r, role="exploit", generation=2)

    # Flush _recent_asi with 6 unrelated diagnostics so raw ASI scrolls off while error_knowledge retains it!
    for j in range(6):
        evo._append_asi(f"unrelated early exit #{j}")

    rec = evo.recurring_errors(min_count=2)
    assert len(rec) >= 3
    assert rec[0]["count"] == 3 and "precedence" in rec[0]["signature"]
    assert any("zerodivisionerror" in r["signature"] and r["count"] == 2 for r in rec)
    assert any("eviction" in r["signature"] and r["count"] == 2 for r in rec)
    assert not any("weakest_regimes" in r["signature"] or "prefill_std" in r["signature"] for r in rec)

    ctxs = evo.ask(batch_size=2)
    assert len(ctxs[0].recurring_errors) >= 2
    prompt = ctxs[0].to_prompt_context()
    assert "RECURRING FAILURE MODES TO AVOID:" in prompt
    assert "(3x)" in prompt and "precedence" in prompt

    # Persisted across both journal resume and save()/load()
    evo_resumed = SpecEvolve(probes, batch_size=2, journal_path=journal, resume=True, seed=5)
    assert evo_resumed.recurring_errors(min_count=2)[0]["count"] == 3

    snap_path = tmp_path / "snap.jsonl"
    evo.save(snap_path)
    evo_loaded = SpecEvolve.load(snap_path, probes, batch_size=2, seed=5)
    assert evo_loaded.recurring_errors(min_count=2)[0]["count"] == 3


def test_trajectory_digest_and_iterative_periodic_advisor(tmp_path) -> None:
    from specevolve import format_trajectory_digest

    advisor_history: list[tuple[int, str | None]] = []

    def advisor(digest: dict, prev_advice: str | None) -> str:
        advisor_history.append((digest["generation"], prev_advice))
        sat = [r["niche"] for r in digest["saturated_niches"]]
        und = [r["niche"] for r in digest["under_explored_niches"]]
        prev_tag = "refined" if prev_advice else "initial"
        return f"[{prev_tag}@g{digest['generation']}] avoid={sat} explore={und}"

    probes = [
        Probe(
            "score",
            fn=lambda c, _: ProbeOutput({"score": float(c["s"])}, cost=5.0),
            cost_prior=5.0,
            is_target=True,
        )
    ]
    journal = tmp_path / "advisor.jsonl"
    evo = SpecEvolve(
        probes,
        niche_fn=lambda c, _: str(c.payload["niche"]),
        advisor_fn=advisor,
        advisor_interval=2,
        max_similarity=None,
        batch_size=2,
        journal_path=journal,
        seed=4,
    )
    # Seed 3 niches: "busy_stale" gets 4 non-improving tries at gen 0..4, "rising" improves at gen 4, "untouched" has 1 try
    for cid, niche, sc, gen in [
        ("s_stale_0", "busy_stale", 60.0, 0),
        ("s_stale_1", "busy_stale", 55.0, 1),
        ("s_stale_2", "busy_stale", 54.0, 2),
        ("s_stale_3", "busy_stale", 53.0, 3),
        ("s_untouched", "untouched", 58.0, 0),
        ("s_rising_0", "rising", 50.0, 0),
        ("s_rising_1", "rising", 72.0, 4),
    ]:
        cand = Candidate({"id": cid, "niche": niche, "s": sc}, candidate_id=cid)
        res = evo.evaluator.evaluate(cand.payload, candidate_id=cid)
        evo.tell(cand, res, role="seed" if gen == 0 else "exploit", generation=gen)

    evo.generation = 4
    digest = evo.trajectory_digest(window_gens=3)
    assert any(r["niche"] == "rising" for r in digest["improving_niches"])
    assert any(r["niche"] == "busy_stale" for r in digest["saturated_niches"])
    assert any(r["niche"] == "untouched" for r in digest["under_explored_niches"])

    rendered = format_trajectory_digest(digest)
    assert "Improving niches" in rendered and "rising" in rendered
    assert "Saturated niches" in rendered and "busy_stale" in rendered
    assert "Under-explored niches" in rendered and "untouched" in rendered

    # First ask at gen 5 triggers advisor (interval=2, last=0); next at gen 7 passes previous advice!
    ctxs_g5 = evo.ask(generation=5)
    assert evo.advisor_calls == 1
    assert advisor_history[0] == (5, None)
    assert ctxs_g5[0].advisor_notes is not None and "[initial@g5]" in ctxs_g5[0].advisor_notes
    assert "SEARCH TRAJECTORY ADVISOR NOTES:" in ctxs_g5[0].to_prompt_context()

    ctxs_g7 = evo.ask(generation=7)
    assert evo.advisor_calls == 2
    assert advisor_history[1][0] == 7 and advisor_history[1][1] is not None
    assert ctxs_g7[0].advisor_notes is not None and "[refined@g7]" in ctxs_g7[0].advisor_notes

    # Advisor notes survive journal resume and save()/load()
    evo_reloaded = SpecEvolve(probes, batch_size=2, journal_path=journal, resume=True, seed=4)
    assert evo_reloaded.advisor_calls == 2
    assert evo_reloaded._active_advisor_notes == ctxs_g7[0].advisor_notes


def test_two_tier_speculator_and_sparse_frontier_navigator() -> None:
    probes = [
        Probe("cheap", fn=lambda c, _: ProbeOutput({"cheap": float(c["score"])}, cost=1.0), cost_prior=1.0),
        Probe(
            "full",
            fn=lambda c, _: ProbeOutput({"full": float(c["score"])}, cost=20.0),
            cost_prior=20.0,
            is_target=True,
        ),
    ]
    evo = SpecEvolve(
        probes,
        seeds=[Candidate({"id": f"s{i}", "score": 30.0 + 3.0 * i, "paradigm": "old"}) for i in range(4)],
        batch_size=4,
        max_similarity=None,
        proposer_costs={"speculator": 1.0, "navigator": 15.0},
        min_warmup=4,
        seed=9,
    )

    spec_calls = {"n": 0}
    nav_contexts: list[ProposalContext] = []

    def cheap_speculator(ctx: ProposalContext) -> Candidate:
        spec_calls["n"] += 1
        assert ctx.is_navigator is False
        assert ctx.proposer_name == "speculator"
        # Speculator can only improve locally within whatever paradigm its parent has!
        parent_p = ctx.parents[0].candidate.payload if ctx.parents else {"score": 35.0, "paradigm": "old"}
        if parent_p.get("paradigm") == "breakthrough":
            sc = min(98.0, float(parent_p["score"]) + 2.5)
            return Candidate({"id": f"sp_{spec_calls['n']}", "score": sc, "paradigm": "breakthrough"})
        sc = 40.0 + (spec_calls["n"] % 5) * 0.5
        return Candidate({"id": f"sp_{spec_calls['n']}", "score": sc, "paradigm": "old"})

    def frontier_navigator(ctx: ProposalContext) -> Candidate:
        nav_contexts.append(ctx)
        assert ctx.is_navigator is True
        assert ctx.proposer_name == "navigator"
        prompt = ctx.to_prompt_context()
        assert "FRONTIER NAVIGATOR INTERVENTION" in prompt
        assert "SEARCH TRAJECTORY DIGEST:" in prompt
        return Candidate(
            {
                "id": f"nav_g{ctx.generation}_s{ctx.slot}",
                "score": 85.0 + ctx.generation,
                "paradigm": "breakthrough",
            },
            hypothesis="navigator paradigm jump",
        )

    res = evo.run(
        cheap_speculator,
        navigator=frontier_navigator,
        navigator_interval=3,
        navigator_on_stall=True,
        generations=8,
        max_workers=2,
    )

    # Frontier navigator fired sparsely (<= 4 slots out of 32 total), while cheap speculator did >85% of calls
    assert res.navigator_interventions >= 2
    assert 2 <= len(nav_contexts) <= 4
    assert res.proposer_stats["speculator"]["calls"] >= 26
    assert res.proposer_stats["navigator"]["calls"] == len(nav_contexts)
    assert res.proposer_stats["navigator"]["frontier_wins"] >= 1
    # Navigator unlocked the breakthrough paradigm, and cheap Speculator then climbed even higher on top of it!
    assert res.best_result is not None and res.best_result.score is not None
    assert res.best_result.score >= 92.0
    # SpecEval pruned weak trials cheaply while letting the breakthrough climb to >= 95
    assert res.best_result.score >= 95.0
    assert res.eval_stats["early_exits"] >= 3
    assert res.eval_stats["speedup_x"] > 1.10


def test_all_parallel_shared_population_pool() -> None:
    """All models run in parallel each generation and cross-pollinate on one shared population pool."""
    import threading

    def eval_fn(payload: str, _st) -> ProbeOutput:
        # Score depends on tokens contributed by distinct models so cross-pollination wins
        score = 10.0
        if "astra" in payload:
            score += 20.0
        if "opus" in payload:
            score += 25.0
        if "neon" in payload:
            score += 30.0
        score += 0.1 * len(payload)
        return ProbeOutput({"score": score}, cost=1.0)

    evo = SpecEvolve(
        [Probe("score", fn=eval_fn, cost_prior=1.0, is_target=True)],
        seeds=[Candidate("seed_base", candidate_id="s0")],
        batch_size=2,  # intentionally < 3 proposers: all_parallel must expand to 3!
        proposer_schedule="all_parallel",
        max_similarity=None,
        seed=7,
    )

    seen_threads: set[int] = set()
    seen_parents_by_model: dict[str, list[str]] = {"astra": [], "opus": [], "neon": []}
    barrier = threading.Barrier(3, timeout=3.0)

    def make_model_proposer(tag: str):
        def _prop(ctx: ProposalContext) -> Candidate:
            assert ctx.proposer_name == tag
            seen_threads.add(threading.get_ident())
            # Proves all 3 models execute concurrently in the same generation!
            barrier.wait()
            prompt_ctx = ctx.to_prompt_context()
            for p in ctx.parents:
                p_by = str(p.candidate.meta.get("proposer", "seed"))
                seen_parents_by_model[tag].append(p_by)
                if p_by != "seed":
                    assert f"by={p_by}" in prompt_ctx
            parent_text = "+".join(str(p.candidate.payload) for p in ctx.parents)
            return Candidate(f"{parent_text}|{tag}_g{ctx.generation}_s{ctx.slot}")

        return _prop

    proposers = {
        "astra": make_model_proposer("astra"),
        "opus": make_model_proposer("opus"),
        "neon": make_model_proposer("neon"),
    }

    res = evo.run(proposers, generations=3)
    assert len(seen_threads) >= 2  # concurrent ThreadPoolExecutor dispatch
    assert res.proposer_stats["astra"]["calls"] == 3
    assert res.proposer_stats["opus"]["calls"] == 3
    assert res.proposer_stats["neon"]["calls"] == 3
    # Cross-model shared pool: later generations saw another model's elite as parent!
    cross_hits = sum(
        1 for m, plist in seen_parents_by_model.items() for p_by in plist if p_by not in ("seed", m)
    )
    assert cross_hits >= 2
    assert res.best_candidate is not None
    # Verify sans-I/O ask(proposer_names=...) matches all_parallel rotation cleanly
    c_gen4 = evo.ask(proposer_names=["astra", "opus", "neon"])
    assert len(c_gen4) == 3
    assert {c.proposer_name for c in c_gen4} == {"astra", "opus", "neon"}
