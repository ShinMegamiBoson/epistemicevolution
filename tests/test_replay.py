"""Tests for counterfactual chronological replay & policy comparison."""

from __future__ import annotations

import random

from speceval import (
    AdaptiveVOIPolicy,
    AlwaysFullPolicy,
    FixedCascadePolicy,
    Probe,
    ReplayItem,
    ThresholdSpec,
    compare_policies,
)


def test_compare_policies_chronological_replay() -> None:
    rng = random.Random(101)
    items: list[ReplayItem] = []
    for i in range(60):
        is_winner = i in (5, 19, 34, 48, 57)
        q1 = rng.uniform(72.0, 92.0) if is_winner else rng.uniform(20.0, 58.0)
        q2 = min(100.0, max(0.0, q1 + rng.gauss(0.0, 4.0)))
        q3 = min(100.0, max(0.0, q1 + rng.gauss(0.0, 4.0)))
        score = 0.25 * q1 + 0.25 * q2 + 0.50 * q3
        items.append(
            ReplayItem(
                candidate_id=f"cand_{i:02d}",
                context="niche_a" if i % 2 == 0 else "niche_b",
                target_score=score,
                probe_outputs={"s1": q1, "s2": q2, "s3": q3},
                probe_costs={"s1": 12.0, "s2": 12.0, "s3": 24.0},
            )
        )

    probes = [
        Probe("s1", cost_prior=12.0, shard_weight=0.25),
        Probe("s2", cost_prior=12.0, shard_weight=0.25, depends_on=("s1",)),
        Probe("s3", cost_prior=24.0, shard_weight=0.50, depends_on=("s2",)),
    ]

    reports = compare_policies(
        items,
        probes,
        {
            "always_full": AlwaysFullPolicy(),
            "fixed_conformal": FixedCascadePolicy(
                ["s1", "s2", "s3"],
                use_conformal=True,
                alpha=0.05,
                threshold=ThresholdSpec(mode="top_k", top_k=5),
                min_warmup=12,
                score_bounds=(0.0, 100.0),
            ),
            "adaptive_voi": AdaptiveVOIPolicy(
                alpha=0.05,
                threshold=ThresholdSpec(mode="top_k", top_k=5),
                min_warmup=12,
                audit_rate=0.10,
                score_bounds=(0.0, 100.0),
            ),
        },
        top_k=3,
        seed=0,
    )
    by_name = {r.policy_name: r for r in reports}
    assert abs(by_name["always_full"].speedup_x - 1.0) < 1e-9
    assert by_name["adaptive_voi"].speedup_x >= 1.5
    assert by_name["adaptive_voi"].top1_found
    assert by_name["adaptive_voi"].topk_recall == 1.0
    assert (by_name["adaptive_voi"].empirical_fnr or 0.0) <= 0.10


def test_replay_always_full_includes_mandatory_depends_on_closure() -> None:
    """replay_archive must count mandatory depends_on prerequisites in always_full_cost."""
    probes = [
        Probe("train", cost_prior=20.0),
        Probe("shard_1", cost_prior=2.0, shard_weight=0.5, depends_on=("train",)),
        Probe("shard_2", cost_prior=2.0, shard_weight=0.5, depends_on=("shard_1",)),
    ]
    items = [
        ReplayItem(
            candidate_id=f"c{i}",
            context="default",
            target_score=80.0 + i,
            probe_outputs={"train": 0.5, "shard_1": 80.0 + i, "shard_2": 80.0 + i},
            probe_costs={"train": 20.0 + i, "shard_1": 2.0, "shard_2": 2.0},
        )
        for i in range(6)
    ]
    rep = compare_policies(items, probes, {"always_full": AlwaysFullPolicy()}, top_k=2, seed=0)[0]
    assert abs(rep.always_full_cost - rep.total_cost) < 1e-9
    assert abs(rep.speedup_x - 1.0) < 1e-9
    assert abs(rep.cost_saved_pct) < 1e-9
