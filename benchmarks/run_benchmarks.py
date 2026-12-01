"""Reproducible SpecEval benchmark suite across 4 evaluation regimes.

Compares:
1. AlwaysFullPolicy (ground-truth baseline)
2. FixedCascadePolicy (static order, AlphaEvolve/OpenEvolve style)
3. AdaptiveVOIPolicy (no leverage scaling ablation)
4. AdaptiveVOIPolicy (full: contextual Smith's rule + LOO dR^2 + Studentized conformal + audit floor)
"""

from __future__ import annotations

import math
import random

from epistemicevolution import (
    AdaptiveShardSplitter,
    AdaptiveVOIPolicy,
    AlwaysFullPolicy,
    FixedCascadePolicy,
    Probe,
    ReplayItem,
    ThresholdSpec,
    compare_policies,
)


def bench_context_flip(n: int = 120, seed: int = 1) -> None:
    """Regime 1: Context-dependent failure modes where fixed probe order wastes cost on half the runs."""
    rng = random.Random(seed)
    items: list[ReplayItem] = []
    for i in range(n):
        ctx = "aggressive" if i % 2 == 0 else "conservative"
        winner = i % 6 == 0
        if ctx == "aggressive":
            p_a = rng.uniform(0.80, 1.00) if winner else rng.uniform(0.0, 0.45)
            p_b = rng.uniform(0.0, 1.0)
            score = 20.0 + 70.0 * p_a + rng.gauss(0.0, 2.5)
        else:
            p_a = rng.uniform(0.0, 1.0)
            p_b = rng.uniform(0.80, 1.00) if winner else rng.uniform(0.0, 0.45)
            score = 20.0 + 70.0 * p_b + rng.gauss(0.0, 2.5)
        items.append(
            ReplayItem(
                candidate_id=f"c{i:03d}",
                context=ctx,
                target_score=score,
                probe_outputs={"probe_a": p_a, "probe_b": p_b, "full": score},
                probe_costs={"probe_a": 5.0, "probe_b": 5.0, "full": 50.0},
            )
        )

    probes = [
        Probe("probe_a", cost_prior=5.0),
        Probe("probe_b", cost_prior=5.0),
        Probe("full", cost_prior=50.0, is_target=True),
    ]
    tau = ThresholdSpec(mode="top_k", top_k=8)
    reports = compare_policies(
        items,
        probes,
        {
            "always_full": AlwaysFullPolicy(),
            "fixed_A_then_B": FixedCascadePolicy(
                ["probe_a", "probe_b", "full"], use_conformal=True, alpha=0.05, threshold=tau, min_warmup=16
            ),
            "fixed_B_then_A": FixedCascadePolicy(
                ["probe_b", "probe_a", "full"], use_conformal=True, alpha=0.05, threshold=tau, min_warmup=16
            ),
            "adaptive_voi": AdaptiveVOIPolicy(
                alpha=0.05, threshold=tau, min_warmup=16, audit_rate=0.08, context_prior_strength=2.0
            ),
        },
        top_k=5,
        seed=seed,
    )
    print("\n=== Benchmark 1: Context-Flipping Failure Modes (n=120) ===")
    for r in reports:
        print(" ", r.summary_row())
        if r.policy_name == "adaptive_voi":
            print("    learned first probe by context:", r.first_probe_by_context)


def bench_irt_sharded_eval(n: int = 100, seed: int = 2) -> None:
    """Regime 2: Zero-overhead 64-item benchmark sharding (IRT-ordered vs sequential order)."""
    rng = random.Random(seed)
    n_items = 64
    # Simulate 64 benchmark items with varied discrimination (16 dead, 24 noisy, 24 high-discrimination)
    disc = [0.0] * 16 + [0.3] * 24 + [3.0] * 24
    diff = [-6.0] * 8 + [6.0] * 8 + [rng.uniform(-1.0, 1.0) for _ in range(48)]

    outcomes: list[list[float]] = []
    for i in range(n):
        theta = rng.uniform(0.9, 1.6) if (i % 7 == 0) else rng.uniform(-1.5, 0.2)
        row = []
        for j in range(n_items):
            p = 1.0 / (1.0 + math.exp(-(disc[j] * theta - diff[j])))
            row.append(1.0 if rng.random() < p else 0.0)
        outcomes.append(row)

    # Fit IRT shard ordering on first 20 warmup candidates only (strictly causal, zero leakage!)
    splitter = AdaptiveShardSplitter(n_items=64, shard_sizes=(16, 16, 32)).fit(outcomes[:20])
    irt_shards = splitter.shards()
    seq_shards = [list(range(16)), list(range(16, 32)), list(range(32, 64))]

    def _build_items(shards: list[list[int]]) -> list[ReplayItem]:
        out: list[ReplayItem] = []
        for i, row in enumerate(outcomes):
            s1 = 100.0 * sum(row[k] for k in shards[0]) / len(shards[0])
            s2 = 100.0 * sum(row[k] for k in shards[1]) / len(shards[1])
            s3 = 100.0 * sum(row[k] for k in shards[2]) / len(shards[2])
            tot = 100.0 * sum(row) / n_items
            out.append(
                ReplayItem(
                    candidate_id=f"c{i:03d}",
                    context="default",
                    target_score=tot,
                    probe_outputs={"s1": s1, "s2": s2, "s3": s3},
                    probe_costs={"s1": 12.0, "s2": 12.0, "s3": 24.0},
                )
            )
        return out

    probes = [
        Probe("s1", cost_prior=12.0, shard_weight=0.25),
        Probe("s2", cost_prior=12.0, shard_weight=0.25, depends_on=("s1",)),
        Probe("s3", cost_prior=24.0, shard_weight=0.50, depends_on=("s2",)),
    ]
    tau = ThresholdSpec(mode="top_k", top_k=6)
    rep_seq = compare_policies(
        _build_items(seq_shards),
        probes,
        {
            "always_full": AlwaysFullPolicy(),
            "adaptive_seq_shards": AdaptiveVOIPolicy(
                alpha=0.05, threshold=tau, min_warmup=20, audit_rate=0.08, score_bounds=(0.0, 100.0)
            ),
        },
        top_k=5,
        seed=seed,
    )
    rep_irt = compare_policies(
        _build_items(irt_shards),
        probes,
        {
            "adaptive_irt_shards": AdaptiveVOIPolicy(
                alpha=0.05, threshold=tau, min_warmup=20, audit_rate=0.08, score_bounds=(0.0, 100.0)
            ),
        },
        top_k=5,
        seed=seed,
    )
    print("\n=== Benchmark 2: Zero-Overhead 64-Item Sharding (Causal IRT vs Naive Order, n=100) ===")
    for r in rep_seq + rep_irt:
        print(" ", r.summary_row())


def bench_ood_breakthrough_safety(n: int = 100, seed: int = 3) -> None:
    """Regime 3: OOD breakthrough whose cheap proxy looks extreme — tests leverage + new-context protection."""
    rng = random.Random(seed)
    items: list[ReplayItem] = []
    for i in range(n):
        if i == 75:
            # Rare OOD breakthrough in a new regime with extreme proxy value x=-5.0 yet highest true score!
            items.append(
                ReplayItem(
                    candidate_id="ood_winner",
                    context="novel_niche",
                    target_score=96.0,
                    probe_outputs={"proxy": -5.0, "full": 96.0},
                    probe_costs={"proxy": 2.0, "full": 50.0},
                )
            )
            continue
        x = rng.gauss(0.0, 1.0)
        y = 50.0 + 12.0 * x + rng.gauss(0.0, 3.0)
        items.append(
            ReplayItem(
                candidate_id=f"c{i:03d}",
                context="known_niche",
                target_score=y,
                probe_outputs={"proxy": x, "full": y},
                probe_costs={"proxy": 2.0, "full": 50.0},
            )
        )

    probes = [
        Probe("proxy", cost_prior=2.0),
        Probe("full", cost_prior=50.0, is_target=True),
    ]
    tau = ThresholdSpec(mode="top_k", top_k=5)
    reports = compare_policies(
        items,
        probes,
        {
            "always_full": AlwaysFullPolicy(),
            "fixed_no_ood_guard": FixedCascadePolicy(
                ["proxy", "full"], use_conformal=True, alpha=0.05, threshold=tau, min_warmup=15
            ),
            "adaptive_no_lev_no_ctx": AdaptiveVOIPolicy(
                alpha=0.05,
                threshold=tau,
                min_warmup=15,
                audit_rate=0.0,
                protect_new_context=False,
                use_leverage_scaling=False,
            ),
            "adaptive_full_guard": AdaptiveVOIPolicy(
                alpha=0.05,
                threshold=tau,
                min_warmup=15,
                audit_rate=0.10,
                protect_new_context=True,
                use_leverage_scaling=True,
            ),
        },
        top_k=3,
        seed=seed,
    )
    print("\n=== Benchmark 3: OOD Breakthrough Survival (n=100, OOD winner at idx=75) ===")
    for r in reports:
        print(" ", r.summary_row())


if __name__ == "__main__":
    bench_context_flip()
    bench_irt_sharded_eval()
    bench_ood_breakthrough_safety()
