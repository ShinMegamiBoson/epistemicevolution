"""Tests for IRT / discrimination-ordered benchmark sharding."""

from __future__ import annotations

import random

from speceval.sharding import AdaptiveShardSplitter


def test_shard_splitter_prioritizes_discriminative_items_and_demotes_dead_items() -> None:
    rng = random.Random(99)
    n_items = 64
    n_cands = 40

    # Items 0..15: dead always-0; 16..31: dead always-1; 32..47: pure noise; 48..63: high-signal anchor items
    matrix: list[list[float]] = []
    for _ in range(n_cands):
        skill = rng.gauss(0.0, 1.0)
        row = []
        for j in range(n_items):
            if j < 16:
                row.append(0.0)
            elif j < 32:
                row.append(1.0)
            elif j < 48:
                row.append(1.0 if rng.random() < 0.5 else 0.0)
            else:
                # Strongly correlated with latent skill
                p = 1.0 / (1.0 + pow(2.718281828, -2.5 * skill))
                row.append(1.0 if rng.random() < p else 0.0)
        matrix.append(row)

    splitter = AdaptiveShardSplitter(n_items=64, shard_sizes=(16, 16, 32)).fit(matrix)
    shards = splitter.shards()
    weights = splitter.shard_weights()

    assert [len(s) for s in shards] == [16, 16, 32]
    assert sorted(idx for s in shards for idx in s) == list(range(64))
    assert abs(sum(weights) - 1.0) < 1e-12

    # High-signal anchor items (48..63) should dominate Shard 1!
    shard1_high_signal = sum(1 for idx in shards[0] if idx >= 48)
    assert shard1_high_signal >= 13, (
        f"Expected >=13/16 high-signal items in shard 1, got {shard1_high_signal}"
    )

    # Dead items (0..31) should be relegated to the final shard!
    dead_in_shard1 = sum(1 for idx in shards[0] if idx < 32)
    assert dead_in_shard1 == 0


def test_shard_splitter_diversity_covers_orthogonal_skills_over_duplicates() -> None:
    """Diversity-aware sharding must include orthogonal Skill B in shard 1 instead of packing
    only redundant Skill A duplicates."""
    rng = random.Random(808)
    n_items = 48  # 36 Skill-A duplicates + 12 orthogonal Skill-B items
    matrix: list[list[float]] = []
    for i in range(30):
        theta_a = rng.uniform(0.8, 1.4) if i % 3 != 0 else rng.uniform(-1.5, -0.5)
        theta_b = rng.uniform(0.8, 1.4) if i % 2 == 0 else rng.uniform(-1.8, -0.6)
        row = []
        for j in range(n_items):
            th = theta_a if j < 36 else theta_b
            p = 1.0 / (1.0 + pow(2.718281828, -2.8 * th))
            row.append(1.0 if rng.random() < p else 0.0)
        matrix.append(row)

    div_shards = (
        AdaptiveShardSplitter(n_items=48, shard_sizes=(12, 12, 24), diversity=True).fit(matrix).shards()
    )
    marg_shards = (
        AdaptiveShardSplitter(n_items=48, shard_sizes=(12, 12, 24), diversity=False).fit(matrix).shards()
    )
    div_b = sum(1 for idx in div_shards[0] if idx >= 36)
    marg_b = sum(1 for idx in marg_shards[0] if idx >= 36)
    assert div_b >= 2, f"Expected diversity sharding to cover Skill B in shard 1, got {div_b}"
    assert div_b >= marg_b


def test_shard_splitter_cost_aware_prefers_fast_informative_items() -> None:
    """When item_costs is passed, shard 1 must favor fast high-discrimination items over slow ones."""
    rng = random.Random(909)
    n_items = 40  # 0..19 slow (15s) high-disc; 20..39 fast (1s) high-disc
    costs = [15.0] * 20 + [1.0] * 20
    matrix: list[list[float]] = []
    for _ in range(32):
        th = rng.gauss(0.0, 1.2)
        p = 1.0 / (1.0 + pow(2.718281828, -2.5 * th))
        matrix.append([1.0 if rng.random() < p else 0.0 for _ in range(n_items)])

    s_cost = (
        AdaptiveShardSplitter(n_items=40, shard_sizes=(10, 10, 20)).fit(matrix, item_costs=costs).shards()
    )
    fast_in_s1 = sum(1 for idx in s_cost[0] if idx >= 20)
    assert fast_in_s1 >= 9, f"Expected >=9/10 fast items in cost-aware shard 1, got {fast_in_s1}"


def test_shard_splitter_group_stratification_covers_all_regimes_in_shard1() -> None:
    """When groups is passed, shard 1 must cover every regime proportionally while still
    selecting the most discriminative items inside each regime."""
    rng = random.Random(2026)
    regimes = ["reg_a", "reg_b", "reg_c", "reg_d", "reg_e"]
    n_per = 12
    n_items = len(regimes) * n_per
    groups = [r for r in regimes for _ in range(n_per)]

    # Regimes A & B dominate Gen-0 spread; C/D/E have weaker Gen-0 signal (would be omitted without groups)
    matrix: list[list[float]] = []
    for _ in range(24):
        latent = rng.gauss(0.0, 1.0)
        row: list[float] = []
        for r_idx in range(len(regimes)):
            strength = 2.8 if r_idx < 2 else 0.55
            for k in range(n_per):
                # Last 4 items of each regime are sharpest within that regime
                item_boost = 1.6 if k >= 8 else 0.3
                val = strength * item_boost * latent + rng.gauss(0.0, 0.7)
                row.append(val)
        matrix.append(row)

    unstrat = AdaptiveShardSplitter(n_items=n_items, shard_sizes=(10, 15, 35)).fit(matrix)
    strat_div = AdaptiveShardSplitter(n_items=n_items, shard_sizes=(10, 15, 35), groups=groups).fit(matrix)
    strat_marg = AdaptiveShardSplitter(n_items=n_items, shard_sizes=(10, 15, 35), diversity=False).fit(
        matrix, groups=groups
    )

    s1_unstrat_regs = {groups[i] for i in unstrat.shards()[0]}
    assert len(s1_unstrat_regs) < len(regimes), "Unstratified fixture should omit weak Gen-0 regimes"

    for splitter in (strat_div, strat_marg):
        shards = splitter.shards()
        assert [len(s) for s in shards] == [10, 15, 35]
        assert sorted(idx for s in shards for idx in s) == list(range(n_items))
        counts: dict[str, int] = {}
        for idx in shards[0]:
            g = groups[idx]
            counts[g] = counts.get(g, 0) + 1
        # Every one of the 5 regimes gets exactly 2 items in shard_1 (10 / 5 = 2)
        assert counts == {r: 2 for r in regimes}, f"Expected balanced 2/regime in shard_1, got {counts}"
        # Within each regime, high-signal items (offset >= 8) should dominate shard_1
        sharp_in_s1 = sum(1 for idx in shards[0] if (idx % n_per) >= 8)
        assert sharp_in_s1 >= 8, f"Expected >=8/10 sharp within-regime items, got {sharp_in_s1}"
