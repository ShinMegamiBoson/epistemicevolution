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
