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
    assert shard1_high_signal >= 13, f"Expected >=13/16 high-signal items in shard 1, got {shard1_high_signal}"

    # Dead items (0..31) should be relegated to the final shard!
    dead_in_shard1 = sum(1 for idx in shards[0] if idx < 32)
    assert dead_in_shard1 == 0
