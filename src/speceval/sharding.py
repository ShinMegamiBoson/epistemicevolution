"""IRT / discrimination-ordered benchmark sharding for zero-overhead split-rollout cascades.

Splitting an expensive benchmark (e.g. 64 or 256 problems) into ordered shards
``[shard_1 (16), shard_2 (16), shard_rest (32)]`` ordered by empirical item-total
discrimination packs maximum ranking information into the cheapest first shard while
incurring **0% overhead** on accepted candidates (shards partition the benchmark cleanly
and never re-evaluate already-scored items).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ItemStat:
    """Empirical discrimination and variance statistics for one benchmark item."""

    item_idx: int
    solve_rate: float
    variance: float
    discrimination: float
    priority: float


class AdaptiveShardSplitter:
    """Orders benchmark items by item-total discrimination + variance and partitions into shards.

    Parameters
    ----------
    n_items:
        Total number of items in the benchmark (e.g. 64 or 256).
    shard_sizes:
        Sizes of each sequential shard (must sum to ``n_items``), e.g. ``(16, 16, 32)``.
    """

    def __init__(self, n_items: int, shard_sizes: Sequence[int]) -> None:
        if n_items <= 0:
            raise ValueError("n_items must be > 0")
        sizes = tuple(int(s) for s in shard_sizes)
        if sum(sizes) != n_items or any(s <= 0 for s in sizes):
            raise ValueError(f"shard_sizes {sizes} must be positive and sum to n_items={n_items}")
        self.n_items = n_items
        self.shard_sizes = sizes
        self.item_order: list[int] = list(range(n_items))
        self.item_stats: list[ItemStat] = []

    def fit(self, outcome_matrix: Sequence[Sequence[float]], total_scores: Sequence[float] | None = None) -> AdaptiveShardSplitter:
        """Compute empirical point-biserial item discrimination from an archive outcome matrix.

        Parameters
        ----------
        outcome_matrix:
            Shape ``(n_candidates, n_items)`` binary or continuous per-item scores.
        total_scores:
            Optional candidate target scores (length ``n_candidates``). Defaults to each row's mean.
        """
        n_cands = len(outcome_matrix)
        if n_cands < 3:
            self.item_order = list(range(self.n_items))
            return self

        totals = (
            [float(t) for t in total_scores]
            if total_scores is not None
            else [sum(row) / max(1, len(row)) for row in outcome_matrix]
        )
        t_mean = sum(totals) / n_cands
        t_var = sum((t - t_mean) ** 2 for t in totals) / n_cands
        t_std = math.sqrt(t_var) if t_var > 1e-12 else 1.0

        stats: list[ItemStat] = []
        for j in range(self.n_items):
            col = [float(outcome_matrix[i][j]) for i in range(n_cands)]
            mu = sum(col) / n_cands
            var = sum((x - mu) ** 2 for x in col) / n_cands
            sd = math.sqrt(var)
            if sd <= 1e-9 or t_var <= 1e-12:
                corr = 0.0
            else:
                # Corrected item-total correlation (exclude item j from total if binary/mean)
                cov = sum((col[i] - mu) * (totals[i] - t_mean) for i in range(n_cands)) / n_cands
                corr = cov / (sd * t_std)
            # Prioritize high positive discrimination AND informative non-trivial variance
            # (dead items with solve_rate=0 or 1 have var=0 -> priority=0 -> sent to final shard)
            priority = max(0.0, corr) * math.sqrt(var) + 0.15 * var
            stats.append(ItemStat(item_idx=j, solve_rate=mu, variance=var, discrimination=corr, priority=priority))

        stats.sort(key=lambda st: (-st.priority, st.item_idx))
        self.item_stats = stats
        self.item_order = [st.item_idx for st in stats]
        return self

    def shards(self) -> list[list[int]]:
        """Return the ordered list of item-index shards partitioning ``0..n_items-1``."""
        out: list[list[int]] = []
        pos = 0
        for sz in self.shard_sizes:
            out.append(self.item_order[pos : pos + sz])
            pos += sz
        return out

    def shard_weights(self) -> list[float]:
        """Return exact additive weights ``s / n_items`` summing to ``1.0``."""
        return [sz / self.n_items for sz in self.shard_sizes]
