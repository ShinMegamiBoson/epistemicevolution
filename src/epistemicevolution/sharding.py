"""IRT / discrimination-, diversity-, and cost-aware benchmark sharding for zero-overhead cascades.

Splitting an expensive benchmark (e.g. 64 or 256 problems) into ordered shards
``[shard_1 (16), shard_2 (16), shard_rest (32)]`` ordered by corrected item-total
discrimination, orthogonal residual diversity, and optional per-item cost packs maximum
ranking information per unit cost into the cheapest first shard while incurring **0% overhead**
on accepted candidates (shards partition the benchmark cleanly and never re-evaluate items).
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
    """Orders benchmark items by corrected item-total discrimination, diversity, and cost.

    Parameters
    ----------
    n_items:
        Total number of items in the benchmark (e.g. 64 or 256).
    shard_sizes:
        Sizes of each sequential shard (must sum to ``n_items``), e.g. ``(16, 16, 32)``.
    diversity:
        If ``True`` (default), uses damped greedy orthogonal residual selection so early shards
        cover distinct orthogonal skills rather than redundant duplicate items.
    cost_power:
        Exponent applied when ``item_costs`` is supplied to ``fit()`` (``score / cost**cost_power``).
    """

    def __init__(
        self,
        n_items: int,
        shard_sizes: Sequence[int],
        *,
        diversity: bool = True,
        cost_power: float = 0.75,
        groups: Sequence[str] | None = None,
    ) -> None:
        if n_items <= 0:
            raise ValueError("n_items must be > 0")
        sizes = tuple(int(s) for s in shard_sizes)
        if sum(sizes) != n_items or any(s <= 0 for s in sizes):
            raise ValueError(f"shard_sizes {sizes} must be positive and sum to n_items={n_items}")
        if groups is not None and len(groups) != n_items:
            raise ValueError(f"groups length {len(groups)} != n_items={n_items}")
        self.n_items = n_items
        self.shard_sizes = sizes
        self.diversity = bool(diversity)
        self.cost_power = float(cost_power)
        self.groups: tuple[str, ...] | None = tuple(str(g) for g in groups) if groups is not None else None
        self.item_order: list[int] = list(range(n_items))
        self.item_stats: list[ItemStat] = []

    def fit(
        self,
        outcome_matrix: Sequence[Sequence[float]],
        total_scores: Sequence[float] | None = None,
        *,
        item_costs: Sequence[float] | None = None,
        groups: Sequence[str] | None = None,
    ) -> AdaptiveShardSplitter:
        """Compute empirical corrected item-total discrimination and build causal shard order.

        Parameters
        ----------
        outcome_matrix:
            Shape ``(n_candidates, n_items)`` binary or continuous per-item scores.
        total_scores:
            Optional candidate target scores (length ``n_candidates``). Defaults to each row's mean.
        item_costs:
            Optional per-item latency/token/dollar costs (length ``n_items``). When supplied,
            early shards maximize information gain per unit ``cost ** cost_power``.
        groups:
            Optional per-item stratum/regime labels (length ``n_items``). When supplied,
            early shards pick the highest-IRT items balanced proportionally across all groups
            so ``shard_1`` cannot omit entire benchmark regimes.
        """
        n_cands = len(outcome_matrix)
        eff_groups = tuple(str(g) for g in groups) if groups is not None else self.groups
        if eff_groups is not None and len(eff_groups) != self.n_items:
            raise ValueError(f"groups length {len(eff_groups)} != n_items={self.n_items}")
        if n_cands < 3:
            self.item_order = list(range(self.n_items))
            return self
        if item_costs is not None and len(item_costs) != self.n_items:
            raise ValueError(f"item_costs length {len(item_costs)} != n_items={self.n_items}")

        totals = (
            [float(t) for t in total_scores]
            if total_scores is not None
            else [sum(row) / max(1, len(row)) for row in outcome_matrix]
        )
        t_mean = sum(totals) / n_cands
        cols = [[float(outcome_matrix[i][j]) for i in range(n_cands)] for j in range(self.n_items)]
        col_means = [sum(c) / n_cands for c in cols]
        col_centered = [[x - m for x in c] for c, m in zip(cols, col_means)]
        col_vars = [sum(x * x for x in cc) / n_cands for cc in col_centered]

        stats: list[ItemStat] = []
        marg_prio: list[float] = []
        for j in range(self.n_items):
            # Corrected rest-of-total T_{(-j)} excluding item j to eliminate self-correlation bias
            if total_scores is None and self.n_items > 1:
                rest = [(self.n_items * totals[i] - cols[j][i]) / (self.n_items - 1) for i in range(n_cands)]
            else:
                rest = totals
            r_mean = sum(rest) / n_cands
            r_var = sum((x - r_mean) ** 2 for x in rest) / n_cands
            var = col_vars[j]
            sd = math.sqrt(var)
            if sd <= 1e-9 or r_var <= 1e-12:
                corr = 0.0
            else:
                cov = sum(col_centered[j][i] * (rest[i] - r_mean) for i in range(n_cands)) / n_cands
                corr = cov / (sd * math.sqrt(r_var))
            # Prioritize positive discrimination + informative variance; dead items get 0 -> last shard
            priority = max(0.0, corr) * sd + 0.10 * var
            marg_prio.append(priority)
            stats.append(
                ItemStat(
                    item_idx=j, solve_rate=col_means[j], variance=var, discrimination=corr, priority=priority
                )
            )

        costs = [max(1e-3, float(c)) for c in item_costs] if item_costs is not None else None
        cpow = max(0.0, min(2.0, self.cost_power))

        if not self.diversity or len(self.shard_sizes) <= 1:
            if eff_groups is not None and len(self.shard_sizes) > 1:
                remaining = set(range(self.n_items))
                g_totals: dict[str, int] = {}
                for g in eff_groups:
                    g_totals[g] = g_totals.get(g, 0) + 1
                g_counts: dict[str, int] = {g: 0 for g in g_totals}
                order = []
                while remaining:
                    active_g = {eff_groups[j] for j in remaining}
                    min_frac = min(g_counts[g] / g_totals[g] for g in active_g)
                    elig = [
                        j
                        for j in remaining
                        if (g_counts[eff_groups[j]] / g_totals[eff_groups[j]]) <= min_frac + 1e-12
                    ]
                    best_j = max(
                        elig,
                        key=lambda j: (
                            marg_prio[j] / (costs[j] ** cpow) if costs is not None else marg_prio[j],
                            -j,
                        ),
                    )
                    order.append(best_j)
                    remaining.remove(best_j)
                    g_counts[eff_groups[best_j]] += 1
            elif costs is not None:
                order = [
                    st.item_idx
                    for st in sorted(
                        stats,
                        key=lambda st: (-(st.priority / (costs[st.item_idx] ** cpow)), st.item_idx),
                    )
                ]
            else:
                order = [st.item_idx for st in sorted(stats, key=lambda st: (-st.priority, st.item_idx))]
        else:
            # Damped greedy orthogonal residual selection (optionally stratified across item groups)
            remaining = set(range(self.n_items))
            order = []
            sel_sum = [0.0] * n_cands
            resid = [t - t_mean for t in totals]
            target_greedy = sum(self.shard_sizes[:-1])
            g_totals = {}
            g_counts = {}
            if eff_groups is not None:
                for g in eff_groups:
                    g_totals[g] = g_totals.get(g, 0) + 1
                g_counts = {g: 0 for g in g_totals}

            for n_sel in range(target_greedy):
                if eff_groups is not None:
                    active_g = {eff_groups[j] for j in remaining}
                    min_frac = min(g_counts[g] / g_totals[g] for g in active_g)
                    candidates_j = [
                        j
                        for j in remaining
                        if (g_counts[eff_groups[j]] / g_totals[eff_groups[j]]) <= min_frac + 1e-12
                    ]
                else:
                    candidates_j = list(remaining)

                best_j = -1
                best_score = -1e18
                sel_v = (sum(s * s for s in sel_sum) / n_cands) if n_sel > 0 else 0.0
                for j in candidates_j:
                    cc = col_centered[j]
                    v_j = col_vars[j]
                    if v_j <= 1e-12:
                        gain = 0.0
                    else:
                        dot_r = sum(cc[i] * resid[i] for i in range(n_cands)) / n_cands
                        if n_sel > 0 and sel_v > 1e-12:
                            red_corr = max(
                                0.0,
                                (sum(cc[i] * sel_sum[i] for i in range(n_cands)) / n_cands)
                                / math.sqrt(v_j * sel_v),
                            )
                        else:
                            red_corr = 0.0
                        res_gain = max(0.0, dot_r) / math.sqrt(v_j + 0.05)
                        gain = 0.65 * res_gain + 0.35 * marg_prio[j] * (1.0 - 0.55 * red_corr)
                    score = gain / (costs[j] ** cpow) if costs is not None else gain
                    if score > best_score or (score == best_score and j < best_j):
                        best_score = score
                        best_j = j
                order.append(best_j)
                remaining.remove(best_j)
                if eff_groups is not None:
                    g_counts[eff_groups[best_j]] += 1
                cc_b = col_centered[best_j]
                for i in range(n_cands):
                    sel_sum[i] += cc_b[i]
                v_b = col_vars[best_j]
                if v_b > 1e-12:
                    dot_b = sum(cc_b[i] * resid[i] for i in range(n_cands)) / n_cands
                    coef = 0.65 * (dot_b / (v_b + 0.15))
                    for i in range(n_cands):
                        resid[i] -= coef * cc_b[i]

            rest_sorted = sorted(
                remaining,
                key=lambda j: (
                    -(marg_prio[j] / (costs[j] ** cpow) if costs is not None else marg_prio[j]),
                    j,
                ),
            )
            order.extend(rest_sorted)

        stats.sort(key=lambda st: (-st.priority, st.item_idx))
        self.item_stats = stats
        self.item_order = order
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
