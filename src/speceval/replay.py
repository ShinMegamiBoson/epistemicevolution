"""Counterfactual chronological replay & benchmarking on completed evaluation archives.

Allows zero-cost validation of any SpecEval policy on real historical logs: replays candidates
chronologically one by one, simulates exact probe execution and early exits, and measures
speedup, cost saved, top-K winner recall, Pareto recall, and empirical false-negative rate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .engine import SpecEval
from .policy import CascadePolicy, _required_target_closure
from .types import CascadeResult, Probe, ProbeOutput


@dataclass(frozen=True)
class ReplayItem:
    """One completed historical candidate with all pre-recorded probe outputs & costs."""

    candidate_id: str
    context: str | None
    target_score: float
    probe_outputs: dict[str, float | dict[str, float]]
    probe_costs: dict[str, float]
    initial_features: dict[str, float] | None = None
    pareto_metrics: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ReplayReport:
    """Summary metrics from replaying a policy chronologically over a completed archive."""

    policy_name: str
    n_candidates: int
    total_cost: float
    always_full_cost: float
    speedup_x: float
    cost_saved_pct: float
    early_exits: int
    early_exit_rate_pct: float
    top1_found: bool
    topk_recall: float
    top_k: int
    false_negatives_above_tau: int
    candidates_above_tau_post_warmup: int
    empirical_fnr: float | None
    first_probe_by_context: dict[str, dict[str, int]]
    results: list[CascadeResult]

    def summary_row(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "n": self.n_candidates,
            "cost": round(self.total_cost, 2),
            "full_cost": round(self.always_full_cost, 2),
            "speedup_x": round(self.speedup_x, 2),
            "saved_pct": round(self.cost_saved_pct, 1),
            "exits": self.early_exits,
            "top1_found": self.top1_found,
            f"top{self.top_k}_recall": round(self.topk_recall, 3),
            "empirical_fnr": None if self.empirical_fnr is None else round(self.empirical_fnr, 4),
        }


def replay_archive(
    items: Sequence[ReplayItem],
    probe_specs: Sequence[Probe],
    *,
    policy: CascadePolicy,
    policy_name: str = "policy",
    top_k: int = 3,
    seed: int = 0,
) -> ReplayReport:
    """Chronologically replay a SpecEval policy against pre-recorded ground-truth archive items."""
    # Bind lookup-based callbacks onto cloned Probe definitions
    bound_probes: list[Probe] = []
    for p in probe_specs:
        pname = p.name
        pcost = p.cost_prior

        def _make_fn(name: str, default_cost: float) -> Callable[[ReplayItem, Any], ProbeOutput]:
            def _fn(item: ReplayItem, _state: Any) -> ProbeOutput:
                raw = item.probe_outputs[name]
                vals = raw if isinstance(raw, dict) else {name: float(raw)}
                cost = float(item.probe_costs.get(name, default_cost))
                return ProbeOutput(values=vals, cost=cost)

            return _fn

        bound_probes.append(
            Probe(
                name=p.name,
                fn=_make_fn(pname, pcost),
                cost_prior=p.cost_prior,
                depends_on=p.depends_on,
                is_target=p.is_target,
                shard_weight=p.shard_weight,
                hard_min=p.hard_min,
                hard_max=p.hard_max,
                is_validation=p.is_validation,
                gate_only=p.gate_only,
                description=p.description,
            )
        )

    engine = SpecEval(probes=bound_probes, policy=policy, seed=seed)
    results: list[CascadeResult] = []
    fn_above_tau = 0
    n_above_tau = 0

    for item in items:
        res = engine.evaluate(
            item,
            candidate_id=item.candidate_id,
            context=item.context,
            initial_features=item.initial_features,
        )
        results.append(res)
        if res.threshold is not None and item.target_score >= res.threshold:
            n_above_tau += 1
            if res.exited_early:
                fn_above_tau += 1

    # Compute ground-truth always-full target cost across items (including mandatory depends_on closure)
    req_closure = _required_target_closure({p.name: p for p in probe_specs})
    always_full_cost = sum(sum(float(item.probe_costs.get(tn, 0.0)) for tn in req_closure) for item in items)
    total_cost = sum(r.total_cost for r in results)
    speedup = (always_full_cost / total_cost) if total_cost > 0 else 1.0
    saved_pct = (100.0 * (always_full_cost - total_cost) / always_full_cost) if always_full_cost > 0 else 0.0

    # Top-1 and Top-K recall among candidates that actually completed full evaluation
    truth_ranked = sorted(items, key=lambda it: it.target_score, reverse=True)
    k = min(top_k, len(truth_ranked))
    true_top1 = truth_ranked[0].candidate_id if truth_ranked else None
    true_topk = {it.candidate_id for it in truth_ranked[:k]}
    kept_full = {r.candidate_id for r in results if not r.exited_early}

    top1_found = true_top1 in kept_full if true_top1 is not None else True
    topk_recall = (len(true_topk & kept_full) / max(1, len(true_topk))) if true_topk else 1.0

    st = engine.stats()
    return ReplayReport(
        policy_name=policy_name,
        n_candidates=len(items),
        total_cost=total_cost,
        always_full_cost=always_full_cost,
        speedup_x=speedup,
        cost_saved_pct=saved_pct,
        early_exits=sum(1 for r in results if r.exited_early),
        early_exit_rate_pct=round(100.0 * sum(1 for r in results if r.exited_early) / max(1, len(items)), 2),
        top1_found=top1_found,
        topk_recall=topk_recall,
        top_k=k,
        false_negatives_above_tau=fn_above_tau,
        candidates_above_tau_post_warmup=n_above_tau,
        empirical_fnr=(fn_above_tau / n_above_tau) if n_above_tau > 0 else None,
        first_probe_by_context=st["first_probe_by_context"],
        results=results,
    )


def compare_policies(
    items: Sequence[ReplayItem],
    probe_specs: Sequence[Probe],
    policies: dict[str, CascadePolicy],
    *,
    top_k: int = 3,
    seed: int = 0,
) -> list[ReplayReport]:
    """Run multiple policies chronologically on identical items for apples-to-apples comparison."""
    return [
        replay_archive(items, probe_specs, policy=pol, policy_name=name, top_k=top_k, seed=seed)
        for name, pol in policies.items()
    ]
