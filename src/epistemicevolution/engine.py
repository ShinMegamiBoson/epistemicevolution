"""Main SpecEval orchestrator supporting both callback execution and sans-I/O distributed workers."""

from __future__ import annotations

import json
import math
import random
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .asi import format_asi
from .conformal import ConformalSurrogate
from .policy import AdaptiveVOIPolicy, CascadePolicy, ThresholdSpec, _required_target_closure
from .types import (
    CascadeResult,
    EvaluationRecord,
    Probe,
    ProbeOutput,
    ProbeState,
    StepAction,
    StepTrace,
    normalize_probe_output,
)


@dataclass
class EvalSession:
    """Mutable session object for sans-I/O distributed orchestration (Modal, Ray, Slurm, async)."""

    state: ProbeState
    steps: list[StepTrace] = field(default_factory=list)
    total_cost: float = 0.0
    hard_failed: bool = False
    invalid: bool = False
    hard_failed_probes: list[str] = field(default_factory=list)
    exited_early: bool = False
    accepted_early: bool = False
    audited: bool = False
    would_have_exited_at: str | None = None
    exit_stage: str | None = None
    exit_reason: str = ""
    last_pred: float | None = None
    last_lcb: float | None = None
    last_ucb: float | None = None
    last_tau: float | None = None
    finished: bool = False
    _pending_action: StepAction | None = None


class SpecEval:
    """Speculative evaluation cascade engine with adaptive probe ordering & conformal early exit.

    Supports two clean modes:
    1. **Direct callback mode:** ``res = se.evaluate(candidate, context="my_niche")``
    2. **Sans-I/O distributed mode** (for remote GPU workers like Modal/Ray):
       ``sess = se.start("cand_1", context="my_niche")`` ->
       loop ``act = se.next_action(sess)`` -> execute ``act.probe_name`` remotely ->
       ``se.record_probe(sess, act.probe_name, raw_output, cost=elapsed_s)`` ->
       ``res = se.finish(sess)``.
    """

    def __init__(
        self,
        probes: Sequence[Probe],
        *,
        policy: CascadePolicy | None = None,
        alpha: float = 0.05,
        threshold: ThresholdSpec | None = None,
        min_warmup: int = 12,
        audit_rate: float = 0.10,
        protect_new_context: bool = True,
        score_bounds: tuple[float, float] | None = None,
        cost_ema_alpha: float = 0.25,
        seed: int = 0,
    ) -> None:
        if not probes:
            raise ValueError("SpecEval requires at least one Probe")
        self.probes: dict[str, Probe] = {}
        for p in probes:
            if p.name in self.probes:
                raise ValueError(f"Duplicate probe name: {p.name!r}")
            self.probes[p.name] = p

        # Validate DAG dependencies & target definition
        for p in self.probes.values():
            if p.is_validation and (p.is_target or p.shard_weight is not None):
                raise ValueError(f"Validation probe '{p.name}' cannot be a target or shard probe")
            for dep in p.depends_on:
                if dep not in self.probes:
                    raise ValueError(f"Probe '{p.name}' depends on unknown probe '{dep}'")
        self._check_acyclic()

        shard_probes = [p for p in self.probes.values() if p.shard_weight is not None]
        target_probes = [p for p in self.probes.values() if p.is_target]
        if shard_probes and target_probes:
            raise ValueError(
                "Use either additive shard probes (shard_weight) OR explicit is_target=True probe, not both"
            )
        if not shard_probes and len(target_probes) != 1:
            raise ValueError(
                f"Expected exactly one probe with is_target=True (or >=1 shard_weight probes); found {len(target_probes)}"
            )

        if score_bounds is not None:
            b_lo, b_hi = float(score_bounds[0]), float(score_bounds[1])
            if not (math.isfinite(b_lo) and math.isfinite(b_hi) and b_lo < b_hi):
                raise ValueError(f"score_bounds must be finite (lo, hi) with lo < hi, got {score_bounds!r}")
            score_bounds = (b_lo, b_hi)

        self.policy: CascadePolicy = policy or AdaptiveVOIPolicy(
            alpha=alpha,
            threshold=threshold or ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=min_warmup,
            audit_rate=audit_rate,
            protect_new_context=protect_new_context,
            score_bounds=score_bounds,
        )
        # Propagate score_bounds passed to SpecEval(...) onto an explicitly supplied policy if unset,
        # and retain effective score_bounds on the engine for shard/target range validation.
        if (
            score_bounds is not None
            and policy is not None
            and hasattr(self.policy, "score_bounds")
            and getattr(self.policy, "score_bounds", None) is None
        ):
            self.policy.score_bounds = score_bounds  # type: ignore[attr-defined]
        self.score_bounds: tuple[float, float] | None = (
            score_bounds if score_bounds is not None else getattr(self.policy, "score_bounds", None)
        )
        self.cost_ema_alpha = float(cost_ema_alpha)
        self.cost_estimates: dict[str, float] = {p.name: float(p.cost_prior) for p in self.probes.values()}
        self.records: list[EvaluationRecord] = []
        self.results: list[CascadeResult] = []
        self._rng = random.Random(seed)
        self._seq_counter = 0

        # Tracking learned probe orders per context and dynamically proposed probes
        self._first_probe_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._retired_probes: set[str] = set()
        self._probe_trials_remaining: dict[str, int] = {}

    def register_probe(self, probe: Probe, *, trial_budget: int = 8) -> None:
        """Dynamically register a new (e.g. model-proposed) draft probe mid-run.

        Gives the probe up to ``trial_budget`` labeled calibration runs so it can earn real
        ``(probe, target)`` pairs before competing head-to-head in ``AdaptiveVOIPolicy``.
        """
        if probe.name in self.probes:
            raise ValueError(f"Probe '{probe.name}' is already registered")
        if probe.is_target or probe.shard_weight is not None:
            raise ValueError(
                "Dynamically registered probes must be auxiliary screening probes (is_target=False, shard_weight=None)"
            )
        for dep in probe.depends_on:
            if dep not in self.probes:
                raise ValueError(f"Probe '{probe.name}' depends on unknown probe '{dep}'")
        self.probes[probe.name] = probe
        try:
            self._check_acyclic()
        except ValueError:
            self.probes.pop(probe.name, None)
            raise
        self.cost_estimates[probe.name] = float(probe.cost_prior)
        self._probe_trials_remaining[probe.name] = max(0, int(trial_budget))

    def retire_probe(self, probe_name: str) -> None:
        """Soft-retire an auxiliary probe so it is no longer scheduled (archive history preserved)."""
        if probe_name not in self.probes:
            raise ValueError(f"Unknown probe: {probe_name!r}")
        p = self.probes[probe_name]
        if p.is_target or p.shard_weight is not None:
            raise ValueError(f"Cannot retire target/shard probe '{probe_name}'")
        self._retired_probes.add(probe_name)
        self._probe_trials_remaining.pop(probe_name, None)

    def backfill_probe(
        self,
        probe_name: str,
        values_by_candidate_id: dict[str, float | dict[str, float]],
        *,
        default_cost: float | None = None,
        in_sample: bool = True,
    ) -> int:
        """Retroactively populate a newly registered probe on past archive records.

        By default (``in_sample=True``), backfilled rows are tagged in ``EvaluationRecord.in_sample_probes``
        and excluded from conformal quantile/R^2 calibration while keeping ``trial_budget`` intact.
        This prevents post-selection overfitting when an LLM synthesizes a dynamic probe from
        ``surrogate_blindspots()`` and backfills it onto the exact archive records it was designed
        to explain. Pass ``in_sample=False`` only for exogenous, pre-specified metrics computed
        independently of archive scores.
        """
        if probe_name not in self.probes:
            raise ValueError(f"Unknown probe: {probe_name!r}")
        cost_val = float(default_cost if default_cost is not None else self.cost_estimates[probe_name])
        updated_labeled = 0
        updated_total = 0
        for rec in self.records:
            if rec.candidate_id not in values_by_candidate_id:
                continue
            out = normalize_probe_output(probe_name, values_by_candidate_id[rec.candidate_id])
            if len(out.values) == 1 and probe_name in out.values:
                scalar = out.values[probe_name]
                rec.features[probe_name] = scalar
            else:
                scalar = (
                    out.values[probe_name] if probe_name in out.values else next(iter(out.values.values()))
                )
                for k, v in out.values.items():
                    fkey = k if k == probe_name or k.startswith(f"{probe_name}.") else f"{probe_name}.{k}"
                    rec.features[fkey] = v
            rec.probe_scalars[probe_name] = scalar
            rec.probe_costs.setdefault(probe_name, cost_val)
            if in_sample:
                if probe_name not in rec.in_sample_probes:
                    rec.in_sample_probes.append(probe_name)
            elif probe_name in rec.in_sample_probes:
                rec.in_sample_probes.remove(probe_name)
            updated_total += 1
            if rec.target_score is not None and not rec.invalid:
                updated_labeled += 1
        if not in_sample and probe_name in self._probe_trials_remaining:
            self._probe_trials_remaining[probe_name] = max(
                0, self._probe_trials_remaining[probe_name] - updated_labeled
            )
        return updated_total

    def surrogate_blindspots(self, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return completed candidates where existing screening probes most mispredicted true score.

        Feed this output to a reflection LLM so it can inspect what failure mode slipped past
        existing cheap probes (``false_pass``) or what winner looked weak (``surprise_winner``)
        and propose a new draft probe via ``register_probe()``.
        """
        full_recs = [r for r in self.records if not r.invalid and r.target_score is not None]
        if len(full_recs) < 4:
            return []
        aux_names = {
            p.name
            for p in self.probes.values()
            if not p.is_target
            and p.shard_weight is None
            and not p.gate_only
            and not p.is_validation
            and p.name not in self._retired_probes
        }
        keys = sorted(
            {k for r in full_recs for k in r.features if k in aux_names or k.split(".", 1)[0] in aux_names}
        )
        if not keys:
            return []
        surr = ConformalSurrogate(keys).fit(full_recs)
        active_keys = surr.feature_keys
        if surr.n_samples < 4 or not active_keys:
            return []
        spots: list[dict[str, Any]] = []
        for r in full_recs:
            if not all(k in r.features and math.isfinite(r.features[k]) for k in active_keys):
                continue
            iv = surr.predict(r.features)
            err = float(r.target_score) - iv.predicted  # type: ignore[arg-type]
            obs_feats = {
                k: round(r.features[k], 5) for k in keys if k in r.features and math.isfinite(r.features[k])
            }
            spots.append(
                {
                    "candidate_id": r.candidate_id,
                    "context": r.context,
                    "true_score": round(float(r.target_score), 4),  # type: ignore[arg-type]
                    "predicted_score": round(iv.predicted, 4),
                    "error": round(err, 4),
                    "abs_error": round(abs(err), 4),
                    "kind": "false_pass" if err < 0 else "surprise_winner",
                    "observed_features": obs_feats,
                }
            )
        spots.sort(key=lambda s: -s["abs_error"])
        return spots[:top_k]

    def probe_leaderboard(self) -> list[dict[str, Any]]:
        """Rank all registered screening probes by out-of-sample analytical LOO R^2 and R^2 per unit cost."""
        full_recs = [r for r in self.records if not r.invalid and r.target_score is not None]
        rows: list[dict[str, Any]] = []
        for p in self.probes.values():
            if p.is_target:
                continue
            keys = sorted(
                {k for r in full_recs for k in r.features if k == p.name or k.startswith(f"{p.name}.")}
            )
            surr = (
                ConformalSurrogate(keys, exclude_in_sample=True).fit(full_recs)
                if keys
                else ConformalSurrogate([])
            )
            c_est = self.cost_estimates.get(p.name, p.cost_prior)
            r2 = surr.loo_r2 if surr.n_samples >= 4 else 0.0
            n_in_sample = sum(1 for r in full_recs if p.name in r.in_sample_probes)
            row: dict[str, Any] = {
                "probe": p.name,
                "is_shard": p.shard_weight is not None,
                "gate_only": p.gate_only,
                "is_validation": p.is_validation,
                "retired": p.name in self._retired_probes,
                "trials_remaining": self._probe_trials_remaining.get(p.name, 0),
                "n_labeled": surr.n_samples,
                "n_in_sample": n_in_sample,
                "cost": round(c_est, 4),
                "loo_r2": round(r2, 4),
                "r2_per_cost": round(r2 / max(1e-6, c_est), 5),
            }
            if n_in_sample > 0 and keys:
                surr_all = ConformalSurrogate(keys, exclude_in_sample=False).fit(full_recs)
                row["in_sample_r2"] = round(surr_all.loo_r2 if surr_all.n_samples >= 4 else 0.0, 4)
            rows.append(row)
        rows.sort(key=lambda r: (-r["r2_per_cost"], -r["loo_r2"]))
        return rows

    def _check_acyclic(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(name: str) -> None:
            if name in visiting:
                raise ValueError(f"Cycle detected in probe dependencies involving '{name}'")
            if name in visited:
                return
            visiting.add(name)
            for dep in self.probes[name].depends_on:
                dfs(dep)
            visiting.remove(name)
            visited.add(name)

        for n in self.probes:
            dfs(n)

    def _full_cost_estimate_from_costs(self, measured: dict[str, float] | None = None) -> float:
        """Estimate full required target/shard closure cost using measured costs where available."""
        req = _required_target_closure(self.probes)
        obs = measured or {}
        return sum(
            obs[name] if name in obs else self.cost_estimates[name]
            for name in req
            if name in obs or name in self.cost_estimates
        )

    def _full_cost_estimate(self, state: ProbeState | None = None) -> float:
        """Estimate full target verification cost (required target/shard closure).

        Uses exact measured costs from ``state.probe_costs`` for required probes that actually
        ran on this candidate, and falls back to online EMA ``cost_estimates`` only for
        required probes skipped by an early exit or early accept. This prevents lagging EMA
        estimates from fabricating savings on full evaluations or distorting variable-cost runs.
        """
        return self._full_cost_estimate_from_costs(state.probe_costs if state is not None else None)

    def _compute_target_score(self, state: ProbeState) -> float | None:
        shards = [p for p in self.probes.values() if p.shard_weight is not None]
        if shards:
            if all(p.name in state.probe_scalars for p in shards):
                tot_w = sum(float(p.shard_weight or 0.0) for p in shards)
                return sum(float(p.shard_weight or 0.0) * state.probe_scalars[p.name] for p in shards) / tot_w
            return None
        for p in self.probes.values():
            if p.is_target and p.name in state.probe_scalars:
                return state.probe_scalars[p.name]
        return None

    # ------------------------------------------------------------------
    # Sans-I/O Distributed Step API
    # ------------------------------------------------------------------

    def start(
        self,
        candidate_id: str | None = None,
        *,
        context: str | None = None,
        model: str | None = None,
        initial_features: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> EvalSession:
        """Start a new evaluation session (sans-I/O mode)."""
        self._seq_counter += 1
        cid = candidate_id or f"cand_{self._seq_counter:04d}"
        meta_copy = dict(meta or {})
        if model is not None:
            meta_copy.setdefault("model", model)
        st = ProbeState(
            candidate_id=cid,
            context=context,
            features={str(k): float(v) for k, v in (initial_features or {}).items()},
            meta=meta_copy,
        )
        return EvalSession(state=st)

    def next_action(self, session: EvalSession) -> StepAction:
        """Ask the policy what to do next: run a specific probe or finish."""
        if session.finished:
            return StepAction(kind="finish", decision="complete", reason="session already finished")

        # If target is already complete, finish immediately
        if self._compute_target_score(session.state) is not None:
            act = StepAction(
                kind="finish",
                decision="complete",
                reason="target evaluation complete",
                predicted_score=session.last_pred,
                lcb=session.last_lcb,
                ucb=session.last_ucb,
                threshold=session.last_tau,
            )
            session._pending_action = act
            return act

        # If candidate was invalidated or a hard fail already fired, finish immediately
        if session.invalid or session.hard_failed:
            act = StepAction(
                kind="finish",
                decision="invalid_exit" if session.invalid else "hard_exit",
                reason=session.exit_reason,
                predicted_score=session.last_pred,
                lcb=session.last_lcb,
                ucb=session.last_ucb,
                threshold=session.last_tau,
            )
            session._pending_action = act
            return act

        active_probes = {k: v for k, v in self.probes.items() if k not in self._retired_probes}

        # Cold-start trial calibration for newly registered dynamic probes
        done_set = set(session.state.completed_probes)
        for pname, rem_trials in self._probe_trials_remaining.items():
            if rem_trials > 0 and pname in active_probes and pname not in done_set:
                p = active_probes[pname]
                if all(dep in done_set for dep in p.depends_on):
                    act = StepAction(
                        kind="run_probe",
                        probe_name=pname,
                        decision="continue",
                        reason=f"calibrating newly registered probe '{pname}' ({rem_trials} trials left)",
                        predicted_score=session.last_pred,
                        lcb=session.last_lcb,
                        ucb=session.last_ucb,
                        threshold=session.last_tau,
                    )
                    session._pending_action = act
                    return act

        act, interval, tau, triggered_audit = self.policy.decide(
            session.state,
            active_probes,
            self.records,
            self.cost_estimates,
            already_audited=session.audited,
            rng=self._rng,
        )
        if interval is not None:
            session.last_pred = interval.predicted
            session.last_lcb = interval.lcb
            session.last_ucb = interval.ucb
        if tau is not None:
            session.last_tau = tau

        if triggered_audit:
            session.audited = True
            session.would_have_exited_at = (
                session.state.completed_probes[-1] if session.state.completed_probes else None
            )
            if session.steps:
                last = session.steps[-1]
                session.steps[-1] = StepTrace(
                    probe=last.probe,
                    values=last.values,
                    cost=last.cost,
                    predicted_score=session.last_pred,
                    lcb=session.last_lcb,
                    ucb=session.last_ucb,
                    threshold=session.last_tau,
                    decision="audit_continue",
                    reason="selected for audit verification",
                )

        if act.kind == "finish":
            if act.decision == "early_exit":
                session.exited_early = True
                session.exit_stage = (
                    session.state.completed_probes[-1] if session.state.completed_probes else None
                )
                session.exit_reason = act.reason
                if session.steps:
                    last = session.steps[-1]
                    session.steps[-1] = StepTrace(
                        probe=last.probe,
                        values=last.values,
                        cost=last.cost,
                        predicted_score=act.predicted_score,
                        lcb=act.lcb,
                        ucb=act.ucb,
                        threshold=act.threshold,
                        decision="early_exit",
                        reason=act.reason,
                    )
            elif act.decision == "early_accept":
                session.accepted_early = True
                session.exit_stage = (
                    session.state.completed_probes[-1] if session.state.completed_probes else None
                )
                session.exit_reason = act.reason
                if session.steps:
                    last = session.steps[-1]
                    session.steps[-1] = StepTrace(
                        probe=last.probe,
                        values=last.values,
                        cost=last.cost,
                        predicted_score=act.predicted_score,
                        lcb=act.lcb,
                        ucb=act.ucb,
                        threshold=act.threshold,
                        decision="early_accept",
                        reason=act.reason,
                    )
            else:
                session.exit_reason = act.reason

        session._pending_action = act
        return act

    def record_probe(
        self,
        session: EvalSession,
        probe_name: str,
        raw_output: Any,
        *,
        cost: float | None = None,
    ) -> ProbeOutput:
        """Record the output and measured cost of a probe into the session."""
        if probe_name not in self.probes:
            raise ValueError(f"Unknown probe: {probe_name!r}")
        probe = self.probes[probe_name]
        out = normalize_probe_output(probe_name, raw_output)
        measured_cost = float(
            cost
            if cost is not None
            else (out.cost if out.cost is not None else self.cost_estimates[probe_name])
        )
        measured_cost = max(0.0, measured_cost)

        # Populate state features & scalar summary
        st = session.state
        if not st.completed_probes:
            self._first_probe_counts[st.context or "default"][probe_name] += 1
        st.completed_probes.append(probe_name)
        st.probe_costs[probe_name] = measured_cost
        session.total_cost += measured_cost
        st.meta.update(out.meta)

        if not out.values:
            scalar = float("nan")
        elif len(out.values) == 1 and probe_name in out.values:
            scalar = out.values[probe_name]
            st.features[probe_name] = scalar
        else:
            # First entry serves as primary scalar unless probe_name itself is present
            scalar = out.values[probe_name] if probe_name in out.values else next(iter(out.values.values()))
            for k, v in out.values.items():
                fkey = k if k == probe_name or k.startswith(f"{probe_name}.") else f"{probe_name}.{k}"
                st.features[fkey] = v
        st.probe_scalars[probe_name] = scalar

        # Check explicit invalidity, hard failure, out-of-bounds target/shard sentinels, or hard_min/hard_max
        hard_reason = ""
        oob_invalid = False
        if out.invalid:
            hard_reason = out.fail_reason or f"candidate invalidated by probe '{probe_name}'"
        elif out.failed:
            hard_reason = out.fail_reason or f"probe '{probe_name}' reported hard failure"
        elif not math.isfinite(scalar):
            hard_reason = f"probe '{probe_name}' produced non-finite value {scalar}"
        elif (
            (probe.is_target or probe.shard_weight is not None)
            and self.score_bounds is not None
            and (scalar < self.score_bounds[0] - 1e-9 or scalar > self.score_bounds[1] + 1e-9)
        ):
            b_lo, b_hi = self.score_bounds
            oob_invalid = True
            hard_reason = (
                f"target/shard probe '{probe_name}' value {scalar:.4g} outside configured "
                f"score_bounds [{b_lo:.4g}, {b_hi:.4g}]"
            )
            warnings.warn(
                f"SpecEval invalidated candidate '{st.candidate_id}': {hard_reason}. "
                "Report crashes with ProbeOutput(invalid=True, fail_reason=...) instead of sentinel scores.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif probe.hard_min is not None and scalar < probe.hard_min:
            hard_reason = f"hard_min violated on '{probe_name}': {scalar:.4g} < {probe.hard_min:.4g}"
        elif probe.hard_max is not None and scalar > probe.hard_max:
            hard_reason = f"hard_max violated on '{probe_name}': {scalar:.4g} > {probe.hard_max:.4g}"

        is_invalid = bool(out.invalid) or oob_invalid or (bool(hard_reason) and probe.is_validation)

        # Online cost EMA update (skip instant invalid/syntax crashes so probe cost priors stay honest)
        if measured_cost > 0 and not is_invalid:
            prev = self.cost_estimates[probe_name]
            self.cost_estimates[probe_name] = (
                1.0 - self.cost_ema_alpha
            ) * prev + self.cost_ema_alpha * measured_cost

        if is_invalid:
            decision = "invalid_exit"
            session.invalid = True
            session.hard_failed = True
            session.exited_early = False
            session.exit_stage = probe_name
            session.exit_reason = hard_reason
            session.hard_failed_probes.append(probe_name)
        elif hard_reason:
            decision = "hard_exit"
            session.hard_failed = True
            session.exited_early = True
            session.exit_stage = probe_name
            session.exit_reason = hard_reason
            session.hard_failed_probes.append(probe_name)
        else:
            decision = "continue"

        session.steps.append(
            StepTrace(
                probe=probe_name,
                values=out.values,
                cost=measured_cost,
                decision=decision,  # type: ignore[arg-type]
                reason=hard_reason,
            )
        )
        return out

    def finish(self, session: EvalSession) -> CascadeResult:
        """Finalize session, commit to archive (with inverse-propensity audit weight), and return CascadeResult."""
        if session.finished:
            raise RuntimeError("EvalSession is already finished")
        session.finished = True
        st = session.state
        target_score = None if session.invalid else self._compute_target_score(st)
        if session.invalid:
            # Unrunnable/invalid candidates could not have completed full eval -> zero phantom savings
            full_cost = session.total_cost
            cost_saved = 0.0
        else:
            full_cost = self._full_cost_estimate(st)
            cost_saved = max(0.0, full_cost - session.total_cost)

        # Horvitz-Thompson importance weight for audited exits so conformal quantiles stay shift-unbiased
        audit_rate = getattr(self.policy, "audit_rate", 0.0)
        if session.audited and audit_rate > 0.0:
            audit_weight = min(20.0, 1.0 / audit_rate)
        else:
            audit_weight = 1.0

        exit_reason = session.exit_reason or ("complete" if target_score is not None else "")
        rec = EvaluationRecord(
            candidate_id=st.candidate_id,
            context=st.context,
            features=dict(st.features),
            probe_scalars=dict(st.probe_scalars),
            probe_costs=dict(st.probe_costs),
            target_score=target_score,
            exited_early=session.exited_early,
            audited=session.audited,
            audit_weight=audit_weight,
            would_have_exited_at=session.would_have_exited_at,
            hard_failed_probes=list(session.hard_failed_probes),
            accepted_early=session.accepted_early,
            invalid=session.invalid,
            full_cost_estimate=full_cost,
            threshold=session.last_tau,
            exit_stage=session.exit_stage,
            exit_reason=exit_reason,
            probe_order=list(st.completed_probes),
        )
        self.records.append(rec)
        if target_score is not None:
            for pname in st.completed_probes:
                if self._probe_trials_remaining.get(pname, 0) > 0:
                    self._probe_trials_remaining[pname] -= 1

        res = CascadeResult(
            candidate_id=st.candidate_id,
            context=st.context,
            score=target_score,
            predicted_score=session.last_pred,
            lcb=session.last_lcb,
            ucb=session.last_ucb,
            threshold=session.last_tau,
            exited_early=session.exited_early,
            accepted_early=session.accepted_early,
            hard_failed=session.hard_failed,
            invalid=session.invalid,
            audited=session.audited,
            would_have_exited_at=session.would_have_exited_at,
            exit_stage=session.exit_stage,
            exit_reason=exit_reason,
            total_cost=session.total_cost,
            full_cost_estimate=full_cost,
            cost_saved=cost_saved,
            features=dict(st.features),
            probe_scalars=dict(st.probe_scalars),
            probe_order=list(st.completed_probes),
            steps=list(session.steps),
            meta=dict(st.meta),
        )
        self.results.append(res)
        return res

    # ------------------------------------------------------------------
    # Direct Callback Execution API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        candidate: Any,
        *,
        candidate_id: str | None = None,
        context: str | None = None,
        model: str | None = None,
        initial_features: dict[str, float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> CascadeResult:
        """Evaluate a single candidate adaptively using Probe.fn callbacks."""
        sess = self.start(
            candidate_id=candidate_id,
            context=context,
            model=model,
            initial_features=initial_features,
            meta=meta,
        )
        while True:
            action = self.next_action(sess)
            if action.kind == "finish":
                break
            assert action.probe_name is not None
            probe = self.probes[action.probe_name]
            if probe.fn is None:
                raise RuntimeError(
                    f"Probe '{probe.name}' has fn=None; supply a callable or use sans-I/O start()/next_action()/record_probe()."
                )
            t0 = time.perf_counter()
            raw = probe.fn(candidate, sess.state)
            elapsed = time.perf_counter() - t0
            out = normalize_probe_output(probe.name, raw)
            cost = out.cost if out.cost is not None else max(elapsed, 1e-6)
            self.record_probe(sess, probe.name, out, cost=cost)
        return self.finish(sess)

    def evaluate_batch(
        self,
        candidates: Sequence[Any],
        *,
        context_fn: Callable[[Any], str | None] | None = None,
        id_fn: Callable[[Any, int], str] | None = None,
    ) -> list[CascadeResult]:
        """Evaluate a sequence of candidates in order, updating the online policy after each."""
        out: list[CascadeResult] = []
        for idx, cand in enumerate(candidates):
            cid = id_fn(cand, idx) if id_fn else None
            ctx = context_fn(cand) if context_fn else None
            out.append(self.evaluate(cand, candidate_id=cid, context=ctx))
        return out

    # ------------------------------------------------------------------
    # Diagnostics, ASI, & Persistence
    # ------------------------------------------------------------------

    def format_asi(self, result: CascadeResult, *, include_steps: bool = True) -> str:
        """Format a CascadeResult as structured partial ASI for reflective LLM optimization."""
        txt = format_asi(result, probes=self.probes, include_steps=include_steps)
        div = self.diversity_stats()
        if div["clustering_detected"]:
            txt += (
                f"\nDiversity Alert: recent {div['window_used']} proposals clustered tightly "
                f"(spread_ratio={div['recent_spread_ratio']:.2f}, frontier_gain={div['recent_frontier_gain']:+.3g}) "
                "— explore a structurally distinct architecture or parent rather than small local tweaks."
            )
        return txt

    def diversity_stats(self, window: int = 12) -> dict[str, Any]:
        """Detect proposal clustering when recent candidates collapse into a tight band without frontier gains."""
        valid = [r for r in self.results if not r.invalid]
        if len(valid) < 8:
            return {
                "window_used": len(valid),
                "recent_spread_ratio": None,
                "recent_frontier_gain": None,
                "recent_exit_rate_pct": round(
                    100.0 * sum(1 for r in valid if r.exited_early) / max(1, len(valid)), 2
                ),
                "clustering_detected": False,
            }
        recent = valid[-window:]
        all_scores = [
            float(r.target_score)
            for r in self.records
            if not r.invalid and r.target_score is not None and math.isfinite(r.target_score)
        ]
        rec_scores = [float(r.best_score_estimate) for r in recent if math.isfinite(r.best_score_estimate)]
        if len(all_scores) < 6 or len(rec_scores) < 6:
            return {
                "window_used": len(recent),
                "recent_spread_ratio": None,
                "recent_frontier_gain": None,
                "recent_exit_rate_pct": round(
                    100.0 * sum(1 for r in recent if r.exited_early) / max(1, len(recent)), 2
                ),
                "clustering_detected": False,
            }

        def _std(xs: list[float]) -> float:
            m = sum(xs) / len(xs)
            return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs)))

        all_sd = _std(all_scores)
        rec_sd = _std(rec_scores)
        spread_ratio = (rec_sd / all_sd) if all_sd > 1e-9 else 1.0
        live_scores = [float(r.best_score_estimate) for r in valid if math.isfinite(r.best_score_estimate)]
        live_sd = _std(live_scores) if len(live_scores) >= window else all_sd
        live_spread_ratio = (rec_sd / live_sd) if live_sd > 1e-9 else 1.0

        prior_valid = valid[:-window]
        prior_full = [r.score for r in prior_valid if r.score is not None and math.isfinite(r.score)]
        warmup_full = [
            float(r.target_score)
            for r in self.records[: max(0, len(self.records) - len(self.results))]
            if not r.invalid and r.target_score is not None and math.isfinite(r.target_score)
        ]
        baseline_scores = warmup_full + prior_full
        recent_full = [r.score for r in recent if r.score is not None and math.isfinite(r.score)]
        frontier_gain = (
            (max(recent_full) - max(baseline_scores)) if (recent_full and baseline_scores) else 0.0
        )
        recent_exit_rate = 100.0 * sum(1 for r in recent if r.exited_early) / max(1, len(recent))
        # Guard against weak Gen-0 seed outliers inflating all_sd and falsely triggering
        # clustering forever: require either an extreme collapse (<0.10 of all_sd) OR a genuine
        # collapse relative to live evaluated proposals (<0.45 of live_sd) alongside <0.25 of all_sd.
        narrow_collapse = spread_ratio < 0.10 or (
            spread_ratio < 0.25 and (len(live_scores) < window or live_spread_ratio < 0.45)
        )
        clustered = bool(len(recent) >= 8 and narrow_collapse and frontier_gain <= 1e-9)
        return {
            "window_used": len(recent),
            "recent_spread_ratio": round(spread_ratio, 3),
            "live_spread_ratio": round(live_spread_ratio, 3),
            "recent_frontier_gain": round(frontier_gain, 4),
            "recent_exit_rate_pct": round(recent_exit_rate, 2),
            "clustering_detected": clustered,
        }

    def _result_from_record(self, rec: EvaluationRecord) -> CascadeResult:
        """Reconstruct a CascadeResult from an archived EvaluationRecord (for lossless resume)."""
        total_cost = sum(float(v) for v in rec.probe_costs.values())
        if rec.invalid:
            full_cost = total_cost
            cost_saved = 0.0
        elif rec.full_cost_estimate is not None:
            full_cost = float(rec.full_cost_estimate)
            cost_saved = max(0.0, full_cost - total_cost)
        else:
            full_cost = self._full_cost_estimate_from_costs(rec.probe_costs)
            cost_saved = max(0.0, full_cost - total_cost)

        probe_order = list(rec.probe_order) if rec.probe_order else list(rec.probe_costs.keys())
        hard_failed = bool(rec.hard_failed_probes) or rec.invalid
        exit_stage = rec.exit_stage
        if exit_stage is None:
            if rec.hard_failed_probes:
                exit_stage = rec.hard_failed_probes[-1]
            elif (rec.exited_early or rec.accepted_early) and probe_order:
                exit_stage = probe_order[-1]
        exit_reason = rec.exit_reason or ("complete" if rec.target_score is not None else "")

        return CascadeResult(
            candidate_id=rec.candidate_id,
            context=rec.context,
            score=rec.target_score,
            predicted_score=None,
            lcb=None,
            ucb=None,
            threshold=rec.threshold,
            exited_early=rec.exited_early and not rec.invalid,
            accepted_early=rec.accepted_early,
            hard_failed=hard_failed,
            invalid=rec.invalid,
            audited=rec.audited,
            would_have_exited_at=rec.would_have_exited_at,
            exit_stage=exit_stage,
            exit_reason=exit_reason,
            total_cost=total_cost,
            full_cost_estimate=full_cost,
            cost_saved=cost_saved,
            features=dict(rec.features),
            probe_scalars=dict(rec.probe_scalars),
            probe_order=probe_order,
            steps=[],
            meta={},
        )

    def add_record(
        self,
        rec: EvaluationRecord,
        *,
        include_in_stats: bool = True,
        update_costs: bool = False,
    ) -> CascadeResult:
        """Ingest a historical EvaluationRecord cleanly into both archive and live stats."""
        if update_costs and not rec.invalid:
            for pname, c in rec.probe_costs.items():
                if pname in self.cost_estimates and c > 0:
                    prev = self.cost_estimates[pname]
                    self.cost_estimates[pname] = (
                        1.0 - self.cost_ema_alpha
                    ) * prev + self.cost_ema_alpha * float(c)
        self.records.append(rec)
        res = self._result_from_record(rec)
        if include_in_stats:
            self.results.append(res)
            if res.probe_order:
                self._first_probe_counts[rec.context or "default"][res.probe_order[0]] += 1
        return res

    def stats(self) -> dict[str, Any]:
        """Return live efficiency, speedup, audit calibration, and learned probe-order statistics.

        Invalid/errored candidates (from ``Probe(is_validation=True)`` or ``ProbeOutput(invalid=True)``)
        are reported separately under ``invalid_candidates`` and excluded from ``early_exits``,
        ``estimated_full_cost``, and ``speedup_x`` so broken code cannot inflate speedup metrics.
        """
        valid_results = [r for r in self.results if not r.invalid]
        invalid_results = [r for r in self.results if r.invalid]
        n_total = len(valid_results)
        n_early = sum(1 for r in valid_results if r.exited_early)
        n_conformal = sum(1 for r in valid_results if r.exited_early and not r.hard_failed)
        n_hard_gate = sum(1 for r in valid_results if r.exited_early and r.hard_failed)
        n_accept = sum(1 for r in valid_results if r.accepted_early)
        n_hard = sum(1 for r in self.results if r.hard_failed)
        n_invalid = len(invalid_results)
        audited = [r for r in valid_results if r.audited and r.score is not None and r.threshold is not None]
        audit_fn = sum(1 for r in audited if r.score >= r.threshold)  # type: ignore[operator]
        tot_cost = sum(r.total_cost for r in valid_results)
        est_full = sum(r.full_cost_estimate for r in valid_results)
        invalid_cost = sum(r.total_cost for r in invalid_results)
        speedup = (est_full / tot_cost) if tot_cost > 0 else 1.0
        saved_pct = (100.0 * (est_full - tot_cost) / est_full) if est_full > 0 else 0.0
        skippable_pct, max_ceiling = self._speedup_ceiling()
        nominal_alpha = getattr(self.policy, "alpha", None)
        labeled_recs = sum(
            1
            for r in self.records
            if not r.invalid and r.target_score is not None and math.isfinite(r.target_score)
        )
        conformal_min_n = (
            max(1, math.ceil(((1.0 - float(nominal_alpha)) / float(nominal_alpha)) - 1e-12))
            if nominal_alpha is not None and 0.0 < float(nominal_alpha) < 1.0
            else None
        )
        in_fallback = bool(conformal_min_n is not None and labeled_recs < conformal_min_n)

        return {
            "total_evaluated": n_total,
            "full_evaluations": sum(1 for r in valid_results if r.is_full_eval),
            "early_exits": n_early,
            "conformal_exits": n_conformal,
            "hard_gate_exits": n_hard_gate,
            "early_exit_rate_pct": round(100.0 * n_early / max(1, n_total), 2),
            "early_accepts": n_accept,
            "hard_failures": n_hard,
            "invalid_candidates": n_invalid,
            "invalid_cost": round(invalid_cost, 4),
            "archive_records": len(self.records),
            "labeled_records": labeled_recs,
            "uncounted_archive_records": max(0, len(self.records) - len(self.results)),
            "audited_exits": len(audited),
            "audit_false_negatives": audit_fn,
            "empirical_audit_fnr": round(audit_fn / len(audited), 4) if audited else None,
            "nominal_alpha": nominal_alpha,
            "conformal_min_n": conformal_min_n,
            "in_small_sample_fallback": in_fallback,
            "total_cost": round(tot_cost, 4),
            "estimated_full_cost": round(est_full, 4),
            "speedup_x": round(speedup, 3),
            "cost_saved_pct": round(saved_pct, 2),
            "skippable_cost_pct": round(skippable_pct, 2),
            "max_speedup_ceiling": round(max_ceiling, 3),
            "cost_estimates": {k: round(v, 4) for k, v in self.cost_estimates.items()},
            "first_probe_by_context": {ctx: dict(cnt) for ctx, cnt in self._first_probe_counts.items()},
            "diversity": self.diversity_stats(),
        }

    def _speedup_ceiling(self) -> tuple[float, float]:
        """Compute theoretical conformal speedup ceiling from the DAG's cheapest screening entry cost.

        Returns ``(skippable_cost_pct, max_speedup_ceiling)`` where the unskippable floor is the
        minimum transitive prerequisite cost required to reach any non-final, non-gate screening probe.
        """
        req = _required_target_closure(self.probes)
        full_req = sum(self.cost_estimates.get(n, self.probes[n].cost_prior) for n in req if n in self.probes)
        if full_req <= 0:
            return 0.0, 1.0

        def _ancestors_inclusive(name: str) -> set[str]:
            seen: set[str] = set()
            stack = [name]
            while stack:
                cur = stack.pop()
                if cur in seen or cur not in self.probes:
                    continue
                seen.add(cur)
                for dep in self.probes[cur].depends_on:
                    if dep not in seen:
                        stack.append(dep)
            return seen

        shard_names = {p.name for p in self.probes.values() if p.shard_weight is not None}
        entry_costs: list[float] = []
        for p in self.probes.values():
            if p.is_target or p.gate_only or p.is_validation or p.name in self._retired_probes:
                continue
            anc = _ancestors_inclusive(p.name)
            if p.shard_weight is not None and shard_names.issubset(anc):
                # Completing this shard finishes all shards -> no remaining target cost to skip
                continue
            entry_costs.append(
                sum(self.cost_estimates.get(a, self.probes[a].cost_prior) for a in anc if a in self.probes)
            )

        if not entry_costs:
            return 0.0, 1.0
        min_entry = min(min(entry_costs), full_req)
        if min_entry <= 0:
            return 100.0, float("inf")
        skippable_pct = 100.0 * max(0.0, full_req - min_entry) / full_req
        return skippable_pct, full_req / min_entry

    def save(self, path: str | Path) -> None:
        """Persist archive records & online cost estimates to JSONL for seamless resumption."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        header = {"__speceval_meta__": True, "cost_estimates": self.cost_estimates}
        lines = [json.dumps(header)] + [json.dumps(r.to_dict()) for r in self.records]
        # A preemption during the rewrite must leave the last complete ledger readable.
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(
        cls,
        path: str | Path,
        probes: Sequence[Probe],
        *,
        include_in_stats: bool = True,
        **kwargs: Any,
    ) -> SpecEval:
        """Restore a SpecEval engine from a saved JSONL ledger.

        By default (``include_in_stats=True``), restored records also repopulate ``self.results``
        and ``first_probe_by_context`` so resumed runs report honest cumulative ``stats()``
        (including warmup runs). Pass ``include_in_stats=False`` when preloading a warm archive
        from a separate earlier experiment and tracking only the new session's ``stats()``.
        """
        engine = cls(probes=probes, **kwargs)
        p = Path(path)
        if not p.exists():
            return engine
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("__speceval_meta__"):
                for k, v in obj.get("cost_estimates", {}).items():
                    if k in engine.cost_estimates:
                        engine.cost_estimates[k] = float(v)
                continue
            rec = EvaluationRecord.from_dict(obj)
            engine.add_record(rec, include_in_stats=include_in_stats, update_costs=False)
        return engine
