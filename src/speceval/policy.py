"""Probe-ordering and early-exit policies for SpecEval cascades.

Implements:
- ``AdaptiveVOIPolicy``: Instance-adaptive probe ordering (Empirical-Bayes contextual
  Smith's rule ``q_j / c_j`` + marginal analytical LOO ``R^2`` gain per unit cost) paired
  with Studentized Jackknife+ conformal early-exit, new-context protection, and audit-floor
  calibration against informative missingness.
- ``FixedCascadePolicy``: Static user-defined probe order with either conformal or fixed thresholds
  (mirrors AlphaEvolve / OpenEvolve cascades for direct benchmarking).
- ``AlwaysFullPolicy``: Runs all probes / full target with zero early exits (ground-truth baseline).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .conformal import ConformalSurrogate, PredictionInterval
from .types import EvaluationRecord, Probe, ProbeState, StepAction


@dataclass(frozen=True)
class ThresholdSpec:
    """Defines the bar ``tau`` that candidates must be able to reach to avoid early exit.

    Modes:
    - ``"fixed"``: constant numeric threshold ``value``.
    - ``"top_k"``: the ``top_k``-th highest completed score in the archive minus ``margin``.
    - ``"quantile"``: empirical ``quantile`` (e.g. ``0.75``) of completed archive scores minus ``margin``.
    - ``"best_minus"``: current best score minus ``margin``.
    """

    mode: str = "top_k"
    value: float = 0.0
    top_k: int = 5
    quantile: float = 0.70
    margin: float = 0.0

    def resolve(self, records: Sequence[EvaluationRecord]) -> float | None:
        if self.mode == "fixed":
            return float(self.value) - float(self.margin)
        scores = sorted(
            [
                float(r.target_score)
                for r in records
                if not r.invalid and r.target_score is not None and math.isfinite(r.target_score)
            ],
            reverse=True,
        )
        if not scores:
            return None
        if self.mode == "top_k":
            idx = min(len(scores) - 1, max(0, int(self.top_k) - 1))
            return scores[idx] - float(self.margin)
        if self.mode == "quantile":
            # scores sorted descending; quantile 0.75 means top 25%
            asc = list(reversed(scores))
            pos = min(len(asc) - 1, max(0, math.floor(self.quantile * (len(asc) - 1))))
            return asc[pos] - float(self.margin)
        if self.mode == "best_minus":
            return scores[0] - float(self.margin)
        raise ValueError(f"Unknown ThresholdSpec.mode: {self.mode!r}")


class CascadePolicy(Protocol):
    """Protocol implemented by all SpecEval probe-selection & stopping policies."""

    def decide(
        self,
        state: ProbeState,
        probes: dict[str, Probe],
        records: Sequence[EvaluationRecord],
        cost_estimates: dict[str, float],
        *,
        already_audited: bool,
        rng: random.Random,
    ) -> tuple[StepAction, PredictionInterval | None, float | None, bool]:
        """Return ``(action, prediction_interval, threshold, triggered_audit)``."""
        ...


def _eligible_probes(state: ProbeState, probes: dict[str, Probe]) -> list[Probe]:
    done = set(state.completed_probes)
    return [p for p in probes.values() if p.name not in done and all(dep in done for dep in p.depends_on)]


def _shard_deterministic_bounds(
    state: ProbeState,
    probes: dict[str, Probe],
    score_bounds: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Exact deterministic [lo, hi] interval on additive-shard total when score_bounds is given."""
    if score_bounds is None:
        return None
    shard_probes = [p for p in probes.values() if p.shard_weight is not None]
    if not shard_probes:
        return None
    total_w = sum(float(p.shard_weight) for p in shard_probes if p.shard_weight is not None)
    if total_w <= 0:
        return None
    obs_sum = 0.0
    rem_w = 0.0
    for p in shard_probes:
        w = float(p.shard_weight or 0.0) / total_w
        if p.name in state.probe_scalars:
            obs_sum += w * state.probe_scalars[p.name]
        else:
            rem_w += w
    b_lo, b_hi = score_bounds
    return (obs_sum + rem_w * b_lo, obs_sum + rem_w * b_hi)


def _feature_keys_for_probes(
    probe_names: Sequence[str],
    records: Sequence[EvaluationRecord],
    state: ProbeState,
    probes: dict[str, Probe] | None = None,
) -> list[str]:
    """Resolve feature keys belonging to completed/candidate non-gate probes."""
    keys: set[str] = set()
    if probes is not None:
        p_set = {
            pn
            for pn in probe_names
            if pn not in probes or (not probes[pn].gate_only and not probes[pn].is_validation)
        }
    else:
        p_set = set(probe_names)
    if not p_set:
        return []
    # Match exact probe names and prefixed keys ("<probe>.<subkey>")
    for k in state.features:
        prefix = k.split(".", 1)[0]
        if k in p_set or prefix in p_set:
            keys.add(k)
    for r in records:
        if r.invalid or r.target_score is None:
            continue
        for k in r.features:
            prefix = k.split(".", 1)[0]
            if k in p_set or prefix in p_set:
                keys.add(k)
    return sorted(keys)


def _required_target_closure(probes: dict[str, Probe]) -> set[str]:
    """Return all target/shard probes plus their transitive mandatory ``depends_on`` prerequisites."""
    roots = [p.name for p in probes.values() if p.is_target or p.shard_weight is not None]
    closure: set[str] = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in closure or name not in probes:
            continue
        closure.add(name)
        for dep in probes[name].depends_on:
            if dep not in closure:
                stack.append(dep)
    return closure


def _is_final_target(probe: Probe, probes: dict[str, Probe], completed: set[str]) -> bool:
    if probe.is_target:
        return True
    shard_names = [p.name for p in probes.values() if p.shard_weight is not None]
    if shard_names and probe.shard_weight is not None:
        remaining_shards = [n for n in shard_names if n not in completed]
        return len(remaining_shards) == 1 and remaining_shards[0] == probe.name
    return False


class AlwaysFullPolicy:
    """Baseline policy that runs all probes (or all shards + target) without early exiting."""

    def __init__(self, *, run_auxiliary_probes: bool = False) -> None:
        self.run_auxiliary_probes = run_auxiliary_probes

    def decide(
        self,
        state: ProbeState,
        probes: dict[str, Probe],
        records: Sequence[EvaluationRecord],
        cost_estimates: dict[str, float],
        *,
        already_audited: bool,
        rng: random.Random,
    ) -> tuple[StepAction, PredictionInterval | None, float | None, bool]:
        elig = _eligible_probes(state, probes)
        if not elig:
            return (
                StepAction(kind="finish", decision="complete", reason="all probes completed"),
                None,
                None,
                False,
            )
        if not self.run_auxiliary_probes:
            req = _required_target_closure(probes)
            targets_or_shards = [p for p in elig if p.name in req]
            if targets_or_shards:
                nxt = min(targets_or_shards, key=lambda p: cost_estimates.get(p.name, p.cost_prior))
                return (
                    StepAction(
                        kind="run_probe", probe_name=nxt.name, decision="continue", reason="full eval"
                    ),
                    None,
                    None,
                    False,
                )
        nxt = min(elig, key=lambda p: (1 if p.is_target else 0, cost_estimates.get(p.name, p.cost_prior)))
        return (
            StepAction(kind="run_probe", probe_name=nxt.name, decision="continue", reason="full eval"),
            None,
            None,
            False,
        )


class FixedCascadePolicy:
    """Classic fixed-order cascade (AlphaEvolve / OpenEvolve baseline).

    Runs probes in ``probe_order`` and exits early either on ``static_cutoffs``
    (``probe_name -> (min_ok, max_ok)``) or on a conformal bound if ``use_conformal=True``.
    """

    def __init__(
        self,
        probe_order: Sequence[str],
        *,
        static_cutoffs: dict[str, tuple[float | None, float | None]] | None = None,
        use_conformal: bool = False,
        alpha: float = 0.05,
        threshold: ThresholdSpec | None = None,
        min_warmup: int = 12,
        score_bounds: tuple[float, float] | None = None,
    ) -> None:
        self.probe_order = list(probe_order)
        self.static_cutoffs = dict(static_cutoffs or {})
        self.use_conformal = use_conformal
        self.alpha = float(alpha)
        self.threshold = threshold or ThresholdSpec()
        self.min_warmup = int(min_warmup)
        self.score_bounds = score_bounds

    def decide(
        self,
        state: ProbeState,
        probes: dict[str, Probe],
        records: Sequence[EvaluationRecord],
        cost_estimates: dict[str, float],
        *,
        already_audited: bool,
        rng: random.Random,
    ) -> tuple[StepAction, PredictionInterval | None, float | None, bool]:
        # Static cutoff check on most recent probe
        if state.completed_probes:
            last = state.completed_probes[-1]
            if last in self.static_cutoffs and last in state.probe_scalars:
                lo, hi = self.static_cutoffs[last]
                val = state.probe_scalars[last]
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    return (
                        StepAction(
                            kind="finish",
                            decision="early_exit",
                            reason=f"static cutoff failed on {last}={val:.4g} (allowed [{lo}, {hi}])",
                        ),
                        None,
                        None,
                        False,
                    )

        # Optional conformal exit (skipped immediately after gate_only / validation probes)
        interval = None
        tau = self.threshold.resolve(records)
        full_recs = [r for r in records if not r.invalid and r.target_score is not None]
        last_probe = probes.get(state.completed_probes[-1]) if state.completed_probes else None
        last_is_gate = last_probe is not None and (last_probe.gate_only or last_probe.is_validation)
        if (
            self.use_conformal
            and state.completed_probes
            and not last_is_gate
            and tau is not None
            and len(full_recs) >= self.min_warmup
        ):
            keys = _feature_keys_for_probes(state.completed_probes, full_recs, state, probes=probes)
            if keys:
                surr = ConformalSurrogate(keys, score_bounds=self.score_bounds).fit(full_recs)
                det = _shard_deterministic_bounds(state, probes, self.score_bounds)
                interval = surr.predict(state.features, alpha=self.alpha, hard_bounds=det)
                if interval.ucb < tau:
                    return (
                        StepAction(
                            kind="finish",
                            decision="early_exit",
                            reason=f"fixed cascade conformal exit: UCB={interval.ucb:.3f} < tau={tau:.3f}",
                            predicted_score=interval.predicted,
                            lcb=interval.lcb,
                            ucb=interval.ucb,
                            threshold=tau,
                        ),
                        interval,
                        tau,
                        False,
                    )

        elig_map = {p.name: p for p in _eligible_probes(state, probes)}
        for name in self.probe_order:
            if name in elig_map:
                return (
                    StepAction(kind="run_probe", probe_name=name, decision="continue", reason="fixed order"),
                    interval,
                    tau,
                    False,
                )
        if elig_map:
            nxt = min(elig_map.values(), key=lambda p: cost_estimates.get(p.name, p.cost_prior))
            return (
                StepAction(
                    kind="run_probe", probe_name=nxt.name, decision="continue", reason="remaining probe"
                ),
                interval,
                tau,
                False,
            )
        return (
            StepAction(kind="finish", decision="complete", reason="all probes completed"),
            interval,
            tau,
            False,
        )


class AdaptiveVOIPolicy:
    """Instance-adaptive probe-ordering + Studentized conformal early-exit policy.

    At each step of evaluating a candidate:
    1. Fits a fast Studentized LOO Conformal Surrogate over observed probes ``S``.
    2. Early-exits if ``UCB_S(x) < tau`` (unless in warmup, a brand-new context/niche,
       or selected by the ``audit_rate`` calibration coin flip).
    3. Otherwise picks the next eligible probe maximizing contextual Value-of-Information
       per unit cost (Empirical-Bayes Smith's rule ``q_j(context | S) / c_j`` plus
       marginal analytical LOO ``R^2`` gain per unit cost), skipping auxiliary probes that
       cannot pay back their cost against the remaining target evaluation.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        threshold: ThresholdSpec | None = None,
        min_warmup: int = 12,
        audit_rate: float = 0.10,
        protect_new_context: bool = True,
        allow_early_accept: bool = False,
        accept_threshold: ThresholdSpec | None = None,
        context_prior_strength: float = 5.0,
        info_weight: float = 0.35,
        explore_bonus: float = 0.08,
        use_leverage_scaling: bool = True,
        strict_finite_sample: bool = False,
        score_bounds: tuple[float, float] | None = None,
        min_surrogate_r2: float = 0.15,
        robust_huber: bool = True,
        prune_noisy_features: bool = True,
    ) -> None:
        if not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
        if not (0.0 <= audit_rate <= 1.0):
            raise ValueError(f"audit_rate must be in [0, 1], got {audit_rate}")
        self.alpha = float(alpha)
        self.threshold = threshold or ThresholdSpec(mode="top_k", top_k=5)
        self.min_warmup = int(min_warmup)
        self.audit_rate = float(audit_rate)
        self.protect_new_context = bool(protect_new_context)
        self.allow_early_accept = bool(allow_early_accept)
        self.accept_threshold = accept_threshold
        self.context_prior_strength = float(context_prior_strength)
        self.info_weight = float(info_weight)
        self.explore_bonus = float(explore_bonus)
        self.use_leverage_scaling = bool(use_leverage_scaling)
        self.strict_finite_sample = bool(strict_finite_sample)
        self.score_bounds = score_bounds
        self.min_surrogate_r2 = float(min_surrogate_r2)
        self.robust_huber = bool(robust_huber)
        self.prune_noisy_features = bool(prune_noisy_features)

    def _fit_surrogate(self, keys: Sequence[str], records: Sequence[EvaluationRecord]) -> ConformalSurrogate:
        return ConformalSurrogate(
            keys,
            use_leverage_scaling=self.use_leverage_scaling,
            strict_finite_sample=self.strict_finite_sample,
            score_bounds=self.score_bounds,
            robust_huber=self.robust_huber,
            prune_noisy_features=self.prune_noisy_features,
        ).fit(records)

    def _select_surrogate(
        self,
        keys: Sequence[str],
        full_records: Sequence[EvaluationRecord],
        context: str | None,
    ) -> ConformalSurrogate:
        """Fit global surrogate and switch to context-specific surrogate when data, LOO R^2, and
        conformal interval tightness warrant it (preventing small-n fallback width blowups)."""
        global_surr = self._fit_surrogate(keys, full_records)
        if context is None:
            return global_surr
        ctx_recs = [r for r in full_records if r.context == context]
        min_ctx_n = max(6, min(8, self.min_warmup // 2))
        if len(ctx_recs) >= min_ctx_n:
            ctx_surr = self._fit_surrogate(keys, ctx_recs)
            r2_margin = 0.10 if ctx_surr.n_samples < 8 else 0.05
            if ctx_surr.n_samples >= min_ctx_n and ctx_surr.loo_r2 > global_surr.loo_r2 + r2_margin:
                # If global_surr is already usable and ctx_surr sits in small-sample fallback
                # (n_ctx < 1/alpha - 1), only switch when ctx_surr's upper conformal margin is
                # actually at least as tight as global_surr's.
                if (
                    global_surr.loo_r2 >= self.min_surrogate_r2
                    and ctx_surr.in_small_sample_fallback(self.alpha)
                    and ctx_surr.typical_upper_margin(self.alpha)
                    > global_surr.typical_upper_margin(self.alpha)
                ):
                    return global_surr
                return ctx_surr
        return global_surr

    def _blended_delta_r2(
        self,
        cur_keys: list[str],
        next_keys: list[str],
        full_records: Sequence[EvaluationRecord],
        context: str | None,
        cur_global_r2: float,
        next_global_r2: float,
    ) -> float:
        """Empirical-Bayes shrinkage of context-specific LOO dR^2 toward global LOO dR^2."""
        dr2_global = max(0.0, next_global_r2 - cur_global_r2)
        if context is None:
            return dr2_global
        ctx_recs = [r for r in full_records if r.context == context]
        n_ctx = len(ctx_recs)
        if n_ctx < 6:
            return dr2_global
        cur_ctx_r2 = self._fit_surrogate(cur_keys, ctx_recs).loo_r2 if cur_keys else 0.0
        next_ctx_r2 = self._fit_surrogate(next_keys, ctx_recs).loo_r2 if next_keys else 0.0
        dr2_ctx = max(0.0, next_ctx_r2 - cur_ctx_r2)
        m0 = self.context_prior_strength
        return (n_ctx * dr2_ctx + m0 * dr2_global) / (n_ctx + m0)

    def _estimate_conditional_kill_rate(
        self,
        probe: Probe,
        current_keys: list[str],
        next_keys: list[str],
        all_records: Sequence[EvaluationRecord],
        full_records: Sequence[EvaluationRecord],
        tau: float,
        context: str | None,
        cur_surr: ConformalSurrogate | None,
        next_surr: ConformalSurrogate,
    ) -> tuple[float, float]:
        """Estimate P(probe kills dud | survived S, context) and overall P(dud | S)."""
        dud_global_n = 0.0
        dud_global_kills = 0.0
        dud_ctx_n = 0.0
        dud_ctx_kills = 0.0
        surv_total_w = 0.0
        surv_dud_w = 0.0
        surv_ctx_total_w = 0.0
        surv_ctx_dud_w = 0.0

        # 1. Count completed records (duds that survived S and whether S U {probe} kills them)
        cur_active = cur_surr.feature_keys if (cur_surr is not None and cur_surr.n_samples >= 4) else ()
        next_active = next_surr.feature_keys if next_surr.n_samples >= 4 else ()
        next_has_probe = any(k == probe.name or k.startswith(f"{probe.name}.") for k in next_active)
        for r in full_records:
            if r.target_score is None or r.invalid:
                continue
            probe_observed = probe.name in r.probe_scalars or probe.name in r.hard_failed_probes
            has_next = bool(next_active) and all(
                k in r.features and math.isfinite(r.features[k]) for k in next_active
            )
            if not probe_observed and not (next_has_probe and has_next):
                continue
            w = float(r.audit_weight)
            if (
                cur_surr is not None
                and cur_active
                and all(k in r.features and math.isfinite(r.features[k]) for k in cur_active)
            ):
                pred_s = cur_surr.predict(r.features, alpha=self.alpha)
                if pred_s.ucb < tau:
                    continue
            surv_total_w += w
            is_ctx = context is not None and r.context == context
            if is_ctx:
                surv_ctx_total_w += w
            if r.target_score >= tau:
                continue
            surv_dud_w += w
            if is_ctx:
                surv_ctx_dud_w += w

            killed = False
            if probe.name in r.hard_failed_probes:
                killed = True
            elif probe.name in r.probe_scalars:
                v = r.probe_scalars[probe.name]
                if (probe.hard_min is not None and v < probe.hard_min) or (
                    probe.hard_max is not None and v > probe.hard_max
                ):
                    killed = True
            if not killed and next_has_probe and has_next:
                pred_next = next_surr.predict(r.features, alpha=self.alpha)
                if pred_next.ucb < tau:
                    killed = True

            dud_global_n += w
            if killed:
                dud_global_kills += w
            if context is not None and r.context == context:
                dud_ctx_n += w
                if killed:
                    dud_ctx_kills += w

        # 2. Also count early hard-bound failures on `probe` (which never ran target)
        for r in all_records:
            if r.target_score is not None or r.invalid:
                continue
            if probe.name in r.hard_failed_probes:
                w = float(r.audit_weight)
                surv_total_w += w
                surv_dud_w += w
                dud_global_n += w
                dud_global_kills += w
                if context is not None and r.context == context:
                    dud_ctx_n += w
                    dud_ctx_kills += w

        p_dud_global = (surv_dud_w + 1.0) / (surv_total_w + 2.0)
        if context is not None and surv_ctx_total_w > 0:
            p_dud_ctx = surv_ctx_dud_w / surv_ctx_total_w
            m0 = self.context_prior_strength
            p_dud = (surv_ctx_total_w * p_dud_ctx + m0 * p_dud_global) / (surv_ctx_total_w + m0)
        else:
            p_dud = p_dud_global
        q_global = (dud_global_kills + 0.5) / (dud_global_n + 2.0)
        if context is not None and dud_ctx_n > 0:
            q_ctx = dud_ctx_kills / dud_ctx_n
            m0 = self.context_prior_strength
            q_blended = (dud_ctx_n * q_ctx + m0 * q_global) / (dud_ctx_n + m0)
        elif context is not None and surv_ctx_total_w >= 4 and dud_ctx_n == 0:
            # Surviving records in this context are almost all winners -> negligible extra kill utility
            q_blended = 0.05 * q_global
        else:
            q_blended = q_global
        return q_blended, p_dud

    def decide(
        self,
        state: ProbeState,
        probes: dict[str, Probe],
        records: Sequence[EvaluationRecord],
        cost_estimates: dict[str, float],
        *,
        already_audited: bool,
        rng: random.Random,
    ) -> tuple[StepAction, PredictionInterval | None, float | None, bool]:
        elig = _eligible_probes(state, probes)
        if not elig:
            return (
                StepAction(kind="finish", decision="complete", reason="all probes completed"),
                None,
                None,
                False,
            )

        full_recs = [r for r in records if not r.invalid and r.target_score is not None]
        n_full = len(full_recs)
        tau = self.threshold.resolve(full_recs)
        done_set = set(state.completed_probes)

        # Check if we are still in warmup -> collect full calibration features cheaply-first
        if n_full < self.min_warmup or tau is None:
            nxt = min(
                elig,
                key=lambda p: (
                    1 if _is_final_target(p, probes, done_set) else 0,
                    cost_estimates.get(p.name, p.cost_prior),
                    p.name,
                ),
            )
            return (
                StepAction(
                    kind="run_probe",
                    probe_name=nxt.name,
                    decision="continue",
                    reason=f"warmup calibration ({n_full}/{self.min_warmup})",
                    threshold=tau,
                ),
                None,
                tau,
                False,
            )

        # Compute conformal interval from currently observed non-gate probes S
        cur_keys = _feature_keys_for_probes(state.completed_probes, full_recs, state, probes=probes)
        cur_surr: ConformalSurrogate | None = None
        cur_global_r2 = 0.0
        det_bounds = _shard_deterministic_bounds(state, probes, self.score_bounds)
        interval: PredictionInterval | None = None
        if cur_keys:
            cur_surr = self._select_surrogate(cur_keys, full_recs, state.context)
            cur_global_r2 = self._fit_surrogate(cur_keys, full_recs).loo_r2
            interval = cur_surr.predict(state.features, alpha=self.alpha, hard_bounds=det_bounds)

        seen_contexts = {r.context for r in full_recs if r.context is not None}
        # New-context protection shields novel niches from indirect proxy probes (e.g. KL/NLL),
        # while allowing direct additive target shards (real benchmark items) to still prune clear duds.
        has_direct_shard = any(
            probes[pn].shard_weight is not None for pn in state.completed_probes if pn in probes
        )
        is_new_ctx = (
            self.protect_new_context
            and (not has_direct_shard)
            and state.context is not None
            and state.context not in seen_contexts
        )
        last_probe = probes.get(state.completed_probes[-1]) if state.completed_probes else None
        last_is_gate = last_probe is not None and (last_probe.gate_only or last_probe.is_validation)

        # 1. Early-exit check (Studentized conformal UCB < tau, gated on minimum surrogate LOO R^2
        # so weakly correlated probes cannot trigger outlier-driven false kills; skipped after gate_only
        # probes. Only deterministic shard impossibility bypasses min_surrogate_r2.)
        det_impossible = det_bounds is not None and det_bounds[1] < tau
        surrogate_trusted = interval is not None and (
            (interval.n_samples >= 4 and interval.loo_r2 >= self.min_surrogate_r2) or det_impossible
        )
        if (
            interval is not None
            and surrogate_trusted
            and not last_is_gate
            and not already_audited
            and not is_new_ctx
            and interval.ucb < tau
        ):
            if not det_impossible and self.audit_rate > 0.0 and rng.random() < self.audit_rate:
                # Audit coin landed heads: keep evaluating to calibrate empirical FNR!
                triggered_audit = True
            else:
                return (
                    StepAction(
                        kind="finish",
                        decision="early_exit",
                        reason=(
                            f"conformal early-exit after {state.completed_probes[-1]}: "
                            f"UCB={interval.ucb:.3f} < tau={tau:.3f} "
                            f"(pred={interval.predicted:.3f}, lev={interval.leverage:.2f}, alpha={self.alpha})"
                        ),
                        predicted_score=interval.predicted,
                        lcb=interval.lcb,
                        ucb=interval.ucb,
                        threshold=tau,
                    ),
                    interval,
                    tau,
                    False,
                )
        else:
            triggered_audit = False

        # 2. Optional early-accept check (for satisficing / threshold-passing workflows)
        if self.allow_early_accept and interval is not None and not already_audited and not triggered_audit:
            tau_acc = self.accept_threshold.resolve(full_recs) if self.accept_threshold is not None else tau
            if tau_acc is not None and interval.lcb > tau_acc:
                return (
                    StepAction(
                        kind="finish",
                        decision="early_accept",
                        reason=(
                            f"conformal early-accept after {state.completed_probes[-1]}: "
                            f"LCB={interval.lcb:.3f} > tau_accept={tau_acc:.3f}"
                        ),
                        predicted_score=interval.predicted,
                        lcb=interval.lcb,
                        ucb=interval.ucb,
                        threshold=tau_acc,
                    ),
                    interval,
                    tau_acc,
                    False,
                )

        # If audited, jump straight to remaining target/shards to get ground-truth label cheaply
        if already_audited or triggered_audit:
            direct = [p for p in elig if p.is_target or p.shard_weight is not None]
            nxt = min(direct or elig, key=lambda p: cost_estimates.get(p.name, p.cost_prior))
            return (
                StepAction(
                    kind="run_probe",
                    probe_name=nxt.name,
                    decision="audit_continue" if triggered_audit else "continue",
                    reason="audit verification run to calibrate false-negative rate",
                    predicted_score=None if interval is None else interval.predicted,
                    lcb=None if interval is None else interval.lcb,
                    ucb=None if interval is None else interval.ucb,
                    threshold=tau,
                ),
                interval,
                tau,
                triggered_audit,
            )

        # 3. Choose next probe by Contextual Smith's Rule + Marginal VOI per unit cost
        target_elig = [p for p in elig if _is_final_target(p, probes, done_set)]
        screening_elig = [p for p in elig if not _is_final_target(p, probes, done_set)]

        if not screening_elig:
            nxt = min(target_elig, key=lambda p: cost_estimates.get(p.name, p.cost_prior))
            return (
                StepAction(
                    kind="run_probe",
                    probe_name=nxt.name,
                    decision="continue",
                    reason="final target verification",
                    predicted_score=None if interval is None else interval.predicted,
                    lcb=None if interval is None else interval.lcb,
                    ucb=None if interval is None else interval.ucb,
                    threshold=tau,
                ),
                interval,
                tau,
                False,
            )

        # Remaining mandatory target + prerequisite cost if we completed target verification
        req_closure = _required_target_closure(probes)
        rem_target_cost = sum(
            cost_estimates.get(p.name, p.cost_prior)
            for p in probes.values()
            if p.name not in done_set and p.name in req_closure
        )
        total_obs_count = max(1, sum(len(r.probe_scalars) for r in records))

        utilities: dict[str, float] = {}
        beneficial: list[tuple[float, Probe, float, float]] = []

        for p in screening_elig:
            c_j = max(1e-6, cost_estimates.get(p.name, p.cost_prior))
            next_keys = _feature_keys_for_probes(
                list(state.completed_probes) + [p.name], full_recs, state, probes=probes
            )
            next_surr = (
                self._select_surrogate(next_keys, full_recs, state.context)
                if next_keys
                else ConformalSurrogate([])
            )
            next_global_r2 = self._fit_surrogate(next_keys, full_recs).loo_r2 if next_keys else 0.0
            delta_r2 = self._blended_delta_r2(
                cur_keys, next_keys, full_recs, state.context, cur_global_r2, next_global_r2
            )

            q_kill, p_dud = self._estimate_conditional_kill_rate(
                p, cur_keys, next_keys, records, full_recs, tau, state.context, cur_surr, next_surr
            )
            # UCB exploration bonus for probes rarely tried in this context
            n_seen_j = sum(
                1
                for r in records
                if p.name in r.probe_scalars and (state.context is None or r.context == state.context)
            )
            exp_bonus = self.explore_bonus * math.sqrt(math.log(total_obs_count + 2.0) / (n_seen_j + 1.0))

            # Instance-aware dud probability: if current LCB is already above tau, this candidate is
            # almost certainly a winner (at most alpha risk of being a dud), so skip extra screening!
            p_dud_eff = self.alpha if (interval is not None and interval.lcb > tau) else p_dud
            unlocks_dep = any(
                p.name in other.depends_on and other.name not in done_set for other in probes.values()
            )
            expected_savings = p_dud_eff * q_kill * rem_target_cost
            is_shard = p.shard_weight is not None
            net_positive = (
                is_shard
                or unlocks_dep
                or (expected_savings + self.info_weight * delta_r2 * rem_target_cost > c_j)
            )

            util = (q_kill + self.info_weight * delta_r2 + exp_bonus) / c_j
            utilities[p.name] = round(util, 6)
            if net_positive:
                beneficial.append((util, p, q_kill, delta_r2))

        if not beneficial and target_elig:
            nxt = min(target_elig, key=lambda p: cost_estimates.get(p.name, p.cost_prior))
            return (
                StepAction(
                    kind="run_probe",
                    probe_name=nxt.name,
                    decision="continue",
                    reason="remaining screening probes cannot beat direct target cost",
                    predicted_score=None if interval is None else interval.predicted,
                    lcb=None if interval is None else interval.lcb,
                    ucb=None if interval is None else interval.ucb,
                    threshold=tau,
                    utility_scores=utilities,
                ),
                interval,
                tau,
                False,
            )

        best_util, best_p, best_q, best_dr2 = max(
            beneficial, key=lambda x: (x[0], -cost_estimates.get(x[1].name, x[1].cost_prior))
        )
        return (
            StepAction(
                kind="run_probe",
                probe_name=best_p.name,
                decision="continue",
                reason=(
                    f"adaptive VOI/cost={best_util:.4f} "
                    f"(kill_rate={best_q:.2f}, dR2={best_dr2:.2f}, cost={cost_estimates.get(best_p.name, best_p.cost_prior):.2f})"
                ),
                predicted_score=None if interval is None else interval.predicted,
                lcb=None if interval is None else interval.lcb,
                ucb=None if interval is None else interval.ucb,
                threshold=tau,
                utility_scores=utilities,
            ),
            interval,
            tau,
            False,
        )
