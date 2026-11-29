"""Probe-ordering and early-exit policies for SpecEval cascades.

Implements:
- ``AdaptiveVOIPolicy``: Instance-adaptive probe ordering (Concave Net-EV + analytical LOO
  conditional kill-rate + continuous instance-aware dud probability + zero-overhead shard
  accounting) paired with Studentized LOO conformal early-exit, exact additive-shard
  remainder surrogates, hierarchical context intercepts with partial-probe R^2 guarding,
  monotone-first natural-boundary nonlinearity, in-context OOD protection, and audit-floor
  calibration.
- ``FixedCascadePolicy``: Static user-defined probe order with either conformal or fixed thresholds
  (mirrors AlphaEvolve / OpenEvolve cascades for direct benchmarking).
- ``AlwaysFullPolicy``: Runs all probes / full target with zero early exits (ground-truth baseline).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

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


def _obs_shard_info(
    probe_names: Sequence[str],
    probes: dict[str, Probe],
) -> tuple[dict[str, float], float]:
    """Return observed additive shard weights and total shard weight across the DAG."""
    tot_w = sum(float(p.shard_weight) for p in probes.values() if p.shard_weight is not None)
    obs = {
        pn: float(probes[pn].shard_weight)  # type: ignore[arg-type]
        for pn in probe_names
        if pn in probes and probes[pn].shard_weight is not None
    }
    return obs, tot_w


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
                obs_sh, tot_sw = _obs_shard_info(state.completed_probes, probes)
                surr = ConformalSurrogate(
                    keys,
                    score_bounds=self.score_bounds,
                    shard_weights_obs=obs_sh,
                    total_shard_weight=tot_sw,
                ).fit(full_recs)
                det = _shard_deterministic_bounds(state, probes, self.score_bounds)
                interval = surr.predict(
                    state.features,
                    alpha=self.alpha,
                    hard_bounds=det,
                    probe_scalars=state.probe_scalars,
                )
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
    1. Fits (or retrieves from epoch cache) a Studentized LOO Conformal Surrogate over observed
       probes ``S`` — using exact additive-shard remainder regression when partial target shards
       are present, hierarchical context intercepts guarded by partial-probe ``R^2``, monotone-first
       natural-boundary nonlinearity, and empirically-gated bounded-variance heteroscedasticity.
    2. Early-exits if ``UCB_S(x) < tau`` (unless in warmup, a brand-new context/niche, an
       in-context extreme-OOD point on an indirect proxy, or selected by the ``audit_rate`` flip).
    3. Otherwise picks the next eligible probe maximizing Concave Net-EV per unit smoothed cost
       using analytical LOO conditional kill rates, continuous instance-aware conformal dud
       probabilities, and exact zero-overhead shard vs extra-overhead auxiliary cost accounting.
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
        context_prior_strength: float = 2.5,
        info_weight: float = 0.25,
        explore_bonus: float = 0.10,
        use_leverage_scaling: bool = True,
        strict_finite_sample: bool = False,
        score_bounds: tuple[float, float] | None = None,
        min_surrogate_r2: float = 0.15,
        robust_huber: bool = True,
        prune_noisy_features: bool = True,
        use_context_intercepts: bool = True,
        use_context_slopes: bool = True,
        ctx_ridge: float = 1.5,
        nonlinear_basis: bool = True,
        kernel_basis: bool = True,
        nl_r2_gain: float = 0.05,
        heteroscedastic_bounds: bool = True,
        ood_z_thresh: float = 4.0,
        cost_floor_frac: float = 0.01,
        stage_alpha_power: float = 0.25,
        drift_adaptation: bool = True,
        online_drift_adaptation: bool = False,
        warmup_aux_cost_cap: float = 0.45,
        exit_mode: Literal["conformal", "expected_value"] = "conformal",
        ev_ratio: float = 0.25,
    ) -> None:
        if not (0.0 < alpha < 0.5):
            raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
        if not (0.0 <= audit_rate <= 1.0):
            raise ValueError(f"audit_rate must be in [0, 1], got {audit_rate}")
        if exit_mode not in ("conformal", "expected_value"):
            raise ValueError(f"exit_mode must be 'conformal' or 'expected_value', got {exit_mode!r}")
        if ev_ratio < 0.0:
            raise ValueError(f"ev_ratio must be >= 0, got {ev_ratio}")
        self.alpha = float(alpha)
        self.exit_mode: Literal["conformal", "expected_value"] = exit_mode
        self.ev_ratio = float(ev_ratio)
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
        self.use_context_intercepts = bool(use_context_intercepts)
        self.use_context_slopes = bool(use_context_slopes)
        self.ctx_ridge = float(ctx_ridge)
        self.nonlinear_basis = bool(nonlinear_basis)
        self.kernel_basis = bool(kernel_basis)
        self.nl_r2_gain = float(nl_r2_gain)
        self.heteroscedastic_bounds = bool(heteroscedastic_bounds)
        self.ood_z_thresh = float(ood_z_thresh)
        self.cost_floor_frac = float(cost_floor_frac)
        self.stage_alpha_power = max(0.0, float(stage_alpha_power))
        self.drift_adaptation = bool(drift_adaptation)
        self.online_drift_adaptation = bool(online_drift_adaptation)
        self.warmup_aux_cost_cap = max(0.0, float(warmup_aux_cost_cap))

        # Epoch-level + exact usable-subset persistent surrogate caches
        self._cache_epoch: tuple[int, str, int, str | None] | None = None
        self._fit_cache: dict[tuple[tuple[str, ...], str | None, tuple[str, ...]], ConformalSurrogate] = {}
        self._persist_cache: dict[tuple[Any, ...], ConformalSurrogate] = {}
        self._subset_fit_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

        # Opt-in online exceedance-only Page CUSUM & regime-reset state
        self._pending_oos: dict[str, tuple[float, float, float, float]] = {}
        self._processed_cids: set[str] = set()
        self._oos_errs: list[float] = []
        self._oos_zs: list[float] = []
        self._oos_cids: list[str] = []
        self._cusum_s: float = 0.0
        self._aci_alpha: float = float(alpha)
        self._forced_reset_cid: str | None = None
        self._forced_reset_idx: int = -1

    def _update_oos_drift_tracker(self, full_recs: Sequence[EvaluationRecord]) -> None:
        """Update opt-in sequential exceedance-only Page CUSUM (Gibbs & Candes 2021 + Page 1954).

        Isolated nominal alpha-rate exceedances leave alpha and calibration history untouched;
        only genuinely clustered out-of-sample exceedances (y > ucb) tighten alpha or reset.
        """
        if not (self.drift_adaptation and self.online_drift_adaptation):
            return
        for r in full_recs:
            cid = r.candidate_id
            if cid in self._processed_cids:
                continue
            self._processed_cids.add(cid)
            if cid not in self._pending_oos or r.target_score is None or not math.isfinite(r.target_score):
                continue
            _, pred_p, ucb_p, hw_p = self._pending_oos.pop(cid)
            y = float(r.target_score)
            err = 1.0 if (math.isfinite(ucb_p) and y > ucb_p) else 0.0
            z_oos = (y - pred_p) / max(0.5 * hw_p, 1e-4) if (math.isfinite(hw_p) and hw_p > 1e-6) else 0.0
            z_oos = max(-5.0, min(5.0, z_oos))
            self._oos_errs.append(err)
            self._oos_zs.append(z_oos)
            self._oos_cids.append(cid)

            # Pure binary exceedance CUSUM: a single nominal exceedance yields S_t = 1 - alpha <= 1.0.
            self._cusum_s = max(0.0, 0.90 * self._cusum_s + (err - self.alpha))
            if self._cusum_s > 1.0:
                self._aci_alpha = max(
                    0.20 * self.alpha,
                    self.alpha * math.exp(-0.85 * (self._cusum_s - 1.0)),
                )
            else:
                self._aci_alpha = self.alpha

            cur_n_oos = len(self._oos_cids)
            if cur_n_oos >= 6:
                recent_e = self._oos_errs[-5:]
                recent_z = self._oos_zs[-5:]
                if int(sum(recent_e)) >= 2 and (sum(recent_z) / len(recent_z)) > 0.5:
                    if self._forced_reset_cid is None or (cur_n_oos - self._forced_reset_idx) > 8:
                        reset_idx = max(0, cur_n_oos - 5)
                        self._forced_reset_cid = self._oos_cids[reset_idx]
                        self._forced_reset_idx = reset_idx
                elif (
                    self._forced_reset_cid is not None
                    and (cur_n_oos - self._forced_reset_idx) >= 12
                    and sum(self._oos_errs[-8:]) == 0
                ):
                    self._forced_reset_cid = None
                    self._forced_reset_idx = -1

    def _fit_surrogate(
        self,
        keys: Sequence[str],
        records: Sequence[EvaluationRecord],
        *,
        shard_weights_obs: dict[str, float] | None = None,
        total_shard_weight: float = 0.0,
        allow_ctx_intercepts: bool = False,
    ) -> ConformalSurrogate:
        after_cids = (
            frozenset(self._oos_cids[self._forced_reset_idx :])
            if (self._forced_reset_cid is not None and self._forced_reset_idx >= 0)
            else frozenset()
        )
        return ConformalSurrogate(
            keys,
            use_leverage_scaling=self.use_leverage_scaling,
            strict_finite_sample=self.strict_finite_sample,
            score_bounds=self.score_bounds,
            robust_huber=self.robust_huber,
            prune_noisy_features=self.prune_noisy_features,
            shard_weights_obs=shard_weights_obs,
            total_shard_weight=total_shard_weight,
            heteroscedastic_bounds=self.heteroscedastic_bounds,
            nonlinear_basis=self.nonlinear_basis,
            kernel_basis=self.kernel_basis,
            nl_r2_gain=self.nl_r2_gain,
            use_context_intercepts=(self.use_context_intercepts and allow_ctx_intercepts),
            use_context_slopes=self.use_context_slopes,
            ctx_ridge=self.ctx_ridge,
            drift_adaptation=self.drift_adaptation,
            forced_reset_cid=self._forced_reset_cid if self.online_drift_adaptation else None,
            forced_reset_after_cids=after_cids if self.online_drift_adaptation else frozenset(),
            _subset_cache=self._subset_fit_cache,
        ).fit(records)

    def _select_surrogate(
        self,
        keys: Sequence[str],
        full_records: Sequence[EvaluationRecord],
        context: str | None,
        *,
        shard_weights_obs: dict[str, float] | None = None,
        total_shard_weight: float = 0.0,
    ) -> ConformalSurrogate:
        """Fit global (optionally context-intercept) surrogate and switch to isolated context
        surrogate when data, LOO R^2, and conformal interval tightness warrant it."""
        global_surr = self._fit_surrogate(
            keys,
            full_records,
            shard_weights_obs=shard_weights_obs,
            total_shard_weight=total_shard_weight,
            allow_ctx_intercepts=True,
        )
        if context is None:
            return global_surr
        ctx_recs = [r for r in full_records if r.context == context]
        min_ctx_n = max(6, min(8, self.min_warmup // 2))
        if len(ctx_recs) >= min_ctx_n:
            ctx_surr = self._fit_surrogate(
                keys,
                ctx_recs,
                shard_weights_obs=shard_weights_obs,
                total_shard_weight=total_shard_weight,
                allow_ctx_intercepts=False,
            )
            r2_margin = 0.10 if ctx_surr.n_samples < 8 else 0.05
            if ctx_surr.n_samples >= min_ctx_n and ctx_surr.loo_r2 > global_surr.loo_r2 + r2_margin:
                if (
                    global_surr.loo_r2 >= self.min_surrogate_r2
                    and ctx_surr.in_small_sample_fallback(self.alpha)
                    and ctx_surr.typical_upper_margin(self.alpha)
                    > global_surr.typical_upper_margin(self.alpha)
                ):
                    return global_surr
                return ctx_surr
        return global_surr

    def _estimate_conditional_kill_rate(
        self,
        probe: Probe,
        all_records: Sequence[EvaluationRecord],
        full_records: Sequence[EvaluationRecord],
        tau: float,
        context: str | None,
        cur_surr: ConformalSurrogate | None,
        next_surr: ConformalSurrogate,
        cur_loo_ucbs: dict[str, float],
        alpha: float | None = None,
    ) -> tuple[float, float]:
        """Estimate P(probe kills dud | survived S, context) and overall P(dud | S) using analytical LOO UCBs."""
        eff_alpha = self.alpha if alpha is None else float(alpha)
        dud_global_n = 0.0
        dud_global_kills = 0.0
        dud_ctx_n = 0.0
        dud_ctx_kills = 0.0
        surv_total_w = 0.0
        surv_dud_w = 0.0
        surv_ctx_total_w = 0.0
        surv_ctx_dud_w = 0.0

        next_active = next_surr.feature_keys if next_surr.n_samples >= 4 else ()
        next_has_probe = any(k == probe.name or k.startswith(f"{probe.name}.") for k in next_active)
        next_loo_ucbs = next_surr.loo_ucb_for_records(eff_alpha) if next_has_probe else {}
        next_probe_r2 = next_surr.probe_partial_r2 if next_surr.ctx_levels else next_surr.loo_r2
        next_trusted = (
            next_probe_r2 >= self.min_surrogate_r2 or next_surr.total_effective_r2 >= self.min_surrogate_r2
        )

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
            if r.candidate_id in cur_loo_ucbs and cur_loo_ucbs[r.candidate_id] < tau:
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
            if (
                not killed
                and next_has_probe
                and has_next
                and next_trusted
                and r.candidate_id in next_loo_ucbs
                and next_loo_ucbs[r.candidate_id] < tau
            ):
                killed = True

            dud_global_n += w
            if killed:
                dud_global_kills += w
            if is_ctx:
                dud_ctx_n += w
                if killed:
                    dud_ctx_kills += w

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
        self._update_oos_drift_tracker(full_recs)
        n_full = len(full_recs)
        tau = self.threshold.resolve(full_recs)
        done_set = set(state.completed_probes)
        req_closure = _required_target_closure(probes)

        if n_full < self.min_warmup or tau is None:
            warmup_elig = list(elig)
            if self.warmup_aux_cost_cap > 0.0:
                rem_target_cost = sum(
                    cost_estimates.get(p.name, p.cost_prior)
                    for p in probes.values()
                    if p.name not in done_set and p.name in req_closure
                )
                if rem_target_cost > 0.0:
                    cap = self.warmup_aux_cost_cap
                    aux_spent = sum(
                        state.probe_costs.get(pn, 0.0)
                        for pn in state.completed_probes
                        if pn in probes and pn not in req_closure
                    )
                    filtered = [
                        p
                        for p in elig
                        if (
                            p.name in req_closure
                            or p.is_target
                            or p.shard_weight is not None
                            or p.is_validation
                            or p.gate_only
                            or (
                                cost_estimates.get(p.name, p.cost_prior) <= cap * rem_target_cost
                                and (aux_spent + cost_estimates.get(p.name, p.cost_prior))
                                <= (cap + 0.15) * rem_target_cost
                            )
                        )
                    ]
                    if filtered:
                        warmup_elig = filtered
            nxt = min(
                warmup_elig,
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

        # Invalidate epoch cache whenever the labeled archive or online reset changes
        total_feat_entries = sum(len(r.features) for r in full_recs)
        epoch_sig = (n_full, full_recs[-1].candidate_id, total_feat_entries, self._forced_reset_cid)
        if epoch_sig != self._cache_epoch:
            self._cache_epoch = epoch_sig
            self._fit_cache.clear()

        base_alpha = (
            self._aci_alpha if (self.drift_adaptation and self.online_drift_adaptation) else self.alpha
        )

        ctx_recs_cache: list[EvaluationRecord] | None = None

        def _get_ctx_recs() -> list[EvaluationRecord]:
            nonlocal ctx_recs_cache
            if ctx_recs_cache is None:
                ctx_recs_cache = (
                    [r for r in full_recs if r.context == state.context] if state.context is not None else []
                )
            return ctx_recs_cache

        def _fit_cached(
            keys: Sequence[str],
            pnames_for_shards: Sequence[str],
            scope_ctx: str | None,
        ) -> ConformalSurrogate:
            obs_sh, tot_sw = _obs_shard_info(pnames_for_shards, probes)
            sh_sig = tuple(sorted(obs_sh.keys()))
            tkeys = tuple(keys)
            ck = (tkeys, scope_ctx, sh_sig)
            cached = self._fit_cache.get(ck)
            if cached is not None:
                return cached
            recs_use = full_recs if scope_ctx is None else _get_ctx_recs()
            # Exact bit-for-bit usable-subset fingerprint (avoids refitting untouched probes
            # while tracking any key in tkeys since feature pruning may select subsets)
            per_k_cnt = [0] * len(tkeys)
            n_any = 0
            first_cid: str | None = None
            last_cid: str | None = None
            sum_y = 0.0
            sum_aw = 0.0
            for r in recs_use:
                if r.target_score is None or not math.isfinite(r.target_score):
                    continue
                fmap = r.features
                hit = False
                for ki, k in enumerate(tkeys):
                    v = fmap.get(k)
                    if v is not None and math.isfinite(v):
                        per_k_cnt[ki] += 1
                        hit = True
                if not hit and tkeys:
                    continue
                if n_any == 0:
                    first_cid = r.candidate_id
                last_cid = r.candidate_id
                n_any += 1
                sum_y += float(r.target_score)
                sum_aw += float(r.audit_weight)
            n_after = (
                len(self._oos_cids) - self._forced_reset_idx
                if (self._forced_reset_cid is not None and self._forced_reset_idx >= 0)
                else 0
            )
            pk = (
                tkeys,
                scope_ctx,
                sh_sig,
                self._forced_reset_cid,
                n_after,
                n_any,
                tuple(per_k_cnt),
                first_cid,
                last_cid,
                round(sum_y, 6),
                round(sum_aw, 4),
            )
            pc = self._persist_cache.get(pk)
            if pc is not None:
                self._fit_cache[ck] = pc
                return pc
            s = self._fit_surrogate(
                keys,
                recs_use,
                shard_weights_obs=obs_sh,
                total_shard_weight=tot_sw,
                allow_ctx_intercepts=(scope_ctx is None),
            )
            if len(self._persist_cache) >= 512:
                self._persist_cache.clear()
            self._persist_cache[pk] = s
            self._fit_cache[ck] = s
            return s

        def _select_cached(
            keys: Sequence[str],
            pnames_for_shards: Sequence[str],
        ) -> tuple[ConformalSurrogate, ConformalSurrogate]:
            g_surr = _fit_cached(keys, pnames_for_shards, None)
            if state.context is None:
                return g_surr, g_surr
            c_recs = _get_ctx_recs()
            min_ctx_n = max(6, min(8, self.min_warmup // 2))
            if min_ctx_n <= len(c_recs) < len(full_recs):
                c_surr = _fit_cached(keys, pnames_for_shards, state.context)
                r2_margin = 0.10 if c_surr.n_samples < 8 else 0.05
                if c_surr.n_samples >= min_ctx_n and c_surr.loo_r2 > g_surr.loo_r2 + r2_margin:
                    if (
                        g_surr.loo_r2 >= self.min_surrogate_r2
                        and c_surr.in_small_sample_fallback(base_alpha)
                        and c_surr.typical_upper_margin(base_alpha) > g_surr.typical_upper_margin(base_alpha)
                    ):
                        return g_surr, g_surr
                    return c_surr, g_surr
            return g_surr, g_surr

        # Multi-stage sequential alpha-spending: controls familywise FNR across deep multi-probe
        # cascades while preserving exact alpha when only one screening stage remains before target.
        rem_screening = [
            p for p in probes.values() if p.name not in done_set and not p.is_validation and not p.gate_only
        ]
        n_rem_stages = max(1, len(rem_screening))
        stage_alpha = (
            max(1e-4, base_alpha / (float(n_rem_stages) ** self.stage_alpha_power))
            if (self.stage_alpha_power > 0.0 and n_rem_stages >= 2)
            else base_alpha
        )

        cur_keys = _feature_keys_for_probes(state.completed_probes, full_recs, state, probes=probes)
        cur_surr: ConformalSurrogate | None = None
        cur_global_r2 = 0.0
        det_bounds = _shard_deterministic_bounds(state, probes, self.score_bounds)
        interval: PredictionInterval | None = None
        if cur_keys:
            cur_surr, cur_g = _select_cached(cur_keys, state.completed_probes)
            cur_global_r2 = cur_g.loo_r2
            interval = cur_surr.predict(
                state.features,
                alpha=stage_alpha,
                hard_bounds=det_bounds,
                context=state.context,
                probe_scalars=state.probe_scalars,
            )

        seen_contexts = {r.context for r in full_recs if r.context is not None}
        has_direct_shard = any(
            probes[pn].shard_weight is not None for pn in state.completed_probes if pn in probes
        )
        is_new_ctx = (
            self.protect_new_context
            and (not has_direct_shard)
            and state.context is not None
            and state.context not in seen_contexts
        )
        # Dimensionless in-context OOD protection: protects extreme out-of-distribution inputs
        # (|z| > ood_z_thresh) on indirect proxies once n >= 16 (where 1/n leverage shrinks) unless
        # the proxy is near-exact (LOO R^2 >= 0.99).
        is_ood_protected = (
            self.use_leverage_scaling
            and self.ood_z_thresh > 0.0
            and cur_surr is not None
            and cur_surr.n_samples >= 16
            and cur_surr.loo_r2 < 0.99
            and (not has_direct_shard)
            and cur_surr.max_abs_z(state.features) > self.ood_z_thresh
        )

        # Record sharpest pre-target trusted OOS prediction at nominal self.alpha when online drift is enabled.
        if (
            interval is not None
            and cur_surr is not None
            and self.drift_adaptation
            and self.online_drift_adaptation
            and interval.n_samples >= 4
            and interval.loo_r2 >= self.min_surrogate_r2
            and math.isfinite(interval.ucb)
        ):
            prev_oos = self._pending_oos.get(state.candidate_id)
            if prev_oos is None or interval.loo_r2 > prev_oos[0] + 0.02:
                iv_nom = (
                    interval
                    if abs(stage_alpha - self.alpha) < 1e-9
                    else cur_surr.predict(
                        state.features,
                        alpha=self.alpha,
                        hard_bounds=det_bounds,
                        context=state.context,
                        probe_scalars=state.probe_scalars,
                    )
                )
                hw = max(0.0, iv_nom.ucb - iv_nom.predicted)
                self._pending_oos[state.candidate_id] = (
                    interval.loo_r2,
                    iv_nom.predicted,
                    iv_nom.ucb,
                    hw,
                )

        last_probe = probes.get(state.completed_probes[-1]) if state.completed_probes else None
        last_is_gate = last_probe is not None and (last_probe.gate_only or last_probe.is_validation)

        det_impossible = det_bounds is not None and det_bounds[1] < tau
        surrogate_trusted = interval is not None and (
            (interval.n_samples >= 4 and interval.loo_r2 >= self.min_surrogate_r2) or det_impossible
        )
        can_exit = (
            interval is not None
            and surrogate_trusted
            and not last_is_gate
            and not already_audited
            and not is_new_ctx
            and not is_ood_protected
        )
        conformal_exit = can_exit and interval.ucb < tau
        ev_exit = False
        ev_reason = ""
        if (
            not conformal_exit
            and can_exit
            and self.exit_mode == "expected_value"
            and self.ev_ratio > 0.0
            and cur_surr is not None
            and len(full_recs) >= max(self.min_warmup, 12)
        ):
            req_c = _required_target_closure(probes)
            rem_c = sum(
                cost_estimates.get(p.name, p.cost_prior)
                for p in probes.values()
                if p.name not in done_set and p.name in req_c
            )
            full_c = sum(cost_estimates.get(p.name, p.cost_prior) for p in probes.values() if p.name in req_c)
            if rem_c > 0.0 and full_c > 0.0:
                cand_ei = cur_surr.predict_expected_improvement(
                    state.features, tau, context=state.context, probe_scalars=state.probe_scalars
                )
                hist_ei = sum(
                    max(0.0, float(r.target_score) - tau) for r in full_recs if r.target_score is not None
                ) / len(full_recs)
                if cand_ei is not None and hist_ei > 1e-12:
                    cand_rate = cand_ei / rem_c
                    base_rate = hist_ei / full_c
                    if cand_rate < self.ev_ratio * base_rate:
                        ev_exit = True
                        ev_reason = (
                            f"expected-value early-exit after {state.completed_probes[-1]}: "
                            f"EI/rem_cost={cand_rate:.4g} < {self.ev_ratio:.2g}*baseline={self.ev_ratio * base_rate:.4g} "
                            f"(EI={cand_ei:.3f}, rem_cost={rem_c:.3f}, pred={interval.predicted:.3f}, tau={tau:.3f})"
                        )

        if conformal_exit or ev_exit:
            if not det_impossible and self.audit_rate > 0.0 and rng.random() < self.audit_rate:
                triggered_audit = True
            else:
                exit_msg = (
                    f"conformal early-exit after {state.completed_probes[-1]}: "
                    f"UCB={interval.ucb:.3f} < tau={tau:.3f} "
                    f"(pred={interval.predicted:.3f}, lev={interval.leverage:.2f}, alpha={self.alpha})"
                    if conformal_exit
                    else ev_reason
                )
                return (
                    StepAction(
                        kind="finish",
                        decision="early_exit",
                        reason=exit_msg,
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

        req_closure = _required_target_closure(probes)
        rem_target_cost = sum(
            cost_estimates.get(p.name, p.cost_prior)
            for p in probes.values()
            if p.name not in done_set and p.name in req_closure
        )
        total_obs_count = max(1, sum(len(r.probe_scalars) for r in records))
        cur_loo_ucbs = cur_surr.loo_ucb_for_records(stage_alpha) if cur_surr is not None else {}
        inst_p_dud = (
            cur_surr.predict_dud_probability(
                state.features, tau, context=state.context, probe_scalars=state.probe_scalars
            )
            if (cur_surr is not None and interval is not None and interval.loo_r2 >= self.min_surrogate_r2)
            else None
        )

        utilities: dict[str, float] = {}
        beneficial: list[tuple[float, Probe, float, float]] = []

        for p in screening_elig:
            c_j = max(1e-6, cost_estimates.get(p.name, p.cost_prior))
            next_pnames = list(state.completed_probes) + [p.name]
            next_keys = _feature_keys_for_probes(next_pnames, full_recs, state, probes=probes)
            if next_keys:
                next_surr, next_g = _select_cached(next_keys, next_pnames)
                next_global_r2 = next_g.loo_r2
            else:
                next_surr = ConformalSurrogate([])
                next_global_r2 = 0.0

            dr2_global = max(0.0, next_global_r2 - cur_global_r2)
            if state.context is not None and 6 <= len(_get_ctx_recs()) < len(full_recs):
                c_cur_r2 = (
                    _fit_cached(cur_keys, state.completed_probes, state.context).loo_r2 if cur_keys else 0.0
                )
                c_nxt_r2 = _fit_cached(next_keys, next_pnames, state.context).loo_r2 if next_keys else 0.0
                dr2_ctx = max(0.0, c_nxt_r2 - c_cur_r2)
                n_c = len(_get_ctx_recs())
                m0 = self.context_prior_strength
                delta_r2 = (n_c * dr2_ctx + m0 * dr2_global) / (n_c + m0)
            else:
                delta_r2 = dr2_global

            q_kill, p_dud = self._estimate_conditional_kill_rate(
                p,
                records,
                full_recs,
                tau,
                state.context,
                cur_surr,
                next_surr,
                cur_loo_ucbs,
                alpha=stage_alpha,
            )
            n_seen_j = sum(
                1
                for r in records
                if p.name in r.probe_scalars and (state.context is None or r.context == state.context)
            )
            exp_bonus = self.explore_bonus * math.sqrt(math.log(total_obs_count + 2.0) / (n_seen_j + 1.0))

            if inst_p_dud is not None:
                w_inst = min(0.90, max(0.25, interval.loo_r2 if interval is not None else 0.0))
                p_dud_eff = w_inst * inst_p_dud + (1.0 - w_inst) * p_dud
                if interval is not None and interval.lcb > tau:
                    p_dud_eff = min(p_dud_eff, base_alpha)
            else:
                p_dud_eff = base_alpha if (interval is not None and interval.lcb > tau) else p_dud

            unlocks_dep = any(
                p.name in other.depends_on and other.name not in done_set for other in probes.values()
            )
            is_shard = p.shard_weight is not None
            in_req = p.name in req_closure

            # Concave Net-EV VOI: separates zero-overhead additive shards (avoidable = rem - cost)
            # from extra-overhead auxiliary probes (5% net-EV hurdle) with smooth additive cost floor.
            p_exit = max(0.0, min(1.0, q_kill)) * max(0.0, min(1.0, p_dud_eff))
            info_term = (
                (max(0.0, delta_r2) ** 0.80) * self.info_weight
                + exp_bonus * 0.15
                + (0.14 if unlocks_dep else 0.0)
            )
            info_val = rem_target_cost * info_term
            if is_shard and in_req:
                avoidable = max(0.0, rem_target_cost - c_j)
                net_ev = p_exit * avoidable + info_val
                net_positive = True
            else:
                net_ev = p_exit * rem_target_cost + info_val - c_j
                net_positive = unlocks_dep or (net_ev > 0.05 * c_j)

            denom = c_j + self.cost_floor_frac * max(1.0, rem_target_cost)
            util = net_ev / denom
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
