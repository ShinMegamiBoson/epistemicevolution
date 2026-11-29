"""Core data types for SpecEval speculative evaluation cascades."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

ProbeFn = Callable[[Any, "ProbeState"], Any]


@dataclass(frozen=True)
class ProbeOutput:
    """Structured return value for a probe function.

    Probes may return a bare ``float``/``int``, a ``dict[str, float]``, or a ``ProbeOutput``
    when they also want to report custom cost (e.g. GPU-seconds, dollars, tokens),
    hard-fail flags, or extra diagnostic metadata for downstream reflection.
    """

    values: dict[str, float]
    cost: float | None = None
    failed: bool = False
    fail_reason: str = ""
    invalid: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Probe:
    """Specification of a single measurement/statistic in a speculative cascade.

    Parameters
    ----------
    name:
        Unique identifier of this probe (e.g. ``"prose_kl"``, ``"tf_nll"``, ``"shard_1"``).
    fn:
        Optional callable ``(candidate, state) -> float | dict[str, float] | ProbeOutput``.
        May be ``None`` when using SpecEval in sans-I/O distributed mode (``start`` / ``next_action``
        / ``record_probe`` / ``finish``) where remote workers execute probes out-of-process.
    cost_prior:
        Prior expected cost in arbitrary positive units (seconds, dollars, FLOPs, tokens).
        Updated online via exponential moving average from real measured costs.
    depends_on:
        Tuple of probe names that must complete before this probe becomes eligible.
    is_target:
        Marks the final ground-truth target probe (non-shard mode).
    shard_weight:
        If set (e.g. ``0.25`` for 16/64 items), marks this probe as part of a **zero-overhead
        additive shard partition** of the target metric. When all shard probes finish, the exact
        target score is reconstructed as ``sum(w_i * v_i) / sum(w_i)`` with zero redundant work
        on accepted candidates.
    hard_min / hard_max:
        Optional deterministic safety bounds on the probe's primary scalar output. Violating a
        hard bound triggers an immediate early exit even during warmup (bypassing the surrogate).
    is_validation:
        If ``True``, marks this probe as a static/syntax/contract pre-flight validator. Failing
        it records the candidate as ``invalid`` (unrunnable) rather than a valid candidate
        pruned early, so broken candidates do not inflate ``early_exits``,
        ``estimated_full_cost``, or ``speedup_x``.
    gate_only:
        If ``True``, marks this probe as a deterministic hard gate or prerequisite stage whose
        outputs are excluded from ``ConformalSurrogate`` features and never trigger conformal
        early-exit (only ``hard_min`` / ``hard_max`` / ``failed`` exits apply). Useful for
        non-monotonic early training checkpoints or fold-drift sanity gates that would otherwise
        pollute later surrogate fits or falsely prune high-upside structural candidates.
    description:
        Short human/LLM-readable explanation included in partial ASI diagnostic summaries.
    """

    name: str
    fn: ProbeFn | None = None
    cost_prior: float = 1.0
    depends_on: tuple[str, ...] = ()
    is_target: bool = False
    shard_weight: float | None = None
    hard_min: float | None = None
    hard_max: float | None = None
    is_validation: bool = False
    gate_only: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Probe.name must be a non-empty string")
        if self.cost_prior <= 0:
            raise ValueError(f"Probe '{self.name}' cost_prior must be > 0, got {self.cost_prior}")
        if self.shard_weight is not None and self.shard_weight <= 0:
            raise ValueError(f"Probe '{self.name}' shard_weight must be > 0, got {self.shard_weight}")
        if self.gate_only and (self.is_target or self.shard_weight is not None):
            raise ValueError(f"Probe '{self.name}' cannot be both gate_only and a target/shard probe")


@dataclass
class ProbeState:
    """Mutable per-candidate state shared across probes during one evaluation."""

    candidate_id: str
    context: str | None = None
    features: dict[str, float] = field(default_factory=dict)
    probe_scalars: dict[str, float] = field(default_factory=dict)
    completed_probes: list[str] = field(default_factory=list)
    probe_costs: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    scratch: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepTrace:
    """Audit record of a single probe execution inside a cascade decision."""

    probe: str
    values: dict[str, float]
    cost: float
    predicted_score: float | None = None
    lcb: float | None = None
    ucb: float | None = None
    threshold: float | None = None
    decision: Literal[
        "continue",
        "early_exit",
        "early_accept",
        "audit_continue",
        "hard_exit",
        "invalid_exit",
        "complete",
    ] = "continue"
    reason: str = ""


@dataclass(frozen=True)
class StepAction:
    """Instruction returned by ``SpecEval.next_action(session)`` in sans-I/O mode."""

    kind: Literal["run_probe", "finish"]
    probe_name: str | None = None
    decision: str = ""
    reason: str = ""
    predicted_score: float | None = None
    lcb: float | None = None
    ucb: float | None = None
    threshold: float | None = None
    utility_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class CascadeResult:
    """Complete result of evaluating one candidate through SpecEval."""

    candidate_id: str
    context: str | None
    score: float | None
    predicted_score: float | None
    lcb: float | None
    ucb: float | None
    threshold: float | None
    exited_early: bool
    accepted_early: bool
    hard_failed: bool
    audited: bool
    would_have_exited_at: str | None
    exit_stage: str | None
    exit_reason: str
    total_cost: float
    full_cost_estimate: float
    cost_saved: float
    features: dict[str, float]
    probe_scalars: dict[str, float]
    probe_order: list[str]
    steps: list[StepTrace]
    meta: dict[str, Any] = field(default_factory=dict)
    invalid: bool = False

    @property
    def is_full_eval(self) -> bool:
        return (
            self.score is not None and not self.exited_early and not self.accepted_early and not self.invalid
        )

    @property
    def best_score_estimate(self) -> float:
        if self.score is not None:
            return self.score
        if self.predicted_score is not None:
            return self.predicted_score
        return float("-inf")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "context": self.context,
            "score": self.score,
            "predicted_score": self.predicted_score,
            "lcb": self.lcb,
            "ucb": self.ucb,
            "threshold": self.threshold,
            "exited_early": self.exited_early,
            "accepted_early": self.accepted_early,
            "hard_failed": self.hard_failed,
            "invalid": self.invalid,
            "audited": self.audited,
            "would_have_exited_at": self.would_have_exited_at,
            "exit_stage": self.exit_stage,
            "exit_reason": self.exit_reason,
            "total_cost": round(self.total_cost, 6),
            "full_cost_estimate": round(self.full_cost_estimate, 6),
            "cost_saved": round(self.cost_saved, 6),
            "features": dict(self.features),
            "probe_scalars": dict(self.probe_scalars),
            "probe_order": list(self.probe_order),
            "steps": [
                {
                    "probe": s.probe,
                    "values": s.values,
                    "cost": round(s.cost, 6),
                    "predicted_score": s.predicted_score,
                    "lcb": s.lcb,
                    "ucb": s.ucb,
                    "threshold": s.threshold,
                    "decision": s.decision,
                    "reason": s.reason,
                }
                for s in self.steps
            ],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CascadeResult:
        steps = [
            StepTrace(
                probe=str(s["probe"]),
                values={str(k): float(v) for k, v in (s.get("values") or {}).items()},
                cost=float(s.get("cost", 0.0)),
                predicted_score=s.get("predicted_score"),
                lcb=s.get("lcb"),
                ucb=s.get("ucb"),
                threshold=s.get("threshold"),
                decision=s.get("decision", "continue"),
                reason=str(s.get("reason", "")),
            )
            for s in (d.get("steps") or [])
        ]
        return cls(
            candidate_id=str(d["candidate_id"]),
            context=d.get("context"),
            score=None if d.get("score") is None else float(d["score"]),
            predicted_score=None if d.get("predicted_score") is None else float(d["predicted_score"]),
            lcb=None if d.get("lcb") is None else float(d["lcb"]),
            ucb=None if d.get("ucb") is None else float(d["ucb"]),
            threshold=None if d.get("threshold") is None else float(d["threshold"]),
            exited_early=bool(d.get("exited_early", False)),
            accepted_early=bool(d.get("accepted_early", False)),
            hard_failed=bool(d.get("hard_failed", False)),
            audited=bool(d.get("audited", False)),
            would_have_exited_at=d.get("would_have_exited_at"),
            exit_stage=d.get("exit_stage"),
            exit_reason=str(d.get("exit_reason", "")),
            total_cost=float(d.get("total_cost", 0.0)),
            full_cost_estimate=float(d.get("full_cost_estimate", 0.0)),
            cost_saved=float(d.get("cost_saved", 0.0)),
            features={str(k): float(v) for k, v in (d.get("features") or {}).items()},
            probe_scalars={str(k): float(v) for k, v in (d.get("probe_scalars") or {}).items()},
            probe_order=[str(x) for x in (d.get("probe_order") or [])],
            steps=steps,
            meta=dict(d.get("meta") or {}),
            invalid=bool(d.get("invalid", False)),
        )


@dataclass
class EvaluationRecord:
    """Compact historical archive row used to fit surrogates and probe-selection policies."""

    candidate_id: str
    context: str | None
    features: dict[str, float]
    probe_scalars: dict[str, float]
    probe_costs: dict[str, float]
    target_score: float | None
    exited_early: bool = False
    audited: bool = False
    audit_weight: float = 1.0
    would_have_exited_at: str | None = None
    hard_failed_probes: list[str] = field(default_factory=list)
    accepted_early: bool = False
    invalid: bool = False
    full_cost_estimate: float | None = None
    threshold: float | None = None
    exit_stage: str | None = None
    exit_reason: str = ""
    probe_order: list[str] = field(default_factory=list)
    in_sample_probes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "context": self.context,
            "features": self.features,
            "probe_scalars": self.probe_scalars,
            "probe_costs": self.probe_costs,
            "target_score": self.target_score,
            "exited_early": self.exited_early,
            "audited": self.audited,
            "audit_weight": self.audit_weight,
            "would_have_exited_at": self.would_have_exited_at,
            "hard_failed_probes": self.hard_failed_probes,
            "accepted_early": self.accepted_early,
            "invalid": self.invalid,
            "full_cost_estimate": self.full_cost_estimate,
            "threshold": self.threshold,
            "exit_stage": self.exit_stage,
            "exit_reason": self.exit_reason,
            "probe_order": self.probe_order,
            "in_sample_probes": self.in_sample_probes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationRecord:
        return cls(
            candidate_id=str(data["candidate_id"]),
            context=data.get("context"),
            features={str(k): float(v) for k, v in data.get("features", {}).items()},
            probe_scalars={str(k): float(v) for k, v in data.get("probe_scalars", {}).items()},
            probe_costs={str(k): float(v) for k, v in data.get("probe_costs", {}).items()},
            target_score=None if data.get("target_score") is None else float(data["target_score"]),
            exited_early=bool(data.get("exited_early", False)),
            audited=bool(data.get("audited", False)),
            audit_weight=float(data.get("audit_weight", 1.0)),
            would_have_exited_at=data.get("would_have_exited_at"),
            hard_failed_probes=list(data.get("hard_failed_probes", [])),
            accepted_early=bool(data.get("accepted_early", False)),
            invalid=bool(data.get("invalid", False)),
            full_cost_estimate=None
            if data.get("full_cost_estimate") is None
            else float(data["full_cost_estimate"]),
            threshold=None if data.get("threshold") is None else float(data["threshold"]),
            exit_stage=data.get("exit_stage"),
            exit_reason=str(data.get("exit_reason", "")),
            probe_order=list(data.get("probe_order", [])),
            in_sample_probes=list(data.get("in_sample_probes", [])),
        )


def normalize_probe_output(probe_name: str, raw: Any) -> ProbeOutput:
    """Coerce a bare float, dict, or ProbeOutput into a canonical ProbeOutput."""
    if isinstance(raw, ProbeOutput):
        clean_vals = {str(k): float(v) for k, v in raw.values.items()}
        return ProbeOutput(
            values=clean_vals,
            cost=raw.cost,
            failed=raw.failed,
            fail_reason=raw.fail_reason,
            invalid=raw.invalid,
            meta=dict(raw.meta),
        )
    if isinstance(raw, (int, float)):
        return ProbeOutput(values={probe_name: float(raw)})
    if isinstance(raw, dict):
        clean_vals = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        if not clean_vals:
            raise ValueError(f"Probe '{probe_name}' returned dict with no numeric entries: {raw!r}")
        return ProbeOutput(values=clean_vals)
    raise TypeError(
        f"Probe '{probe_name}' must return float, dict[str, float], or ProbeOutput; got {type(raw).__name__}"
    )
