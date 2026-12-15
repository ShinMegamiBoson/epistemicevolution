"""Built-in diversity-aware evolutionary optimization loop for SpecEval.

SpecEval works in two modes:
1. **Standalone evaluator** — drop ``SpecEval`` underneath any external optimizer (GEPA,
   AlphaEvolve, OpenEvolve, ShinkaEvolve, SkyDiscover, Optuna, DSPy, or a custom search loop).
2. **Built-in evolutionary loop (``SpecEvolve``)** — couples SpecEval's conformal /
   expected-value cascade with a zero-dependency MAP-Elites + GEPA Pareto quality-diversity
   archive, complementary-coverage crossover, targeted failure-slice reflection,
   component-focused mutation, ShinkaEvolve near-duplicate novelty rejection, GEPA-Curator
   intra-batch curation, AdaEvolve improvement-velocity adaptation + UCB1 niche & multi-model
   proposer bandits, stall-triggered strategic meta-guidance, and Optuna-style crash-safe
   resumable journaling, timeouts, and exception guards.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import random
import re
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from .engine import SpecEval
from .features import (
    AstClusterArchive,
    artifact_structural_features,
    ast_structural_features,
    error_signature,
    format_trajectory_digest,
)
from .policy import AdaptiveVOIPolicy
from .skills import SkillDeck, try_parse_skill_deck
from .types import CascadeResult, EvaluationRecord, Probe

SlotRole = Literal["exploit", "niche", "crossover", "explore"]
ProposerSchedule = Literal["ucb1", "round_robin", "all_parallel"]
ProposerFn = Callable[["ProposalContext"], Any]

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_SCORE_SUMMARY_TRACE_RE = re.compile(
    r"^\s*(?:[A-Za-z0-9_.\- ]+:\s*)?"
    r"[A-Za-z0-9_.:/\-]+=[+-]?\d+(?:\.\d+)?"
    r"(?:\s*,\s*[A-Za-z0-9_.:/\-]+=[+-]?\d+(?:\.\d+)?)*\s*$"
)


def _is_score_summary_trace(trace: str) -> bool:
    return bool(_SCORE_SUMMARY_TRACE_RE.match(trace))


@dataclass
class Candidate:
    """One candidate proposed to or seeded into ``SpecEvolve``."""

    payload: Any
    candidate_id: str | None = None
    context: str | None = None
    niche: str | None = None
    hypothesis: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload": self.payload,
            "candidate_id": self.candidate_id,
            "context": self.context,
            "niche": self.niche,
            "hypothesis": self.hypothesis,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Candidate:
        return cls(
            payload=d.get("payload"),
            candidate_id=d.get("candidate_id"),
            context=d.get("context"),
            niche=d.get("niche"),
            hypothesis=str(d.get("hypothesis", "")),
            meta=dict(d.get("meta") or {}),
        )


@dataclass(frozen=True)
class EliteEntry:
    """An evaluated candidate stored in ``SpecEvolve``'s history and quality-diversity archive."""

    candidate: Candidate
    result: CascadeResult
    generation: int
    role: str
    niche: str
    item_scores: dict[str, float] = field(default_factory=dict)
    slice_scores: dict[str, float] = field(default_factory=dict)
    objectives: dict[str, float] = field(default_factory=dict)
    failure_traces: tuple[str, ...] = ()

    @property
    def score(self) -> float | None:
        return self.result.score

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "result": self.result.to_dict(),
            "generation": self.generation,
            "role": self.role,
            "niche": self.niche,
            "item_scores": dict(self.item_scores),
            "slice_scores": dict(self.slice_scores),
            "objectives": dict(self.objectives),
            "failure_traces": list(self.failure_traces),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EliteEntry:
        return cls(
            candidate=Candidate.from_dict(d["candidate"]),
            result=CascadeResult.from_dict(d["result"]),
            generation=int(d.get("generation", 0)),
            role=str(d.get("role", "external")),
            niche=str(d.get("niche", "default")),
            item_scores={str(k): float(v) for k, v in (d.get("item_scores") or {}).items()},
            slice_scores={str(k): float(v) for k, v in (d.get("slice_scores") or {}).items()},
            objectives={str(k): float(v) for k, v in (d.get("objectives") or {}).items()},
            failure_traces=tuple(str(x) for x in (d.get("failure_traces") or ())),
        )


def _as_skill_deck(payload: Any) -> SkillDeck | None:
    if isinstance(payload, SkillDeck):
        return payload
    if isinstance(payload, Mapping) and "cards" in payload:
        try:
            return SkillDeck.from_dict(payload)
        except (TypeError, ValueError):
            return None
    return try_parse_skill_deck(payload)


def render_measured_lineage(parent: EliteEntry, history: Sequence[EliteEntry], *, max_hops: int = 4) -> str:
    """Show the most recent measured parent-child comparisons, oldest first."""
    if not (parent.candidate.meta.get("parent_id") or parent.candidate.meta.get("parent_cid")):
        return ""
    by_id = {entry.result.candidate_id: entry for entry in history}
    seen = {parent.result.candidate_id}
    lines = []
    child = parent
    for _ in range(max_hops):
        meta = child.candidate.meta
        cid = meta.get("parent_id") or meta.get("parent_cid")
        if not isinstance(cid, str) or cid in seen or cid not in by_id:
            break
        ancestor = by_id[cid]
        if not child.result.is_full_eval or not ancestor.result.is_full_eval:
            break
        before, after = ancestor.score, child.score
        if before is None or after is None or not (math.isfinite(before) and math.isfinite(after)):
            break
        line = (
            f"  - {cid} (score={before:.8g}) -> {child.result.candidate_id} "
            f"(score={after:.8g}, delta={after - before:+.6g})"
        )
        shared = child.slice_scores.keys() & ancestor.slice_scores.keys()
        if shared:
            line += " | slice deltas: " + ", ".join(
                f"{k}={child.slice_scores[k] - ancestor.slice_scores[k]:+.6g}" for k in sorted(shared)
            )
        try:
            deck = _as_skill_deck(child.candidate.payload)
            previous = _as_skill_deck(ancestor.candidate.payload)
            if deck and previous:
                line += f" | cards: {deck.diff_summary(previous) or 'unchanged'}"
        except (AttributeError, TypeError, ValueError, RuntimeError):
            line += " | card changes unavailable"
        lines.append(line)
        seen.add(cid)
        child = ancestor
    return "\n".join(reversed(lines))


@dataclass(frozen=True)
class ProposalContext:
    """Structured context passed to a user's proposer for a single generation slot."""

    generation: int
    slot: int
    batch_size: int
    role: SlotRole
    directive: str
    parents: tuple[EliteEntry, ...]
    champion_metrics: dict[str, Any]
    leaderboard: tuple[EliteEntry, ...]
    recent_asi: tuple[str, ...]
    diversity: dict[str, Any]
    niche_target: str | None = None
    hide_champion: bool = False
    focus_component: str | None = None
    parent_failures: tuple[str, ...] = ()
    worst_items: tuple[tuple[str, float], ...] = ()
    complementary_items: tuple[str, ...] = ()
    meta_guidance: str | None = None
    proposer_name: str | None = None
    island_velocity: float | None = None
    recurring_errors: tuple[str, ...] = ()
    advisor_notes: str | None = None
    trajectory_digest: dict[str, Any] = field(default_factory=dict)
    is_navigator: bool = False
    parent_lineages: tuple[str, ...] = ()

    def to_prompt_context(self, *, max_payload_chars: int | None = None) -> str:
        """Format a ready-to-use reflection block for LLM-based proposers.

        When ``hide_champion`` is ``True`` (``"explore"`` slots), the incumbent champion's
        payload is intentionally omitted so reflective models invent structurally distinct
        candidates instead of making tiny local edits.

        Parent payloads are rendered whole by default, because a proposer cannot refine code
        it cannot see. Pass ``max_payload_chars`` only when the prompt must stay under a size:
        a longer payload is then cut and ends with ``... [truncated]``.
        """
        lines = [
            f"Generation {self.generation}, Slot {self.slot + 1}/{self.batch_size} | Role: {self.role.upper()}",
            f"DIRECTIVE: {self.directive}",
        ]
        if self.focus_component:
            lines.append(
                f"FOCUS COMPONENT: Primarily modify '{self.focus_component}' while keeping "
                "other components stable unless a coordinated change is clearly required."
            )
        if self.niche_target and self.island_velocity is not None and self.island_velocity < 0.25:
            lines.append(
                f"ISLAND MOMENTUM ({self.niche_target}): local improvement velocity is low "
                f"({self.island_velocity:.2f}) — take a bolder structural change tailored to {self.niche_target}."
            )
        if self.meta_guidance:
            lines.append(f"STRATEGIC META-GUIDANCE: {self.meta_guidance}")
        if self.advisor_notes:
            lines.append("SEARCH TRAJECTORY ADVISOR NOTES:")
            lines.append(self.advisor_notes)
        if self.is_navigator and self.trajectory_digest:
            lines.append("SEARCH TRAJECTORY DIGEST:")
            lines.append(format_trajectory_digest(self.trajectory_digest))
        if self.diversity.get("clustering_detected"):
            lines.append(
                "DIVERSITY ALERT: Recent proposals clustered narrowly without frontier gain "
                f"(spread_ratio={self.diversity.get('recent_spread_ratio')}, "
                f"frontier_gain={self.diversity.get('recent_frontier_gain')}, "
                f"velocity={self.diversity.get('improvement_velocity')}). "
                "Take a structurally distinct swing rather than a small tweak."
            )

        if self.leaderboard:
            lines.append("")
            lines.append("TOP ARCHIVE:")
            for entry in self.leaderboard:
                sc = f"{entry.score:.4g}" if entry.score is not None else "N/A"
                hyp = f" | {entry.candidate.hypothesis[:90]}" if entry.candidate.hypothesis else ""
                by = entry.candidate.meta.get("proposer")
                by_txt = f", by={by}" if by else ""
                lines.append(
                    f"  - {entry.result.candidate_id} (g={entry.generation}, niche={entry.niche}{by_txt}): "
                    f"score={sc}{hyp}"
                )

        lines.append("")
        if self.hide_champion:
            champ_sc = self.champion_metrics.get("score")
            sc_txt = f"{champ_sc:.4g}" if isinstance(champ_sc, (int, float)) else "N/A"
            lines.append(
                f"TARGET TO BEAT: current #1 score={sc_txt} "
                f"(probes={self.champion_metrics.get('probe_scalars', {})}). "
                "Champion payload intentionally hidden for this explore slot — design a fresh approach."
            )
        elif self.parents:
            for idx, parent in enumerate(self.parents, start=1):
                sc = f"{parent.score:.4g}" if parent.score is not None else "N/A"
                label = f"PARENT {idx}" if len(self.parents) > 1 else "PARENT"
                slices_txt = ""
                if parent.slice_scores:
                    s_items = ", ".join(f"{k}={v:.4g}" for k, v in sorted(parent.slice_scores.items()))
                    slices_txt = f", slices={{{s_items}}}"
                by = parent.candidate.meta.get("proposer")
                by_txt = f", by={by}" if by else ""
                lines.append(
                    f"{label} ({parent.result.candidate_id}, niche={parent.niche}{by_txt}, score={sc}{slices_txt}):"
                )
                payload_txt = _render_payload(parent.candidate.payload, max_chars=max_payload_chars)
                lines.append(payload_txt)
                lines.append("")
            if any(self.parent_lineages):
                lines.append("MEASURED ANCESTOR LINEAGE (anti-recency check)")
                hops = (line for lineage in self.parent_lineages for line in lineage.splitlines())
                lines.extend(dict.fromkeys(hops))
                lines.append(
                    "Judge parent edits strictly by measured score and slice deltas above; never assume a "
                    "later edit improved over an earlier checkpoint unless its measured score confirms it."
                )
                lines.append("")

        if self.complementary_items:
            lines.append(
                "COMPLEMENTARY ADVANTAGE (Parent 2 outperforms Parent 1 on these items — preserve both): "
                + ", ".join(self.complementary_items)
            )
        if self.worst_items:
            items_txt = ", ".join(f"{k}={v:.4g}" for k, v in self.worst_items)
            lines.append(f"LOWEST-SCORING ITEMS ON PARENT: {items_txt}")
        if self.parent_failures:
            lines.append("PARENT FAILURE TRACES (fix these specific failure modes):")
            for trace in self.parent_failures:
                lines.append(f"  - {trace}")

        if self.recurring_errors:
            lines.append("RECURRING FAILURE MODES TO AVOID:")
            for err_line in self.recurring_errors:
                lines.append(f"  - {err_line}")

        if self.recent_asi:
            lines.append("RECENT SPECEVAL DIAGNOSTICS (early exits & failures):")
            lines.extend(self.recent_asi)

        return "\n".join(lines).strip()


@dataclass
class EvolutionResult:
    """Summary returned by ``SpecEvolve.run()`` or ``SpecEvolve.summary()``."""

    best_candidate: Candidate | None
    best_result: CascadeResult | None
    elites: dict[str, EliteEntry]
    pareto_front: list[EliteEntry]
    history: list[EliteEntry]
    generations: int
    total_cost: float
    eval_stats: dict[str, Any]
    clone_skips: int
    novelty_rejections: int
    failed_proposals: int
    clustering_triggers: int
    meta_guidance_calls: int
    improvement_velocity: float
    role_counts: dict[str, int]
    role_improvements: dict[str, int]
    proposer_stats: dict[str, dict[str, Any]]
    stopped_reason: str
    slice_elites: dict[str, EliteEntry] = field(default_factory=dict)
    advisor_calls: int = 0
    navigator_interventions: int = 0
    recurring_errors: list[dict[str, Any]] = field(default_factory=list)
    trajectory_digest: dict[str, Any] = field(default_factory=dict)


def _render_payload(payload: Any, *, max_chars: int | None = None) -> str:
    if isinstance(payload, str):
        txt = payload
    else:
        try:
            txt = json.dumps(payload, indent=2, sort_keys=True, default=str)
        except TypeError:
            txt = repr(payload)
    if max_chars is not None and len(txt) > max_chars:
        return txt[:max_chars] + "\n... [truncated]"
    return txt


def _payload_to_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="ignore")
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return repr(payload)


def _token_shingles(candidate: Candidate) -> frozenset[str]:
    """Unigram + bigram token shingles for stdlib near-duplicate novelty detection."""
    tokens = _TOKEN_RE.findall(_payload_to_text(candidate.payload).lower())
    # Short symbolic/numeric payloads are already guarded by exact fingerprint hashing
    if len(tokens) < 6:
        return frozenset()
    shingles = set(tokens)
    for i in range(len(tokens) - 1):
        shingles.add(f"{tokens[i]} {tokens[i + 1]}")
    return frozenset(shingles)


def _shingle_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _default_fingerprint(candidate: Candidate) -> Hashable | None:
    payload = candidate.payload
    if isinstance(payload, str):
        norm = " ".join(payload.split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if isinstance(payload, bytes):
        return hashlib.sha256(payload).hexdigest()
    if isinstance(payload, (int, float, bool)):
        return (type(payload).__name__, payload)
    try:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _coerce_candidate(
    raw: Candidate | Any,
    *,
    default_id: str,
    default_context: str | None = None,
) -> Candidate:
    if isinstance(raw, Candidate):
        cid = raw.candidate_id or default_id
        ctx = raw.context if raw.context is not None else default_context
        return Candidate(
            payload=raw.payload,
            candidate_id=cid,
            context=ctx,
            niche=raw.niche,
            hypothesis=raw.hypothesis,
            meta=dict(raw.meta),
        )
    return Candidate(payload=raw, candidate_id=default_id, context=default_context)


def _role_directive(
    role: SlotRole,
    *,
    niche_target: str | None = None,
    clustered: bool = False,
    focus_component: str | None = None,
    parent_is_champ: bool = True,
) -> str:
    comp_hint = f" Focus primarily on component '{focus_component}'." if focus_component else ""
    if role == "exploit":
        if not parent_is_champ:
            return (
                "The #1 elite has stalled — advance this competitive Pareto contender with targeted, "
                "evidence-driven structural improvements to overtake #1." + comp_hint
            )
        return (
            "Refine the current #1 elite with targeted, evidence-driven improvements using the diagnostics."
            + comp_hint
        )
    if role == "niche":
        if niche_target and niche_target.startswith("slice:"):
            sname = niche_target[len("slice:") :]
            return (
                f"Mutate this specialist to push slice '{sname}' substantially higher "
                "without regressing overall performance." + comp_hint
            )
        target = f" in niche '{niche_target}'" if niche_target else ""
        return (
            f"Mutate the specialist elite{target} to push its distinct strategy higher rather than "
            "collapsing toward the #1 overall solution." + comp_hint
        )
    if role == "crossover":
        return "Combine the complementary strengths of the two distinct parent elites into a stronger hybrid."
    prefix = "Proposals are clustering narrowly — break out of the local basin. " if clustered else ""
    return (
        f"{prefix}Clean-slate exploration: invent a structurally distinct approach from scratch "
        "without copying the incumbent champion. Weak ideas exit cheaply in SpecEval, so take bold swings."
    )


def _dominates(a: Mapping[str, float], b: Mapping[str, float], keys: Sequence[str]) -> bool:
    ge_all = True
    gt_any = False
    for k in keys:
        va = a.get(k, float("-inf"))
        vb = b.get(k, float("-inf"))
        if va < vb - 1e-12:
            ge_all = False
            break
        if va > vb + 1e-12:
            gt_any = True
    return ge_all and gt_any


class SpecEvolve:
    """Built-in MAP-Elites + GEPA Pareto + AdaEvolve/ShinkaEvolve loop powered by ``SpecEval``.

    Supports both:
    - **Integrated mode (``run`` / ``step``):** pass a single ``propose_fn`` or a dict of named
      proposers (e.g. ``{"fast": haiku_fn, "deep": opus_fn}`` routed via cost-normalized UCB1),
      plus optional ``max_workers``, ``cost_budget``, ``timeout_s``, and ``journal_path``.
    - **Sans-I/O distributed mode (``ask`` / ``tell``):** request ``ProposalContext`` batches,
      propose and evaluate on remote workers (e.g., Modal/Ray), and report results back via ``tell``.
    """

    def __init__(
        self,
        evaluator: SpecEval | Sequence[Probe],
        *,
        seeds: Sequence[Candidate | Any] | None = None,
        batch_size: int = 4,
        niche_fn: Callable[[Candidate, CascadeResult], str | Sequence[str] | None] | None = None,
        item_scores_fn: Callable[[Candidate, CascadeResult], Mapping[str, float] | None] | None = None,
        slice_scores_fn: Callable[[Candidate, CascadeResult], Mapping[str, float] | None] | None = None,
        objectives_fn: Callable[[Candidate, CascadeResult], Mapping[str, float] | None] | None = None,
        failure_traces_fn: Callable[[Candidate, CascadeResult], Sequence[str] | None] | None = None,
        component_keys: Sequence[str] | None = None,
        fingerprint_fn: Callable[[Candidate], Hashable | None] | None = _default_fingerprint,
        similarity_fn: Callable[[Candidate, Candidate], float] | None = None,
        max_similarity: float | None = 0.88,
        curate_batch_fn: Callable[[list[Candidate], list[ProposalContext]], Sequence[Candidate | None]]
        | None = None,
        meta_guidance_fn: Callable[[EvolutionResult, list[dict[str, Any]]], str | None] | None = None,
        meta_guidance_cooldown: int = 3,
        advisor_fn: Callable[[dict[str, Any], str | None], str | None] | None = None,
        advisor_interval: int = 4,
        auto_ast_niches: bool = True,
        allow_text_niches: bool = False,
        ast_n_clusters: int = 8,
        ast_recluster_every: int = 12,
        max_error_knowledge: int = 24,
        explore_fraction: float = 0.25,
        clustered_explore_fraction: float = 0.50,
        velocity_beta: float = 0.70,
        ucb_c: float = 1.2,
        proposer_costs: Mapping[str, float] | None = None,
        proposer_schedule: ProposerSchedule = "ucb1",
        max_clone_retries: int = 2,
        asi_window: int = 6,
        max_failure_traces: int = 5,
        leaderboard_size: int = 6,
        journal_path: str | Path | None = None,
        resume: bool = True,
        catch_exceptions: bool = True,
        seed: int = 0,
        **speceval_kwargs: Any,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (0.0 <= explore_fraction <= 1.0):
            raise ValueError(f"explore_fraction must be in [0, 1], got {explore_fraction}")
        if not (0.0 <= clustered_explore_fraction <= 1.0):
            raise ValueError(
                f"clustered_explore_fraction must be in [0, 1], got {clustered_explore_fraction}"
            )
        if max_similarity is not None and not (0.0 < max_similarity <= 1.0):
            raise ValueError(f"max_similarity must be in (0, 1] or None, got {max_similarity}")
        if not (0.0 <= velocity_beta < 1.0):
            raise ValueError(f"velocity_beta must be in [0, 1), got {velocity_beta}")
        if proposer_schedule not in ("ucb1", "round_robin", "all_parallel"):
            raise ValueError(
                f"proposer_schedule must be 'ucb1', 'round_robin', or 'all_parallel', got {proposer_schedule!r}"
            )

        if isinstance(evaluator, SpecEval):
            if speceval_kwargs:
                raise ValueError(
                    "Do not pass SpecEval keyword arguments when passing a pre-built SpecEval instance"
                )
            self.evaluator = evaluator
        else:
            if "policy" not in speceval_kwargs:
                policy_kwargs: dict[str, Any] = {"exit_mode": "expected_value", "ev_ratio": 0.25}
                for key in ("alpha", "threshold", "min_warmup", "audit_rate", "score_bounds"):
                    if key in speceval_kwargs:
                        policy_kwargs[key] = speceval_kwargs.pop(key)
                speceval_kwargs["policy"] = AdaptiveVOIPolicy(**policy_kwargs)
            self.evaluator = SpecEval(evaluator, seed=seed, **speceval_kwargs)

        self.batch_size = int(batch_size)
        self.niche_fn = niche_fn
        self.item_scores_fn = item_scores_fn
        self.slice_scores_fn = slice_scores_fn
        self.objectives_fn = objectives_fn
        self.failure_traces_fn = failure_traces_fn
        self.component_keys: tuple[str, ...] | None = (
            tuple(str(k) for k in component_keys) if component_keys is not None else None
        )
        self.fingerprint_fn = fingerprint_fn
        self.similarity_fn = similarity_fn
        self.max_similarity: float | None = None if max_similarity is None else float(max_similarity)
        self.curate_batch_fn = curate_batch_fn
        self.meta_guidance_fn = meta_guidance_fn
        self.meta_guidance_cooldown = max(1, int(meta_guidance_cooldown))
        self.advisor_fn = advisor_fn
        self.advisor_interval = max(1, int(advisor_interval))
        self.auto_ast_niches = bool(auto_ast_niches)
        self.allow_text_niches = bool(allow_text_niches)
        self.max_error_knowledge = max(1, int(max_error_knowledge))
        self.explore_fraction = float(explore_fraction)
        self.clustered_explore_fraction = float(clustered_explore_fraction)
        self.velocity_beta = float(velocity_beta)
        self.ucb_c = float(ucb_c)
        self.proposer_costs: dict[str, float] = {
            str(k): max(1e-6, float(v)) for k, v in (proposer_costs or {}).items()
        }
        self.proposer_schedule: ProposerSchedule = proposer_schedule
        self.max_clone_retries = max(0, int(max_clone_retries))
        self.asi_window = max(1, int(asi_window))
        self.max_failure_traces = max(1, int(max_failure_traces))
        self.leaderboard_size = max(1, int(leaderboard_size))
        self.journal_path: Path | None = Path(journal_path) if journal_path is not None else None
        self.catch_exceptions = bool(catch_exceptions)
        self.rng = random.Random(seed)

        self.generation: int = 0
        self.history: list[EliteEntry] = []
        self.elites: dict[str, EliteEntry] = {}
        self._slice_elites: dict[str, tuple[float, EliteEntry]] = {}
        self._feature_specialists: dict[str, tuple[float, EliteEntry]] = {}
        self._niche_pulls: dict[str, int] = {}
        self._niche_rewards: dict[str, float] = {}
        self._niche_velocity: dict[str, float] = {}
        self._niche_attempts: dict[str, int] = {}
        self._niche_last_improved_gen: dict[str, int] = {}
        self._ast_archive = AstClusterArchive(
            n_clusters=ast_n_clusters,
            recluster_every=ast_recluster_every,
            allow_text_features=self.allow_text_niches,
        )
        self._error_knowledge: dict[str, dict[str, Any]] = {}
        self._pareto_visits: dict[str, int] = {}
        self._exploit_visits: dict[str, int] = {}
        self._component_visits: dict[str, int] = {}
        self._seen_fingerprints: set[Hashable] = set()
        self._archived_shingles: list[tuple[Candidate, frozenset[str]]] = []
        self._recent_asi: list[str] = []
        self._recent_dup_flags: list[bool] = []
        self._best_score: float | None = None
        self._gen_start_best: float | None = None
        self._velocity_ema: float = 1.0
        self._active_meta_guidance: str | None = None
        self._last_meta_gen: int = -10_000
        self.meta_guidance_calls: int = 0
        self._active_advisor_notes: str | None = None
        self._last_advisor_gen: int = 0
        self.advisor_calls: int = 0
        self._last_navigator_gen: int = 0
        self.navigator_interventions: int = 0
        self.best_entry: EliteEntry | None = None
        self.clone_skips: int = 0
        self.novelty_rejections: int = 0
        self.failed_proposals: int = 0
        self.clustering_triggers: int = 0
        self.role_counts: dict[str, int] = {}
        self.role_improvements: dict[str, int] = {}
        self._proposer_calls: dict[str, int] = {}
        self._proposer_rewards: dict[str, float] = {}
        self._proposer_wins: dict[str, int] = {}
        self._eval_counter: int = 0
        self._restoring: bool = False

        if self.journal_path is not None and resume and self.journal_path.exists():
            self._restore_journal(self.journal_path)

        if seeds:
            self.seed(seeds)

    @staticmethod
    def _speceval_ledger_path(journal_path: Path) -> Path:
        return Path(f"{journal_path}.speceval.jsonl")

    def _append_journal_row(self, obj: dict[str, Any]) -> None:
        if self.journal_path is None or self._restoring:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, default=str) + "\n")
        self.evaluator.save(self._speceval_ledger_path(self.journal_path))

    def _restore_journal(self, path: Path) -> None:
        self._restoring = True
        try:
            se_path = self._speceval_ledger_path(path)
            if se_path.exists() and not self.evaluator.records:
                for ln in se_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if obj.get("__speceval_meta__"):
                        for k, v in obj.get("cost_estimates", {}).items():
                            if k in self.evaluator.cost_estimates:
                                self.evaluator.cost_estimates[k] = float(v)
                        continue
                    rec = EvaluationRecord.from_dict(obj)
                    self.evaluator.add_record(rec, include_in_stats=True, update_costs=False)

            for ln in path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                kind = row.get("kind", "entry")
                if kind == "error":
                    self.failed_proposals += 1
                    msg = str(row.get("message", ""))
                    if msg:
                        self._append_asi(msg)
                        self._record_error_knowledge(
                            msg, generation=int(row.get("generation", self.generation))
                        )
                    continue
                if kind == "meta_guidance":
                    memo = str(row.get("memo", "")).strip()
                    if memo:
                        self._active_meta_guidance = memo
                        self._last_meta_gen = int(row.get("generation", self.generation))
                        self.meta_guidance_calls += 1
                    continue
                if kind == "advisor":
                    notes = str(row.get("notes", "")).strip()
                    if notes:
                        self._active_advisor_notes = notes
                        self._last_advisor_gen = int(row.get("generation", self.generation))
                        self.advisor_calls += 1
                    continue
                if kind == "navigator":
                    self._last_navigator_gen = max(
                        self._last_navigator_gen, int(row.get("generation", self.generation))
                    )
                    self.navigator_interventions += 1
                    continue
                if kind == "error_knowledge":
                    entries_map = row.get("entries")
                    if isinstance(entries_map, Mapping):
                        for sig, meta in entries_map.items():
                            if not isinstance(meta, Mapping):
                                continue
                            cur = self._error_knowledge.get(str(sig))
                            cnt = int(meta.get("count", 0))
                            lgen = int(meta.get("last_gen", 0))
                            sample = str(meta.get("sample", ""))
                            if cur is None:
                                self._error_knowledge[str(sig)] = {
                                    "count": cnt,
                                    "sample": sample,
                                    "last_gen": lgen,
                                }
                            else:
                                cur["count"] = max(int(cur["count"]), cnt)
                                cur["last_gen"] = max(int(cur["last_gen"]), lgen)
                                if sample and not cur.get("sample"):
                                    cur["sample"] = sample
                    continue
                entry = EliteEntry.from_dict(row.get("entry", row))
                self.generation = max(self.generation, entry.generation)
                self._eval_counter += 1
                self.tell(
                    entry.candidate,
                    entry.result,
                    role=entry.role,
                    generation=entry.generation,
                    item_scores=entry.item_scores or None,
                    slice_scores=entry.slice_scores or None,
                    objectives=entry.objectives or None,
                    failure_traces=entry.failure_traces or None,
                )
        finally:
            self._restoring = False

    def save(self, path: str | Path) -> None:
        """Persist full ``SpecEvolve`` archive and companion ``SpecEval`` ledger to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"kind": "entry", "entry": e.to_dict()}, default=str) for e in self.history]
        if self._active_meta_guidance:
            lines.append(
                json.dumps(
                    {
                        "kind": "meta_guidance",
                        "generation": self._last_meta_gen,
                        "memo": self._active_meta_guidance,
                    },
                    default=str,
                )
            )
        if self._active_advisor_notes:
            lines.append(
                json.dumps(
                    {
                        "kind": "advisor",
                        "generation": self._last_advisor_gen,
                        "notes": self._active_advisor_notes,
                    },
                    default=str,
                )
            )
        if self._error_knowledge:
            lines.append(
                json.dumps(
                    {"kind": "error_knowledge", "entries": self._error_knowledge},
                    default=str,
                )
            )
        target.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        self.evaluator.save(self._speceval_ledger_path(target))

    @classmethod
    def load(
        cls,
        path: str | Path,
        evaluator: SpecEval | Sequence[Probe],
        **kwargs: Any,
    ) -> SpecEvolve:
        """Restore a saved ``SpecEvolve`` run (and companion ``SpecEval`` ledger) from disk."""
        return cls(evaluator, journal_path=path, resume=True, **kwargs)

    def _append_asi(self, msg: str) -> None:
        self._recent_asi.append(msg)
        if len(self._recent_asi) > self.asi_window * 2:
            self._recent_asi = self._recent_asi[-self.asi_window * 2 :]

    def _record_error_knowledge(
        self,
        message: str,
        *,
        generation: int | None = None,
        seen_sigs: set[str] | None = None,
    ) -> None:
        sig = error_signature(message)
        if not sig:
            return
        if seen_sigs is not None:
            if sig in seen_sigs:
                return
            seen_sigs.add(sig)
        gen = self.generation if generation is None else int(generation)
        sample = " ".join(str(message).strip().split())[:140]
        cur = self._error_knowledge.get(sig)
        if cur is None:
            self._error_knowledge[sig] = {"count": 1, "sample": sample, "last_gen": gen}
            if len(self._error_knowledge) > self.max_error_knowledge:
                drop_sig = min(
                    self._error_knowledge,
                    key=lambda k: (
                        int(self._error_knowledge[k]["count"]),
                        int(self._error_knowledge[k]["last_gen"]),
                        k,
                    ),
                )
                del self._error_knowledge[drop_sig]
        else:
            cur["count"] = int(cur["count"]) + 1
            cur["last_gen"] = max(int(cur["last_gen"]), gen)
            if sample:
                cur["sample"] = sample

    def recurring_errors(self, *, min_count: int = 2, top_k: int = 6) -> list[dict[str, Any]]:
        """Return deduplicated recurring failure modes observed across the run."""
        rows = [
            {
                "signature": sig,
                "count": int(meta["count"]),
                "sample": str(meta["sample"]),
                "last_gen": int(meta["last_gen"]),
            }
            for sig, meta in self._error_knowledge.items()
            if int(meta["count"]) >= min_count
        ]
        rows.sort(key=lambda r: (-r["count"], -r["last_gen"], r["signature"]))
        return rows[: max(0, int(top_k))]

    def _format_recurring_errors(self, *, min_count: int = 2, top_k: int = 4) -> tuple[str, ...]:
        return tuple(
            f"({row['count']}x) {row['sample']}"
            for row in self.recurring_errors(min_count=min_count, top_k=top_k)
        )

    def _remember_candidate(self, cand: Candidate) -> None:
        fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
        if fp is not None:
            self._seen_fingerprints.add(fp)
        if self.max_similarity is not None:
            sh = frozenset() if self.similarity_fn is not None else _token_shingles(cand)
            self._archived_shingles.append((cand, sh))

    def _max_similarity_against(
        self,
        cand: Candidate,
        extra_pool: Sequence[tuple[Candidate, frozenset[str]]] = (),
        *,
        min_novel_shingles: int = 0,
    ) -> tuple[float, Candidate | None]:
        if self.max_similarity is None:
            return 0.0, None
        best_sim = 0.0
        best_match: Candidate | None = None
        if self.similarity_fn is not None:
            for other, _ in (*self._archived_shingles, *extra_pool):
                sim = float(self.similarity_fn(cand, other))
                if sim > best_sim:
                    best_sim = sim
                    best_match = other
            return best_sim, best_match

        cand_sh = _token_shingles(cand)
        if not cand_sh:
            return 0.0, None
        for other, other_sh in (*self._archived_shingles, *extra_pool):
            if not other_sh:
                continue
            if min_novel_shingles > 0 and len(cand_sh ^ other_sh) >= min_novel_shingles:
                continue
            sim = _shingle_jaccard(cand_sh, other_sh)
            if sim > best_sim:
                best_sim = sim
                best_match = other
        return best_sim, best_match

    def seed(self, candidates: Sequence[Candidate | Any]) -> list[EliteEntry]:
        """Evaluate initial Gen-0 seed candidates (skipping seeds already restored from journal)."""
        entries: list[EliteEntry] = []
        for idx, raw in enumerate(candidates):
            cand = _coerce_candidate(raw, default_id=f"seed_{idx:02d}")
            fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
            if fp is not None and fp in self._seen_fingerprints:
                continue
            res = self.evaluator.evaluate(
                cand.payload,
                candidate_id=cand.candidate_id,
                context=cand.context,
                meta={"role": "seed", "generation": 0, "hypothesis": cand.hypothesis, **cand.meta},
            )
            entries.append(self.tell(cand, res, role="seed", generation=0))
        return entries

    def _archive_score_spread(self) -> float:
        ranked = self._valid_ranked()
        evolved = [float(e.score) for e in ranked if e.role != "seed" and e.score is not None]
        if len(evolved) >= 4:
            # Measure spread across the active upper 75% of evolved candidates so weak
            # Gen-0 baseline seeds or single catastrophic outliers cannot inflate spread
            # and suppress improvement velocity during real breakthroughs.
            q75_idx = max(1, int(0.75 * (len(evolved) - 1)))
            evolved_spread = evolved[0] - evolved[q75_idx]
            if evolved_spread > 1e-6:
                return evolved_spread
        scores = [float(e.score) for e in ranked if e.score is not None]
        if len(scores) < 2:
            return 1.0
        return max(max(scores) - min(scores), 1e-6)

    def _update_velocity_after_generation(self) -> None:
        if self._gen_start_best is None or self._best_score is None:
            return
        gain = max(0.0, self._best_score - self._gen_start_best)
        norm_gain = min(1.0, 4.0 * gain / self._archive_score_spread())
        self._velocity_ema = self.velocity_beta * self._velocity_ema + (1.0 - self.velocity_beta) * (
            norm_gain * norm_gain
        )

    def _is_clustered(self) -> tuple[bool, dict[str, Any]]:
        div = dict(self.evaluator.diversity_stats())
        dup_rate = (
            sum(self._recent_dup_flags[-12:]) / len(self._recent_dup_flags[-12:])
            if self._recent_dup_flags
            else 0.0
        )
        div["recent_clone_rate"] = round(dup_rate, 3)
        div["improvement_velocity"] = round(self._velocity_ema, 4)
        clustered = bool(div.get("clustering_detected")) or dup_rate >= 0.35
        div["clustering_detected"] = clustered
        return clustered, div

    def _assign_niches(self, candidate: Candidate, result: CascadeResult) -> list[str]:
        niches, _ = self._assign_niches_with_ast(candidate, result)
        return niches

    def _assign_niches_with_ast(
        self, candidate: Candidate, result: CascadeResult
    ) -> tuple[list[str], tuple[float, ...] | None]:
        if self.niche_fn is not None:
            raw = self.niche_fn(candidate, result)
            if isinstance(raw, str):
                return [raw], None
            if raw is not None:
                niches = [str(x) for x in raw if x is not None and str(x)]
                if niches:
                    return niches, None
        if candidate.niche:
            return [candidate.niche], None
        if result.context:
            return [f"ctx:{result.context}"], None
        if self.auto_ast_niches:
            vec = (
                artifact_structural_features(candidate.payload, require_code=False)
                if self.allow_text_niches
                else ast_structural_features(candidate.payload, require_code=True)
            )
            if vec is not None:
                return [self._ast_archive.assign(vec)], vec
        return ["default"], None

    def _extract_item_scores(
        self,
        candidate: Candidate,
        result: CascadeResult,
        explicit: Mapping[str, float] | None,
    ) -> dict[str, float]:
        raw = explicit
        if raw is None and self.item_scores_fn is not None:
            raw = self.item_scores_fn(candidate, result)
        if raw is None and isinstance(result.meta.get("item_scores"), Mapping):
            raw = result.meta["item_scores"]
        if not raw:
            return {}
        return {str(k): float(v) for k, v in raw.items()}

    def _extract_slice_scores(
        self,
        candidate: Candidate,
        result: CascadeResult,
        explicit: Mapping[str, float] | None,
    ) -> dict[str, float]:
        raw = explicit
        if raw is None and self.slice_scores_fn is not None:
            raw = self.slice_scores_fn(candidate, result)
        if raw is None and isinstance(result.meta.get("slice_scores"), Mapping):
            raw = result.meta["slice_scores"]
        if raw is None and isinstance(result.meta.get("regime_means"), Mapping):
            raw = result.meta["regime_means"]
        if not raw:
            return {}
        return {str(k): float(v) for k, v in raw.items()}

    @property
    def slice_elites(self) -> dict[str, EliteEntry]:
        """Per-slice / per-regime specialist elites tracked independently of overall rank."""
        return {k: entry for k, (_, entry) in self._slice_elites.items()}

    def _extract_objectives(
        self,
        candidate: Candidate,
        result: CascadeResult,
        explicit: Mapping[str, float] | None,
    ) -> dict[str, float]:
        raw = explicit
        if raw is None and self.objectives_fn is not None:
            raw = self.objectives_fn(candidate, result)
        if raw is None and isinstance(result.meta.get("objectives"), Mapping):
            raw = result.meta["objectives"]
        if not raw:
            return {}
        return {str(k): float(v) for k, v in raw.items()}

    def _extract_failure_traces(
        self,
        candidate: Candidate,
        result: CascadeResult,
        explicit: Sequence[str] | None,
    ) -> tuple[str, ...]:
        raw = explicit
        if raw is None and self.failure_traces_fn is not None:
            raw = self.failure_traces_fn(candidate, result)
        if raw is None and isinstance(result.meta.get("failure_traces"), Sequence):
            meta_traces = result.meta["failure_traces"]
            if not isinstance(meta_traces, (str, bytes)):
                raw = meta_traces
        if not raw:
            return ()
        return tuple(str(x) for x in raw[: self.max_failure_traces * 2])

    def _record_proposer_outcome(self, proposer_name: str | None, reward: float, won_frontier: bool) -> None:
        if not proposer_name:
            return
        self._proposer_calls[proposer_name] = self._proposer_calls.get(proposer_name, 0) + 1
        self._proposer_rewards[proposer_name] = self._proposer_rewards.get(proposer_name, 0.0) + reward
        if won_frontier:
            self._proposer_wins[proposer_name] = self._proposer_wins.get(proposer_name, 0) + 1

    def _select_proposer(
        self,
        proposers: Mapping[str, ProposerFn],
        pending_pulls: Mapping[str, int] | None = None,
    ) -> str:
        names = list(proposers.keys())
        if len(names) == 1:
            return names[0]
        pend = pending_pulls or {}
        # Explore every proposer at least once before bandit exploitation
        for name in names:
            if self._proposer_calls.get(name, 0) + pend.get(name, 0) == 0:
                return name
        total_pulls = sum(self._proposer_calls.get(n, 0) + pend.get(n, 0) for n in names)
        best_name = names[0]
        best_ucb = float("-inf")
        for name in names:
            obs_pulls = self._proposer_calls.get(name, 0)
            eff_pulls = obs_pulls + pend.get(name, 0)
            mean_r = (self._proposer_rewards.get(name, 0.0) / obs_pulls) if obs_pulls > 0 else 0.5
            cost = self.proposer_costs.get(name, 1.0)
            ucb = (mean_r / cost) + self.ucb_c * math.sqrt(
                math.log(total_pulls + 1.0) / max(1, eff_pulls)
            ) / math.sqrt(cost)
            if ucb > best_ucb:
                best_ucb = ucb
                best_name = name
        return best_name

    def tell(
        self,
        candidate: Candidate | Any,
        result: CascadeResult,
        *,
        role: str = "external",
        generation: int | None = None,
        item_scores: Mapping[str, float] | None = None,
        slice_scores: Mapping[str, float] | None = None,
        objectives: Mapping[str, float] | None = None,
        failure_traces: Sequence[str] | None = None,
        niche_target: str | None = None,
        proposer_name: str | None = None,
    ) -> EliteEntry:
        """Ingest an evaluated candidate into the MAP-Elites + GEPA Pareto archive."""
        gen = self.generation if generation is None else int(generation)
        cand = _coerce_candidate(
            candidate,
            default_id=result.candidate_id,
            default_context=result.context,
        )
        if proposer_name and "proposer" not in cand.meta:
            cand.meta["proposer"] = proposer_name
        eff_proposer = proposer_name or (str(cand.meta["proposer"]) if cand.meta.get("proposer") else None)
        eff_niche_target = niche_target or (
            str(result.meta["niche_target"]) if result.meta.get("niche_target") else None
        )

        self._remember_candidate(cand)

        niches, ast_vec = self._assign_niches_with_ast(cand, result)
        primary_niche = niches[0]
        parsed_items = self._extract_item_scores(cand, result, item_scores)
        parsed_slices = self._extract_slice_scores(cand, result, slice_scores)
        parsed_objs = self._extract_objectives(cand, result, objectives)
        parsed_traces = self._extract_failure_traces(cand, result, failure_traces)

        entry = EliteEntry(
            candidate=cand,
            result=result,
            generation=gen,
            role=role,
            niche=primary_niche,
            item_scores=parsed_items,
            slice_scores=parsed_slices,
            objectives=parsed_objs,
            failure_traces=parsed_traces,
        )
        entry_idx = len(self.history)
        self.history.append(entry)
        self.role_counts[role] = self.role_counts.get(role, 0) + 1

        if result.exited_early or result.invalid:
            self._append_asi(self.evaluator.format_asi(result, include_steps=False))

        cand_err_sigs: set[str] = set()
        if result.invalid:
            err_msg = result.exit_reason or f"invalid at {result.exit_stage}"
            self._record_error_knowledge(err_msg, generation=gen, seen_sigs=cand_err_sigs)
        recorded_traces = 0
        for trace in parsed_traces:
            if not result.invalid and _is_score_summary_trace(trace):
                continue
            self._record_error_knowledge(trace, generation=gen, seen_sigs=cand_err_sigs)
            recorded_traces += 1
            if recorded_traces >= 3:
                break

        improved_frontier = False
        improved_niche = False
        improved_slice = False
        improved_target_slice = False
        target_slice_delta = 0.0
        survived_full = not result.invalid and not result.exited_early and result.score is not None

        if survived_full:
            sc = float(result.score)  # type: ignore[arg-type]
            if ast_vec is not None:
                assigned_niche, remap = self._ast_archive.add(entry_idx, ast_vec)
                if remap is not None:
                    for old_k in [k for k in self.elites if k.startswith("ast_")]:
                        del self.elites[old_k]
                    for r_idx, new_niche in remap.items():
                        if isinstance(r_idx, int) and 0 <= r_idx < len(self.history):
                            updated = replace(self.history[r_idx], niche=new_niche)
                            self.history[r_idx] = updated
                            cur_ast = self.elites.get(new_niche)
                            if updated.score is not None and (
                                cur_ast is None or cur_ast.score is None or updated.score > cur_ast.score
                            ):
                                self.elites[new_niche] = updated
                    for k, el in self.elites.items():
                        if k.startswith("ast_"):
                            self._niche_last_improved_gen[k] = el.generation
                    entry = self.history[entry_idx]
                    primary_niche = assigned_niche
                    niches = [assigned_niche]
                    cur_assigned = self.elites.get(assigned_niche)
                    if (
                        cur_assigned is not None
                        and cur_assigned.result.candidate_id == entry.result.candidate_id
                    ):
                        improved_niche = True
                    if self.best_entry is not None:
                        for h_ent in reversed(self.history):
                            if h_ent.result.candidate_id == self.best_entry.result.candidate_id:
                                self.best_entry = h_ent
                                break
                elif assigned_niche != primary_niche:
                    entry = replace(entry, niche=assigned_niche)
                    self.history[entry_idx] = entry
                    primary_niche = assigned_niche
                    niches = [assigned_niche]

            improved_frontier = self._best_score is None or sc > self._best_score
            if improved_frontier:
                self._best_score = sc
                self.best_entry = entry
                if role != "seed":
                    self.role_improvements[role] = self.role_improvements.get(role, 0) + 1
                    # Clear stale stall memo once a real frontier breakthrough lands
                    self._active_meta_guidance = None

            for niche in niches:
                cur = self.elites.get(niche)
                if cur is None or cur.score is None or sc > cur.score:
                    self.elites[niche] = replace(entry, niche=niche)
                    self._niche_last_improved_gen[niche] = gen
                    improved_niche = True

            for sname, sval in parsed_slices.items():
                cur_sl = self._slice_elites.get(sname)
                better_slice = (
                    cur_sl is None
                    or sval > cur_sl[0] + 1e-12
                    or (
                        abs(sval - cur_sl[0]) <= 1e-12
                        and (cur_sl[1].score is None or sc > float(cur_sl[1].score))
                    )
                )
                if better_slice:
                    prev_sval = cur_sl[0] if cur_sl is not None else sval
                    self._slice_elites[sname] = (float(sval), replace(entry, niche=f"slice:{sname}"))
                    self._niche_last_improved_gen[f"slice:{sname}"] = gen
                    improved_slice = True
                    if eff_niche_target == f"slice:{sname}":
                        improved_target_slice = True
                        target_slice_delta = max(0.0, float(sval) - prev_sval)

            for pname, pval in result.probe_scalars.items():
                probe = self.evaluator.probes.get(pname)
                if probe is not None and (probe.is_target or probe.is_validation):
                    continue
                cur_sp = self._feature_specialists.get(pname)
                if cur_sp is None or pval > cur_sp[0]:
                    self._feature_specialists[pname] = (float(pval), entry)

        attempt_keys = set(niches)
        if eff_niche_target:
            attempt_keys.add(eff_niche_target)
        for ak in attempt_keys:
            self._niche_attempts[ak] = self._niche_attempts.get(ak, 0) + 1

        # Update UCB1 rewards and per-island local improvement velocity
        reward = (
            1.0
            if improved_frontier
            else (
                0.65
                if improved_target_slice
                else (0.5 if (improved_niche or improved_slice) else (0.2 if survived_full else 0.0))
            )
        )
        if eff_niche_target:
            self._niche_rewards[eff_niche_target] = self._niche_rewards.get(eff_niche_target, 0.0) + reward
            prev_v = self._niche_velocity.get(eff_niche_target, 1.0)
            if improved_frontier:
                local_sig = 1.0
            elif improved_target_slice:
                spread = self._archive_score_spread()
                local_sig = max(0.5, min(1.0, 4.0 * target_slice_delta / spread))
            elif improved_niche or improved_slice:
                local_sig = 0.5
            else:
                local_sig = 0.0
            self._niche_velocity[eff_niche_target] = self.velocity_beta * prev_v + (
                1.0 - self.velocity_beta
            ) * (local_sig * local_sig)
        if role != "seed":
            self._record_proposer_outcome(eff_proposer, reward, improved_frontier)

        self._append_journal_row({"kind": "entry", "entry": entry.to_dict()})
        return entry

    def _valid_ranked(self) -> list[EliteEntry]:
        valid = [
            e
            for e in self.history
            if not e.result.invalid and not e.result.exited_early and e.score is not None
        ]
        valid.sort(key=lambda e: float(e.score), reverse=True)  # type: ignore[arg-type]
        return valid

    def _instance_pareto_weights(self) -> dict[str, tuple[float, EliteEntry]]:
        """GEPA instance-level Pareto frontier: non-dominated candidates winning >= 1 item."""
        valid = [e for e in self._valid_ranked() if e.item_scores]
        if not valid:
            return {}
        all_items = sorted({k for e in valid for k in e.item_scores})
        nondominated = [
            cand
            for cand in valid
            if not any(
                other is not cand and _dominates(other.item_scores, cand.item_scores, all_items)
                for other in valid
            )
        ]
        if not nondominated:
            nondominated = valid

        best_per_item: dict[str, float] = {}
        for entry in nondominated:
            for item_id, val in entry.item_scores.items():
                cur = best_per_item.get(item_id)
                if cur is None or val > cur:
                    best_per_item[item_id] = val

        win_counts: dict[str, float] = {}
        by_id: dict[str, EliteEntry] = {}
        for item_id, best_v in best_per_item.items():
            winners = [e for e in nondominated if e.item_scores.get(item_id, float("-inf")) >= best_v - 1e-12]
            if not winners:
                continue
            share = 1.0 / len(winners)
            for w in winners:
                cid = w.result.candidate_id
                win_counts[cid] = win_counts.get(cid, 0.0) + share
                by_id[cid] = w
        return {cid: (wt, by_id[cid]) for cid, wt in win_counts.items()}

    def pareto_front(self) -> list[EliteEntry]:
        """Return the active Pareto frontier (multi-objective if ``objectives`` present, else per-item)."""
        valid = self._valid_ranked()
        with_objs = [e for e in valid if e.objectives]
        if with_objs:
            keys = sorted({k for e in with_objs for k in e.objectives})
            front: list[EliteEntry] = []
            for cand in with_objs:
                if not any(
                    other is not cand and _dominates(other.objectives, cand.objectives, keys)
                    for other in with_objs
                ):
                    front.append(cand)
            return front

        inst = self._instance_pareto_weights()
        if inst:
            ordered = sorted(
                inst.values(),
                key=lambda pair: (pair[0], pair[1].score if pair[1].score is not None else float("-inf")),
                reverse=True,
            )
            return [entry for _, entry in ordered]

        return [self.best_entry] if self.best_entry is not None else []

    def _pick_exploit_parent(self, gen: int) -> EliteEntry | None:
        """Select the exploit parent: focus on #1 while climbing, diversify across
        competitive Pareto/near-frontier elites once #1 stalls for >= 2 generations."""
        if self.best_entry is None:
            return None
        champ = self.best_entry
        champ_id = champ.result.candidate_id
        stagnant_gens = max(0, (gen - 1) - champ.generation)
        if stagnant_gens < 2:
            self._exploit_visits[champ_id] = self._exploit_visits.get(champ_id, 0) + 1
            return champ

        spread = self._archive_score_spread()
        best_sc = float(champ.score) if champ.score is not None else 0.0
        floor_sc = best_sc - max(1.0, 0.75 * spread)

        pool: dict[str, tuple[float, EliteEntry]] = {}
        inst = self._instance_pareto_weights()
        for cid, (wt, entry) in inst.items():
            if entry.score is not None and float(entry.score) >= floor_sc:
                pool[cid] = (max(1e-6, float(wt)), entry)
        for entry in self._valid_ranked()[:5]:
            cid = entry.result.candidate_id
            if cid not in pool and entry.score is not None and float(entry.score) >= floor_sc:
                pool[cid] = (1.0, entry)
        if champ_id not in pool:
            pool[champ_id] = (1.0, champ)

        if len(pool) <= 1:
            self._exploit_visits[champ_id] = self._exploit_visits.get(champ_id, 0) + 1
            return champ

        items = list(pool.items())
        weights = [wt / ((1.0 + self._exploit_visits.get(cid, 0)) ** 2) for cid, (wt, _) in items]
        total = sum(weights)
        chosen_cid, (_, chosen_entry) = items[-1]
        if total > 0.0:
            pick_r = self.rng.random() * total
            acc = 0.0
            for (cid, (_, entry)), w in zip(items, weights):
                acc += w
                if acc >= pick_r:
                    chosen_cid, chosen_entry = cid, entry
                    break
        self._exploit_visits[chosen_cid] = self._exploit_visits.get(chosen_cid, 0) + 1
        return chosen_entry

    def _pick_niche_elite(self) -> tuple[str | None, EliteEntry | None]:
        champ_id = self.best_entry.result.candidate_id if self.best_entry is not None else None
        spread = self._archive_score_spread()
        best_sc = (
            float(self.best_entry.score)
            if self.best_entry is not None and self.best_entry.score is not None
            else None
        )
        niche_floor = (best_sc - 1.5 * spread) if best_sc is not None else float("-inf")

        # Blend GEPA instance-Pareto weighted sampling with AdaEvolve UCB1 specialist islands:
        # when per-slice specialist islands exist, reserve ~70% of niche slots for UCB1 islands
        # so item-level Pareto outliers cannot starve structured slice specialists.
        inst = self._instance_pareto_weights()
        pareto_alts = [(cid, wt, entry) for cid, (wt, entry) in inst.items() if cid != champ_id]
        comp_pareto = [x for x in pareto_alts if x[2].score is not None and float(x[2].score) >= niche_floor]
        if comp_pareto:
            pareto_alts = comp_pareto
        has_slice_islands = bool(self._slice_elites)
        if pareto_alts and (not has_slice_islands or self.rng.random() < 0.30):
            weights = [wt / (1.0 + self._pareto_visits.get(cid, 0)) for cid, wt, _ in pareto_alts]
            total = sum(weights)
            if total > 0.0:
                pick_r = self.rng.random() * total
                acc = 0.0
                chosen_cid, _, chosen_entry = pareto_alts[-1]
                for (cid, _, entry), w in zip(pareto_alts, weights):
                    acc += w
                    if acc >= pick_r:
                        chosen_cid, chosen_entry = cid, entry
                        break
                self._pareto_visits[chosen_cid] = self._pareto_visits.get(chosen_cid, 0) + 1
                nkey = f"pareto:{chosen_entry.niche}"
                self._niche_pulls[nkey] = self._niche_pulls.get(nkey, 0) + 1
                return nkey, chosen_entry

        pool: list[tuple[str, EliteEntry]] = []
        seen_ids: set[str] = {champ_id} if champ_id is not None else set()

        # Per-slice specialist islands: keep EVERY slice eligible (including slices currently
        # led by the overall champion) so lagging slices led by #1 are never dropped from
        # specialist optimization.
        if self._slice_elites:
            for sname, (_, entry) in self._slice_elites.items():
                pool.append((f"slice:{sname}", entry))
                seen_ids.add(entry.result.candidate_id)

        for niche, entry in self.elites.items():
            if entry.result.candidate_id not in seen_ids:
                if has_slice_islands and entry.score is not None and float(entry.score) < niche_floor:
                    continue
                pool.append((niche, entry))
                seen_ids.add(entry.result.candidate_id)
        if not has_slice_islands:
            for entry in self.pareto_front():
                if entry.result.candidate_id not in seen_ids:
                    pool.append((f"pareto:{entry.niche}", entry))
                    seen_ids.add(entry.result.candidate_id)
            for pname, (_, entry) in self._feature_specialists.items():
                if entry.result.candidate_id not in seen_ids:
                    pool.append((f"specialist:{pname}", entry))
                    seen_ids.add(entry.result.candidate_id)

        if not pool:
            ranked = self._valid_ranked()
            if len(ranked) > 1:
                return ranked[1].niche, ranked[1]
            if self.best_entry is not None:
                return self.best_entry.niche, self.best_entry
            return None, None

        # AdaEvolve-style UCB1 niche allocation: try every island once (weakest / highest-headroom
        # slice islands first, then strongest behavioral niches), then balance reward vs uncertainty.
        total_pulls = sum(self._niche_pulls.get(k, 0) for k, _ in pool)

        def _ucb_score(item: tuple[str, EliteEntry]) -> tuple[int, float, float, float]:
            nkey, entry = item
            pulls = self._niche_pulls.get(nkey, 0)
            ov_sc = float(entry.score) if entry.score is not None else float("-inf")
            if pulls == 0:
                if nkey.startswith("slice:"):
                    sname = nkey[len("slice:") :]
                    sl_sc = self._slice_elites.get(sname, (float("inf"), entry))[0]
                    return (2, -sl_sc, ov_sc, self.rng.random())
                return (1, ov_sc, 0.0, self.rng.random())
            mean_r = self._niche_rewards.get(nkey, 0.0) / pulls
            ucb = mean_r + self.ucb_c * math.sqrt(math.log(total_pulls + 1.0) / pulls)
            return (0, ucb, ov_sc, self.rng.random())

        chosen_niche, chosen_entry = max(pool, key=_ucb_score)
        self._niche_pulls[chosen_niche] = self._niche_pulls.get(chosen_niche, 0) + 1
        return chosen_niche, chosen_entry

    def _pick_crossover_parents(self) -> tuple[tuple[EliteEntry, ...], tuple[str, ...]]:
        if self.best_entry is None:
            return (), ()
        p1 = self.best_entry

        if p1.item_scores:
            best_gain = 0.0
            best_partner: EliteEntry | None = None
            best_items: list[tuple[float, str]] = []
            for cand in self._valid_ranked():
                if cand.result.candidate_id == p1.result.candidate_id or not cand.item_scores:
                    continue
                gains = [
                    (cand.item_scores[k] - p1.item_scores[k], k)
                    for k in p1.item_scores
                    if k in cand.item_scores and cand.item_scores[k] > p1.item_scores[k] + 1e-12
                ]
                total_gain = sum(g for g, _ in gains)
                if total_gain > best_gain:
                    best_gain = total_gain
                    best_partner = cand
                    best_items = sorted(gains, reverse=True)
            if best_partner is not None:
                top_comp = tuple(k for _, k in best_items[: self.max_failure_traces])
                return (p1, best_partner), top_comp

        if p1.slice_scores:
            best_gain = 0.0
            best_partner = None
            best_slices: list[tuple[float, str]] = []
            for cand in self._valid_ranked():
                if cand.result.candidate_id == p1.result.candidate_id or not cand.slice_scores:
                    continue
                gains = [
                    (cand.slice_scores[k] - p1.slice_scores[k], k)
                    for k in p1.slice_scores
                    if k in cand.slice_scores and cand.slice_scores[k] > p1.slice_scores[k] + 1e-12
                ]
                total_gain = sum(g for g, _ in gains)
                if total_gain > best_gain:
                    best_gain = total_gain
                    best_partner = cand
                    best_slices = sorted(gains, reverse=True)
            if best_partner is not None:
                top_comp = tuple(k for _, k in best_slices[: self.max_failure_traces])
                return (p1, best_partner), top_comp

        _, partner = self._pick_niche_elite()
        if partner is not None and partner.result.candidate_id != p1.result.candidate_id:
            return (p1, partner), ()
        ranked = self._valid_ranked()
        for entry in ranked[1:]:
            if entry.result.candidate_id != p1.result.candidate_id:
                return (p1, entry), ()
        return (p1,), ()

    def _available_components(self, parents: tuple[EliteEntry, ...]) -> tuple[str, ...]:
        if self.component_keys is not None:
            return self.component_keys
        for parent in parents:
            payload = parent.candidate.payload
            if isinstance(payload, dict) and len(payload) >= 2 and all(isinstance(k, str) for k in payload):
                return tuple(sorted(payload.keys()))
        return ()

    def _pick_focus_component(self, role: SlotRole, parents: tuple[EliteEntry, ...]) -> str | None:
        if role not in ("exploit", "niche"):
            return None
        comps = self._available_components(parents)
        if not comps:
            return None
        chosen = min(comps, key=lambda k: (self._component_visits.get(k, 0), comps.index(k)))
        self._component_visits[chosen] = self._component_visits.get(chosen, 0) + 1
        return chosen

    def _effective_explore_fraction(self, clustered: bool) -> float:
        if clustered:
            return self.clustered_explore_fraction
        if self.generation < 2 or self.clustered_explore_fraction <= self.explore_fraction:
            return self.explore_fraction
        # AdaEvolve smooth modulation: ramp exploration gently as normalized improvement velocity
        # cools, capped at <= 0.50 unless hard clustering triggers so exploit + niche stay protected.
        stall_pressure = max(0.0, min(1.0, 1.0 - math.sqrt(max(0.0, self._velocity_ema))))
        max_mild = min(0.50, self.clustered_explore_fraction)
        if max_mild <= self.explore_fraction:
            return self.explore_fraction
        return self.explore_fraction + 0.8 * stall_pressure * (max_mild - self.explore_fraction)

    def _plan_roles(self, batch_size: int, clustered: bool) -> list[SlotRole]:
        if self.best_entry is None:
            return ["explore"] * batch_size
        eff_frac = self._effective_explore_fraction(clustered)
        if batch_size == 1:
            return ["explore"] if eff_frac >= 0.5 else ["exploit"]

        max_explore = (batch_size - 1) if (clustered or batch_size < 3) else (batch_size - 2)
        n_explore = min(max_explore, max(1 if eff_frac > 0 else 0, round(batch_size * eff_frac)))
        # On 4+ batches under clustering/cooling, reserve 1 crossover slot on even generations
        # so specialist-merging crossover is never permanently starved to 0%.
        if (
            batch_size >= 4
            and n_explore >= 2
            and (batch_size - n_explore) == 2
            and self.generation >= 2
            and (self.generation % 2 == 0)
        ):
            n_explore -= 1
        remaining = batch_size - n_explore
        roles: list[SlotRole] = ["exploit"]
        remaining -= 1
        if remaining >= 1:
            roles.append("niche")
            remaining -= 1
        if remaining >= 1:
            roles.append("crossover")
            remaining -= 1
        cycle: tuple[SlotRole, ...] = ("niche", "crossover", "exploit")
        for i in range(remaining):
            roles.append(cycle[i % len(cycle)])
        roles.extend(["explore"] * n_explore)
        return roles

    def trajectory_digest(self, *, window_gens: int = 3) -> dict[str, Any]:
        """Synthesize region-level search progress (leaders, improving, saturated, and under-explored niches)."""
        win = max(1, int(window_gens))
        ranked = self._valid_ranked()
        total = len(self.history)
        valid_count = len(ranked)
        early_exits = sum(1 for e in self.history if e.result.exited_early)
        invalid_count = sum(1 for e in self.history if e.result.invalid)
        stagnant_gens = (
            max(0, self.generation - self.best_entry.generation) if self.best_entry is not None else 0
        )

        leaders = [
            {
                "candidate_id": e.result.candidate_id,
                "score": float(e.score),  # type: ignore[arg-type]
                "niche": e.niche,
                "generation": e.generation,
                "role": e.role,
                "hypothesis": e.candidate.hypothesis[:100],
                "proposer": e.candidate.meta.get("proposer"),
            }
            for e in ranked[:5]
            if e.score is not None
        ]

        regions: list[dict[str, Any]] = []
        for niche, entry in self.elites.items():
            if entry.score is None:
                continue
            elite_gen = self._niche_last_improved_gen.get(niche, entry.generation)
            attempts = max(1, self._niche_attempts.get(niche, 0))
            regions.append(
                {
                    "niche": niche,
                    "best_score": float(entry.score),
                    "elite_generation": elite_gen,
                    "stale_generations": max(0, self.generation - elite_gen),
                    "attempts": attempts,
                }
            )
        for sname, (sval, entry) in self._slice_elites.items():
            skey = f"slice:{sname}"
            elite_gen = self._niche_last_improved_gen.get(skey, entry.generation)
            attempts = max(1, self._niche_attempts.get(skey, 0))
            regions.append(
                {
                    "niche": skey,
                    "best_score": float(sval),
                    "elite_generation": elite_gen,
                    "stale_generations": max(0, self.generation - elite_gen),
                    "attempts": attempts,
                }
            )

        improving = sorted(
            [r for r in regions if r["elite_generation"] > 0 and r["stale_generations"] <= win],
            key=lambda r: (-r["elite_generation"], -r["best_score"], r["niche"]),
        )
        saturated = sorted(
            [r for r in regions if r["attempts"] >= 3 and r["stale_generations"] >= win],
            key=lambda r: (-r["attempts"], -r["stale_generations"], r["niche"]),
        )
        saturated_keys = {r["niche"] for r in saturated}
        under_explored = sorted(
            [r for r in regions if r["niche"] not in saturated_keys],
            key=lambda r: (r["attempts"], -r["best_score"], r["niche"]),
        )[:6]

        role_summary = {
            role: {
                "count": cnt,
                "frontier_wins": self.role_improvements.get(role, 0),
            }
            for role, cnt in sorted(self.role_counts.items())
        }

        return {
            "generation": self.generation,
            "total_evaluated": total,
            "valid_count": valid_count,
            "early_exits": early_exits,
            "invalid_count": invalid_count,
            "accept_rate": round(valid_count / total, 3) if total else 0.0,
            "best_score": self._best_score,
            "stagnant_generations": stagnant_gens,
            "improvement_velocity": round(self._velocity_ema, 4),
            "leaders": leaders,
            "improving_niches": improving[:6],
            "saturated_niches": saturated[:6],
            "under_explored_niches": under_explored,
            "role_summary": role_summary,
            "recurring_errors": self.recurring_errors(min_count=2, top_k=6),
        }

    def _maybe_refresh_advisor(
        self,
        clustered: bool,
        digest: dict[str, Any],
        *,
        catch_exceptions: bool = True,
    ) -> None:
        if self.advisor_fn is None or not self.history:
            return
        periodic_due = (
            self.generation >= self.advisor_interval
            and (self.generation - self._last_advisor_gen) >= self.advisor_interval
        )
        stall_due = (clustered or (self.generation >= 2 and self._velocity_ema < 0.15)) and (
            self.generation - self._last_advisor_gen
        ) >= max(2, self.advisor_interval // 2)
        if not (periodic_due or stall_due):
            return
        try:
            notes = self.advisor_fn(digest, self._active_advisor_notes)
        except Exception as exc:
            if not catch_exceptions:
                raise
            msg = f"ERROR (advisor): {type(exc).__name__}: {exc}"
            self._append_asi(msg)
            self._record_error_knowledge(msg, generation=self.generation)
            self._last_advisor_gen = self.generation
            return
        self._last_advisor_gen = self.generation
        if notes and str(notes).strip():
            self._active_advisor_notes = str(notes).strip()
            self.advisor_calls += 1
            self._append_journal_row(
                {
                    "kind": "advisor",
                    "generation": self.generation,
                    "notes": self._active_advisor_notes,
                }
            )

    def _maybe_refresh_meta_guidance(self, clustered: bool, *, catch_exceptions: bool = True) -> None:
        if self.meta_guidance_fn is None:
            return
        stalled = clustered or (self.generation >= 2 and self._velocity_ema < 0.15)
        if not stalled:
            return
        if self.generation - self._last_meta_gen < self.meta_guidance_cooldown:
            return
        try:
            blindspots = self.evaluator.surrogate_blindspots(top_k=5)
            memo = self.meta_guidance_fn(self.summary(), blindspots)
        except Exception as exc:
            if not catch_exceptions:
                raise
            self._append_asi(f"ERROR (meta_guidance): {type(exc).__name__}: {exc}")
            self._last_meta_gen = self.generation
            return
        self._last_meta_gen = self.generation
        if memo and str(memo).strip():
            self._active_meta_guidance = str(memo).strip()
            self.meta_guidance_calls += 1
            self._append_journal_row(
                {
                    "kind": "meta_guidance",
                    "generation": self.generation,
                    "memo": self._active_meta_guidance,
                }
            )

    def _assign_proposers(
        self,
        proposer_names: Sequence[str],
        k: int,
        generation: int,
    ) -> list[str]:
        """Assign a proposer to each of ``k`` slots sharing this population pool."""
        names = [str(n) for n in proposer_names]
        if not names:
            raise ValueError("proposer_names must be non-empty")
        if len(names) == 1:
            return [names[0]] * k
        if self.proposer_schedule in ("round_robin", "all_parallel"):
            # Rotate start offset by generation so every model covers exploit/niche/crossover/explore symmetrically.
            off = max(0, generation - 1) % len(names)
            return [names[(off + slot) % len(names)] for slot in range(k)]
        # Default: cost-normalized UCB1 bandit with pending-pull accounting
        dummy = {n: None for n in names}
        assigned: list[str] = []
        pending_pulls: dict[str, int] = {}
        for _ in range(k):
            pname = self._select_proposer(dummy, pending_pulls)  # type: ignore[arg-type]
            pending_pulls[pname] = pending_pulls.get(pname, 0) + 1
            assigned.append(pname)
        return assigned

    def ask(
        self,
        *,
        batch_size: int | None = None,
        generation: int | None = None,
        proposer_names: Sequence[str] | None = None,
    ) -> list[ProposalContext]:
        """Produce a diversity-balanced batch of ``ProposalContext`` assignments."""
        k = self.batch_size if batch_size is None else int(batch_size)
        if proposer_names is not None and self.proposer_schedule == "all_parallel":
            k = max(k, len(proposer_names))
        if k < 1:
            raise ValueError(f"batch_size must be >= 1, got {k}")

        if generation is None:
            self.generation += 1
            gen = self.generation
        else:
            gen = int(generation)
            self.generation = max(self.generation, gen)

        clustered, div = self._is_clustered()
        if clustered:
            self.clustering_triggers += 1

        digest = self.trajectory_digest()
        self._maybe_refresh_meta_guidance(clustered, catch_exceptions=self.catch_exceptions)
        self._maybe_refresh_advisor(clustered, digest, catch_exceptions=self.catch_exceptions)

        roles = self._plan_roles(k, clustered)
        leaderboard = tuple(self._valid_ranked()[: self.leaderboard_size])
        champion_metrics: dict[str, Any] = {}
        if self.best_entry is not None:
            champion_metrics = {
                "candidate_id": self.best_entry.result.candidate_id,
                "score": self.best_entry.score,
                "niche": self.best_entry.niche,
                "probe_scalars": dict(self.best_entry.result.probe_scalars),
            }
        recent_asi = tuple(self._recent_asi[-self.asi_window :])
        recurring_errs = self._format_recurring_errors()

        assigned_proposers: list[str | None] = (
            list(self._assign_proposers(proposer_names, k, gen)) if proposer_names else [None] * k
        )
        contexts: list[ProposalContext] = []
        lineages: dict[str, str] = {}
        for slot, role in enumerate(roles):
            niche_target: str | None = None
            hide_champion = False
            complementary_items: tuple[str, ...] = ()
            if role == "explore":
                parents: tuple[EliteEntry, ...] = ()
                hide_champion = True
            elif role == "exploit":
                exp_parent = self._pick_exploit_parent(gen)
                parents = (exp_parent,) if exp_parent is not None else ()
            elif role == "niche":
                niche_target, niche_parent = self._pick_niche_elite()
                parents = (niche_parent,) if niche_parent is not None else ()
            else:  # crossover
                parents, complementary_items = self._pick_crossover_parents()

            focus_comp = self._pick_focus_component(role, parents)
            parent_lineages = []
            parent_failures: tuple[str, ...] = ()
            worst_items: tuple[tuple[str, float], ...] = ()
            if parents and not hide_champion:
                for parent in parents:
                    cid = parent.result.candidate_id
                    if cid not in lineages:
                        lineages[cid] = render_measured_lineage(parent, self.history)
                    if lineages[cid]:
                        parent_lineages.append(lineages[cid])
                p0 = parents[0]
                if p0.failure_traces:
                    parent_failures = p0.failure_traces[: self.max_failure_traces]
                if p0.item_scores:
                    worst = sorted(p0.item_scores.items(), key=lambda kv: (kv[1], kv[0]))
                    worst_items = tuple(worst[: self.max_failure_traces])

            parent_is_champ = bool(
                parents
                and self.best_entry is not None
                and parents[0].result.candidate_id == self.best_entry.result.candidate_id
            )
            contexts.append(
                ProposalContext(
                    generation=gen,
                    slot=slot,
                    batch_size=k,
                    role=role,
                    directive=_role_directive(
                        role,
                        niche_target=niche_target,
                        clustered=clustered,
                        focus_component=focus_comp,
                        parent_is_champ=parent_is_champ,
                    ),
                    parents=parents,
                    parent_lineages=tuple(parent_lineages),
                    champion_metrics=champion_metrics,
                    leaderboard=leaderboard,
                    recent_asi=recent_asi,
                    diversity=div,
                    niche_target=niche_target,
                    hide_champion=hide_champion,
                    focus_component=focus_comp,
                    parent_failures=parent_failures,
                    worst_items=worst_items,
                    complementary_items=complementary_items,
                    meta_guidance=self._active_meta_guidance,
                    proposer_name=assigned_proposers[slot],
                    island_velocity=(
                        round(self._niche_velocity.get(niche_target, 1.0), 4)
                        if niche_target is not None
                        else None
                    ),
                    recurring_errors=recurring_errs,
                    advisor_notes=self._active_advisor_notes,
                    trajectory_digest=digest,
                )
            )
        return contexts

    def _record_error(self, stage: str, ctx: ProposalContext, exc: Exception) -> None:
        self.failed_proposals += 1
        msg = (
            f"ERROR ({stage}) at gen={ctx.generation} slot={ctx.slot} role={ctx.role}: "
            f"{type(exc).__name__}: {exc}"
        )
        self._append_asi(msg)
        self._record_error_knowledge(f"{type(exc).__name__}: {exc}", generation=ctx.generation)
        self._append_journal_row(
            {"kind": "error", "stage": stage, "generation": ctx.generation, "message": msg}
        )

    def _check_novelty(
        self,
        cand: Candidate,
        batch_fps: set[Hashable],
        batch_shingles: list[tuple[Candidate, frozenset[str]]],
        *,
        role: SlotRole = "explore",
    ) -> tuple[Literal["ok", "clone", "near_dup"], float]:
        fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
        if fp is not None and (fp in self._seen_fingerprints or fp in batch_fps):
            return "clone", 1.0
        if self.max_similarity is not None:
            # On parent-guided roles (exploit/niche/crossover), a real multi-line edit to a
            # large (20+ KB) program can keep raw Jaccard >= 0.88 while adding hundreds of novel
            # shingles. Require <24 differing shingles before flagging a parent-guided edit as a
            # cosmetic near-duplicate, while keeping strict raw Jaccard on explore slots.
            min_novel = 0 if role == "explore" else 24
            sim, _ = self._max_similarity_against(
                cand,
                extra_pool=batch_shingles,
                min_novel_shingles=min_novel,
            )
            if sim >= self.max_similarity:
                return "near_dup", sim
        return "ok", 0.0

    def _accept_into_batch(
        self,
        cand: Candidate,
        batch_fps: set[Hashable],
        batch_shingles: list[tuple[Candidate, frozenset[str]]],
    ) -> None:
        fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
        if fp is not None:
            batch_fps.add(fp)
        if self.max_similarity is not None:
            sh = frozenset() if self.similarity_fn is not None else _token_shingles(cand)
            batch_shingles.append((cand, sh))

    def _propose_unique(
        self,
        propose_fn: ProposerFn,
        ctx: ProposalContext,
        batch_fps: set[Hashable],
        batch_shingles: list[tuple[Candidate, frozenset[str]]],
        *,
        max_retries: int | None = None,
        catch_exceptions: bool = True,
    ) -> tuple[Candidate | None, str, ProposalContext]:
        """Returns ``(candidate_or_None, status, final_ctx)`` where status is ``'ok'|'clone'|'near_dup'|'error'``."""
        limit = self.max_clone_retries if max_retries is None else max(0, int(max_retries))
        retries = 0
        cur_ctx = ctx
        last_reject = "ok"
        while True:
            try:
                raw = propose_fn(cur_ctx)
            except Exception as exc:
                if not catch_exceptions:
                    raise
                self._record_error("propose", cur_ctx, exc)
                return None, "error", cur_ctx
            self._eval_counter += 1
            cand = _coerce_candidate(
                raw,
                default_id=f"g{ctx.generation:02d}_s{ctx.slot}_{self._eval_counter:04d}",
            )
            if ctx.proposer_name and "proposer" not in cand.meta:
                cand.meta["proposer"] = ctx.proposer_name

            status, sim = self._check_novelty(cand, batch_fps, batch_shingles, role=cur_ctx.role)
            if status == "ok":
                self._accept_into_batch(cand, batch_fps, batch_shingles)
                return cand, ("ok" if retries == 0 else last_reject), cur_ctx

            last_reject = status
            if retries >= limit:
                return None, status, cur_ctx
            retries += 1
            if status == "clone":
                reject_msg = (
                    f"CLONE REJECTED (attempt {retries}): proposal duplicated an already "
                    "evaluated candidate. Propose a genuinely new design."
                )
            else:
                reject_msg = (
                    f"NEAR-DUPLICATE REJECTED (attempt {retries}, similarity={sim:.2f} >= "
                    f"{self.max_similarity:.2f}): too close to an existing or in-batch candidate. "
                    "Take a structurally distinct approach."
                )
            if cur_ctx.role != "explore" and retries == 1:
                cur_ctx = replace(cur_ctx, recent_asi=cur_ctx.recent_asi + (reject_msg,))
            else:
                cur_ctx = replace(
                    cur_ctx,
                    role="explore",
                    hide_champion=True,
                    parents=(),
                    niche_target=None,
                    recent_asi=cur_ctx.recent_asi + (reject_msg,),
                )

    def _record_dup_flag(self, had_dup: bool) -> None:
        self._recent_dup_flags.append(had_dup)
        if len(self._recent_dup_flags) > 48:
            self._recent_dup_flags = self._recent_dup_flags[-48:]

    def _should_invoke_navigator(
        self,
        gen: int,
        clustered: bool,
        *,
        navigator_interval: int,
        navigator_on_stall: bool,
    ) -> bool:
        interval = int(navigator_interval)
        periodic = interval > 0 and gen >= interval and (gen - self._last_navigator_gen) >= interval
        cooldown = max(2, interval // 2) if interval > 0 else 2
        stalled = (
            navigator_on_stall
            and gen >= 2
            and (clustered or self._velocity_ema < 0.15)
            and (gen - self._last_navigator_gen) >= cooldown
        )
        return periodic or stalled

    @staticmethod
    def _select_navigator_slots(contexts: Sequence[ProposalContext], n_slots: int) -> set[int]:
        priority = {"explore": 0, "crossover": 1, "niche": 2, "exploit": 3}
        ordered = sorted(
            range(len(contexts)),
            key=lambda i: (priority.get(contexts[i].role, 9), i),
        )
        return set(ordered[: max(1, min(int(n_slots), len(contexts)))])

    def step(
        self,
        propose_fn: ProposerFn | Mapping[str, ProposerFn],
        *,
        batch_size: int | None = None,
        cost_budget: float | None = None,
        deadline: float | None = None,
        max_workers: int | None = None,
        catch_exceptions: bool | None = None,
        navigator: ProposerFn | None = None,
        navigator_interval: int = 5,
        navigator_on_stall: bool = True,
        navigator_slots: int = 1,
    ) -> list[EliteEntry]:
        """Run one generation: ask -> propose (single, shared-pool ensemble, or Speculator+Navigator) -> curate -> SpecEval -> tell."""
        safe = self.catch_exceptions if catch_exceptions is None else bool(catch_exceptions)
        self._gen_start_best = self._best_score
        proposers: Mapping[str, ProposerFn] | None = propose_fn if isinstance(propose_fn, Mapping) else None
        contexts = self.ask(
            batch_size=batch_size,
            proposer_names=list(proposers.keys()) if proposers is not None else None,
        )

        clustered_now = bool(contexts and contexts[0].diversity.get("clustering_detected"))
        nav_indices: set[int] = set()
        if (
            navigator is not None
            and contexts
            and self._should_invoke_navigator(
                self.generation,
                clustered_now,
                navigator_interval=navigator_interval,
                navigator_on_stall=navigator_on_stall,
            )
        ):
            nav_indices = self._select_navigator_slots(contexts, navigator_slots)
            self._last_navigator_gen = self.generation
            self.navigator_interventions += 1
            self._append_journal_row({"kind": "navigator", "generation": self.generation})

        slot_fns: list[tuple[ProposalContext, ProposerFn]] = []
        for idx, ctx in enumerate(contexts):
            if idx in nav_indices and navigator is not None:
                nav_directive = (
                    "FRONTIER NAVIGATOR INTERVENTION: Use the full trajectory digest below to break "
                    "into an under-explored or qualitatively new paradigm rather than refining "
                    "saturated regions. " + ctx.directive
                )
                slot_fns.append(
                    (
                        replace(
                            ctx,
                            proposer_name="navigator",
                            is_navigator=True,
                            directive=nav_directive,
                        ),
                        navigator,
                    )
                )
            elif proposers is not None:
                assert ctx.proposer_name is not None
                slot_fns.append((ctx, proposers[ctx.proposer_name]))
            elif navigator is not None:
                slot_fns.append((replace(ctx, proposer_name="speculator"), propose_fn))  # type: ignore[arg-type]
            else:
                slot_fns.append((ctx, propose_fn))  # type: ignore[arg-type]

        eff_workers = (
            len(slot_fns)
            if (max_workers is None and proposers is not None and self.proposer_schedule == "all_parallel")
            else (1 if max_workers is None else int(max_workers))
        )

        proposed: list[tuple[ProposalContext, Candidate | None]] = []
        batch_fps: set[Hashable] = set()
        batch_shingles: list[tuple[Candidate, frozenset[str]]] = []

        if eff_workers > 1 and len(slot_fns) > 1:

            def _safe_call(pair: tuple[ProposalContext, ProposerFn]) -> tuple[Any, Exception | None]:
                c, fn = pair
                try:
                    return fn(c), None
                except Exception as exc:
                    if not safe:
                        raise
                    return None, exc

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, len(slot_fns))) as ex:
                raw_results = list(ex.map(_safe_call, slot_fns))

            for (ctx, fn), (raw, err) in zip(slot_fns, raw_results):
                if err is not None:
                    self._record_error("propose", ctx, err)
                    self._record_proposer_outcome(ctx.proposer_name, 0.0, False)
                    proposed.append((ctx, None))
                    continue
                self._eval_counter += 1
                cand = _coerce_candidate(
                    raw,
                    default_id=f"g{ctx.generation:02d}_s{ctx.slot}_{self._eval_counter:04d}",
                )
                if ctx.proposer_name and "proposer" not in cand.meta:
                    cand.meta["proposer"] = ctx.proposer_name
                status, sim = self._check_novelty(cand, batch_fps, batch_shingles, role=ctx.role)
                if status == "ok":
                    self._record_dup_flag(False)
                    self._accept_into_batch(cand, batch_fps, batch_shingles)
                    proposed.append((ctx, cand))
                else:
                    self._record_dup_flag(True)
                    if self.max_clone_retries > 0:
                        reject_msg = (
                            "CLONE REJECTED: duplicated an archived/in-batch candidate."
                            if status == "clone"
                            else f"NEAR-DUPLICATE REJECTED (similarity={sim:.2f}): make a substantive structural change."
                        )
                        if ctx.role != "explore":
                            retry_ctx = replace(ctx, recent_asi=ctx.recent_asi + (reject_msg,))
                        else:
                            retry_ctx = replace(
                                ctx,
                                role="explore",
                                hide_champion=True,
                                parents=(),
                                niche_target=None,
                                recent_asi=ctx.recent_asi + (reject_msg,),
                            )
                        cand, final_status, final_ctx = self._propose_unique(
                            fn,
                            retry_ctx,
                            batch_fps,
                            batch_shingles,
                            max_retries=self.max_clone_retries - 1,
                            catch_exceptions=safe,
                        )
                    else:
                        cand, final_status, final_ctx = None, status, ctx
                    if cand is None:
                        if final_status == "near_dup":
                            self.novelty_rejections += 1
                        elif final_status == "clone":
                            self.clone_skips += 1
                        self._record_proposer_outcome(ctx.proposer_name, 0.0, False)
                    proposed.append((final_ctx, cand))
        else:
            for ctx, fn in slot_fns:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                cand, status, final_ctx = self._propose_unique(
                    fn, ctx, batch_fps, batch_shingles, catch_exceptions=safe
                )
                self._record_dup_flag(status in ("clone", "near_dup"))
                if cand is None:
                    if status == "near_dup":
                        self.novelty_rejections += 1
                    elif status == "clone":
                        self.clone_skips += 1
                    self._record_proposer_outcome(ctx.proposer_name, 0.0, False)
                proposed.append((final_ctx, cand))

        # Optional GEPA-Curator batch-level curation hook before evaluation
        if self.curate_batch_fn is not None:
            valid_pairs = [(ctx, cand) for ctx, cand in proposed if cand is not None]
            if valid_pairs:
                cur_ctxs = [ctx for ctx, _ in valid_pairs]
                cur_cands = [cand for _, cand in valid_pairs]
                try:
                    curated = list(self.curate_batch_fn(cur_cands, cur_ctxs))
                    proposed = [(ctx, cand) for ctx, cand in zip(cur_ctxs, curated)]
                except Exception as exc:
                    if not safe:
                        raise
                    self._record_error("curate_batch", cur_ctxs[0], exc)

        entries: list[EliteEntry] = []
        for ctx, cand in proposed:
            if cand is None:
                continue
            if cost_budget is not None and self.total_cost >= cost_budget:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            if (
                ctx.parents
                and not ctx.hide_champion
                and "parent_id" not in cand.meta
                and "parent_cid" not in cand.meta
                and _as_skill_deck(cand.payload) is not None
            ):
                cand.meta["parent_id"] = ctx.parents[0].result.candidate_id
            try:
                res = self.evaluator.evaluate(
                    cand.payload,
                    candidate_id=cand.candidate_id,
                    context=cand.context,
                    meta={
                        "role": ctx.role,
                        "generation": ctx.generation,
                        "niche_target": ctx.niche_target,
                        "focus_component": ctx.focus_component,
                        "proposer": ctx.proposer_name,
                        "hypothesis": cand.hypothesis,
                        **cand.meta,
                    },
                )
            except Exception as exc:
                if not safe:
                    raise
                self._record_error("evaluate", ctx, exc)
                self._record_proposer_outcome(ctx.proposer_name, 0.0, False)
                continue
            entries.append(
                self.tell(
                    cand,
                    res,
                    role=ctx.role,
                    generation=ctx.generation,
                    niche_target=ctx.niche_target,
                    proposer_name=ctx.proposer_name,
                )
            )

        self._update_velocity_after_generation()
        return entries

    @property
    def total_cost(self) -> float:
        return sum(r.total_cost for r in self.evaluator.results)

    def run(
        self,
        propose_fn: ProposerFn | Mapping[str, ProposerFn],
        *,
        generations: int = 10,
        cost_budget: float | None = None,
        timeout_s: float | None = None,
        max_workers: int | None = None,
        catch_exceptions: bool | None = None,
        navigator: ProposerFn | None = None,
        navigator_interval: int = 5,
        navigator_on_stall: bool = True,
        navigator_slots: int = 1,
    ) -> EvolutionResult:
        """Run up to ``generations`` of SpecEval-coupled evolution."""
        deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
        stopped_reason = "completed_generations"
        for _ in range(generations):
            if cost_budget is not None and self.total_cost >= cost_budget:
                stopped_reason = "cost_budget_reached"
                break
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "timeout_reached"
                break
            self.step(
                propose_fn,
                cost_budget=cost_budget,
                deadline=deadline,
                max_workers=max_workers,
                catch_exceptions=catch_exceptions,
                navigator=navigator,
                navigator_interval=navigator_interval,
                navigator_on_stall=navigator_on_stall,
                navigator_slots=navigator_slots,
            )
            if cost_budget is not None and self.total_cost >= cost_budget:
                stopped_reason = "cost_budget_reached"
                break
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "timeout_reached"
                break
        return self.summary(stopped_reason=stopped_reason)

    def summary(self, *, stopped_reason: str = "in_progress") -> EvolutionResult:
        """Return a structured ``EvolutionResult`` snapshot of the archive and SpecEval stats."""
        p_stats: dict[str, dict[str, Any]] = {}
        for name, calls in self._proposer_calls.items():
            rew = self._proposer_rewards.get(name, 0.0)
            p_stats[name] = {
                "calls": calls,
                "mean_reward": round(rew / calls, 4) if calls else 0.0,
                "frontier_wins": self._proposer_wins.get(name, 0),
                "cost": self.proposer_costs.get(name, 1.0),
            }
        digest = self.trajectory_digest()
        return EvolutionResult(
            best_candidate=self.best_entry.candidate if self.best_entry is not None else None,
            best_result=self.best_entry.result if self.best_entry is not None else None,
            elites=dict(self.elites),
            pareto_front=self.pareto_front(),
            history=list(self.history),
            generations=self.generation,
            total_cost=round(self.total_cost, 6),
            eval_stats=self.evaluator.stats(),
            clone_skips=self.clone_skips,
            novelty_rejections=self.novelty_rejections,
            failed_proposals=self.failed_proposals,
            clustering_triggers=self.clustering_triggers,
            meta_guidance_calls=self.meta_guidance_calls,
            improvement_velocity=round(self._velocity_ema, 4),
            role_counts=dict(self.role_counts),
            role_improvements=dict(self.role_improvements),
            proposer_stats=p_stats,
            stopped_reason=stopped_reason,
            slice_elites=self.slice_elites,
            advisor_calls=self.advisor_calls,
            navigator_interventions=self.navigator_interventions,
            recurring_errors=digest["recurring_errors"],
            trajectory_digest=digest,
        )
