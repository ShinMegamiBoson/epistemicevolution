"""Built-in diversity-aware evolutionary optimization loop for SpecEval.

SpecEval works in two modes:
1. **Standalone evaluator** — drop ``SpecEval`` underneath any external optimizer (GEPA,
   AlphaEvolve, OpenEvolve, Optuna, DSPy, or a custom search loop).
2. **Built-in evolutionary loop (``SpecEvolve``)** — couples SpecEval's conformal /
   expected-value cascade with a zero-dependency MAP-Elites + GEPA Pareto quality-diversity
   archive, complementary-coverage crossover, targeted failure-slice reflection,
   component-focused mutation, anti-clustering escalation (driven by
   ``SpecEval.diversity_stats()``), zero-cost clone suppression, and Optuna-style crash-safe
   resumable journaling, wall-clock timeouts, and exception guards.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from .engine import SpecEval
from .policy import AdaptiveVOIPolicy
from .types import CascadeResult, EvaluationRecord, Probe

SlotRole = Literal["exploit", "niche", "crossover", "explore"]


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
            objectives={str(k): float(v) for k, v in (d.get("objectives") or {}).items()},
            failure_traces=tuple(str(x) for x in (d.get("failure_traces") or ())),
        )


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

    def to_prompt_context(self, *, max_payload_chars: int = 4000) -> str:
        """Format a ready-to-use reflection block for LLM-based proposers.

        When ``hide_champion`` is ``True`` (``"explore"`` slots), the incumbent champion's
        payload is intentionally omitted so reflective models invent structurally distinct
        candidates instead of making tiny local edits.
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
        if self.diversity.get("clustering_detected"):
            lines.append(
                "DIVERSITY ALERT: Recent proposals clustered narrowly without frontier gain "
                f"(spread_ratio={self.diversity.get('recent_spread_ratio')}, "
                f"frontier_gain={self.diversity.get('recent_frontier_gain')}). "
                "Take a structurally distinct swing rather than a small tweak."
            )

        if self.leaderboard:
            lines.append("")
            lines.append("TOP ARCHIVE:")
            for entry in self.leaderboard:
                sc = f"{entry.score:.4g}" if entry.score is not None else "N/A"
                hyp = f" | {entry.candidate.hypothesis[:90]}" if entry.candidate.hypothesis else ""
                lines.append(
                    f"  - {entry.result.candidate_id} (g={entry.generation}, niche={entry.niche}): "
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
                lines.append(f"{label} ({parent.result.candidate_id}, niche={parent.niche}, score={sc}):")
                payload_txt = _render_payload(parent.candidate.payload, max_chars=max_payload_chars)
                lines.append(payload_txt)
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
    failed_proposals: int
    clustering_triggers: int
    role_counts: dict[str, int]
    role_improvements: dict[str, int]
    stopped_reason: str


def _render_payload(payload: Any, *, max_chars: int = 4000) -> str:
    if isinstance(payload, str):
        txt = payload
    else:
        try:
            txt = json.dumps(payload, indent=2, sort_keys=True, default=str)
        except TypeError:
            txt = repr(payload)
    if len(txt) > max_chars:
        return txt[:max_chars] + "\n... [truncated]"
    return txt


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
) -> str:
    comp_hint = f" Focus primarily on component '{focus_component}'." if focus_component else ""
    if role == "exploit":
        return (
            "Refine the current #1 elite with targeted, evidence-driven improvements using the diagnostics."
            + comp_hint
        )
    if role == "niche":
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
    """Built-in MAP-Elites + GEPA Pareto + anti-clustering evolution loop powered by ``SpecEval``.

    Supports both:
    - **Integrated mode (``run`` / ``step``):** pass ``propose_fn(ctx: ProposalContext) -> Candidate``,
      optional ``max_workers``, ``cost_budget``, ``timeout_s``, and ``journal_path`` for crash-safe
      resumption.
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
        objectives_fn: Callable[[Candidate, CascadeResult], Mapping[str, float] | None] | None = None,
        failure_traces_fn: Callable[[Candidate, CascadeResult], Sequence[str] | None] | None = None,
        component_keys: Sequence[str] | None = None,
        fingerprint_fn: Callable[[Candidate], Hashable | None] | None = _default_fingerprint,
        explore_fraction: float = 0.25,
        clustered_explore_fraction: float = 0.75,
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
        self.objectives_fn = objectives_fn
        self.failure_traces_fn = failure_traces_fn
        self.component_keys: tuple[str, ...] | None = (
            tuple(str(k) for k in component_keys) if component_keys is not None else None
        )
        self.fingerprint_fn = fingerprint_fn
        self.explore_fraction = float(explore_fraction)
        self.clustered_explore_fraction = float(clustered_explore_fraction)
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
        self._feature_specialists: dict[str, tuple[float, EliteEntry]] = {}
        self._niche_visits: dict[str, int] = {}
        self._pareto_visits: dict[str, int] = {}
        self._component_visits: dict[str, int] = {}
        self._seen_fingerprints: set[Hashable] = set()
        self._recent_asi: list[str] = []
        self._recent_clone_flags: list[bool] = []
        self._best_score: float | None = None
        self.best_entry: EliteEntry | None = None
        self.clone_skips: int = 0
        self.failed_proposals: int = 0
        self.clustering_triggers: int = 0
        self.role_counts: dict[str, int] = {}
        self.role_improvements: dict[str, int] = {}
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

    def seed(self, candidates: Sequence[Candidate | Any]) -> list[EliteEntry]:
        """Evaluate initial Gen-0 seed candidates (skipping seeds already restored from journal)."""
        entries: list[EliteEntry] = []
        for idx, raw in enumerate(candidates):
            cand = _coerce_candidate(raw, default_id=f"seed_{idx:02d}")
            fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
            if fp is not None and fp in self._seen_fingerprints:
                continue
            if fp is not None:
                self._seen_fingerprints.add(fp)
            res = self.evaluator.evaluate(
                cand.payload,
                candidate_id=cand.candidate_id,
                context=cand.context,
                meta={"role": "seed", "generation": 0, "hypothesis": cand.hypothesis, **cand.meta},
            )
            entries.append(self.tell(cand, res, role="seed", generation=0))
        return entries

    def _is_clustered(self) -> tuple[bool, dict[str, Any]]:
        div = dict(self.evaluator.diversity_stats())
        clone_rate = (
            sum(self._recent_clone_flags[-12:]) / len(self._recent_clone_flags[-12:])
            if self._recent_clone_flags
            else 0.0
        )
        div["recent_clone_rate"] = round(clone_rate, 3)
        clustered = bool(div.get("clustering_detected")) or clone_rate >= 0.35
        div["clustering_detected"] = clustered
        return clustered, div

    def _assign_niches(self, candidate: Candidate, result: CascadeResult) -> list[str]:
        if self.niche_fn is not None:
            raw = self.niche_fn(candidate, result)
            if isinstance(raw, str):
                return [raw]
            if raw is not None:
                niches = [str(x) for x in raw if x is not None and str(x)]
                if niches:
                    return niches
        if candidate.niche:
            return [candidate.niche]
        if result.context:
            return [f"ctx:{result.context}"]
        return ["default"]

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

    def tell(
        self,
        candidate: Candidate | Any,
        result: CascadeResult,
        *,
        role: str = "external",
        generation: int | None = None,
        item_scores: Mapping[str, float] | None = None,
        objectives: Mapping[str, float] | None = None,
        failure_traces: Sequence[str] | None = None,
    ) -> EliteEntry:
        """Ingest an evaluated candidate into the MAP-Elites + GEPA Pareto archive."""
        gen = self.generation if generation is None else int(generation)
        cand = _coerce_candidate(
            candidate,
            default_id=result.candidate_id,
            default_context=result.context,
        )
        fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
        if fp is not None:
            self._seen_fingerprints.add(fp)

        niches = self._assign_niches(cand, result)
        primary_niche = niches[0]
        parsed_items = self._extract_item_scores(cand, result, item_scores)
        parsed_objs = self._extract_objectives(cand, result, objectives)
        parsed_traces = self._extract_failure_traces(cand, result, failure_traces)

        entry = EliteEntry(
            candidate=cand,
            result=result,
            generation=gen,
            role=role,
            niche=primary_niche,
            item_scores=parsed_items,
            objectives=parsed_objs,
            failure_traces=parsed_traces,
        )
        self.history.append(entry)
        self.role_counts[role] = self.role_counts.get(role, 0) + 1

        if result.exited_early or result.invalid:
            self._append_asi(self.evaluator.format_asi(result, include_steps=False))

        if not result.invalid and not result.exited_early and result.score is not None:
            sc = float(result.score)
            improved_frontier = self._best_score is None or sc > self._best_score
            if improved_frontier:
                self._best_score = sc
                self.best_entry = entry
                if role != "seed":
                    self.role_improvements[role] = self.role_improvements.get(role, 0) + 1

            for niche in niches:
                cur = self.elites.get(niche)
                if cur is None or cur.score is None or sc > cur.score:
                    self.elites[niche] = replace(entry, niche=niche)

            for pname, pval in result.probe_scalars.items():
                probe = self.evaluator.probes.get(pname)
                if probe is not None and (probe.is_target or probe.is_validation):
                    continue
                cur_sp = self._feature_specialists.get(pname)
                if cur_sp is None or pval > cur_sp[0]:
                    self._feature_specialists[pname] = (float(pval), entry)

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

    def _pick_niche_elite(self) -> tuple[str | None, EliteEntry | None]:
        champ_id = self.best_entry.result.candidate_id if self.best_entry is not None else None

        # GEPA instance-Pareto weighted sampling when item_scores are available
        inst = self._instance_pareto_weights()
        pareto_alts = [(cid, wt, entry) for cid, (wt, entry) in inst.items() if cid != champ_id]
        if pareto_alts:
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
                return f"pareto:{chosen_entry.niche}", chosen_entry

        pool: list[tuple[str, EliteEntry]] = []
        seen_ids: set[str] = {champ_id} if champ_id is not None else set()
        for niche, entry in self.elites.items():
            if entry.result.candidate_id not in seen_ids:
                pool.append((niche, entry))
                seen_ids.add(entry.result.candidate_id)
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

        pool.sort(
            key=lambda item: (
                self._niche_visits.get(item[0], 0),
                -(item[1].score if item[1].score is not None else float("-inf")),
                self.rng.random(),
            )
        )
        chosen_niche, chosen_entry = pool[0]
        self._niche_visits[chosen_niche] = self._niche_visits.get(chosen_niche, 0) + 1
        return chosen_niche, chosen_entry

    def _pick_crossover_parents(self) -> tuple[tuple[EliteEntry, ...], tuple[str, ...]]:
        if self.best_entry is None:
            return (), ()
        p1 = self.best_entry

        # GEPA complementary-coverage merge: pick partner that best covers items where Parent 1 lags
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

    def _plan_roles(self, batch_size: int, clustered: bool) -> list[SlotRole]:
        if self.best_entry is None:
            return ["explore"] * batch_size
        if batch_size == 1:
            return ["explore"] if clustered else ["exploit"]

        frac = self.clustered_explore_fraction if clustered else self.explore_fraction
        n_explore = min(batch_size - 1, max(1 if frac > 0 else 0, round(batch_size * frac)))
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

    def ask(self, *, batch_size: int | None = None, generation: int | None = None) -> list[ProposalContext]:
        """Produce a diversity-balanced batch of ``ProposalContext`` assignments."""
        k = self.batch_size if batch_size is None else int(batch_size)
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

        contexts: list[ProposalContext] = []
        for slot, role in enumerate(roles):
            niche_target: str | None = None
            hide_champion = False
            complementary_items: tuple[str, ...] = ()
            if role == "explore":
                parents: tuple[EliteEntry, ...] = ()
                hide_champion = True
            elif role == "exploit":
                parents = (self.best_entry,) if self.best_entry is not None else ()
            elif role == "niche":
                niche_target, niche_parent = self._pick_niche_elite()
                parents = (niche_parent,) if niche_parent is not None else ()
            else:  # crossover
                parents, complementary_items = self._pick_crossover_parents()

            focus_comp = self._pick_focus_component(role, parents)
            parent_failures: tuple[str, ...] = ()
            worst_items: tuple[tuple[str, float], ...] = ()
            if parents and not hide_champion:
                p0 = parents[0]
                if p0.failure_traces:
                    parent_failures = p0.failure_traces[: self.max_failure_traces]
                if p0.item_scores:
                    worst = sorted(p0.item_scores.items(), key=lambda kv: (kv[1], kv[0]))
                    worst_items = tuple(worst[: self.max_failure_traces])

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
                    ),
                    parents=parents,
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
        self._append_journal_row({"kind": "error", "stage": stage, "message": msg})

    def _propose_unique(
        self,
        propose_fn: Callable[[ProposalContext], Candidate | Any],
        ctx: ProposalContext,
        batch_fps: set[Hashable],
        *,
        max_retries: int | None = None,
        catch_exceptions: bool = True,
    ) -> tuple[Candidate | None, int]:
        limit = self.max_clone_retries if max_retries is None else max(0, int(max_retries))
        retries = 0
        cur_ctx = ctx
        while True:
            try:
                raw = propose_fn(cur_ctx)
            except Exception as exc:
                if not catch_exceptions:
                    raise
                self._record_error("propose", cur_ctx, exc)
                return None, retries
            self._eval_counter += 1
            cand = _coerce_candidate(
                raw,
                default_id=f"g{ctx.generation:02d}_s{ctx.slot}_{self._eval_counter:04d}",
            )
            fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
            is_dup = fp is not None and (fp in self._seen_fingerprints or fp in batch_fps)
            if not is_dup:
                if fp is not None:
                    batch_fps.add(fp)
                return cand, retries
            if retries >= limit:
                return None, retries + 1
            retries += 1
            clone_msg = (
                f"CLONE REJECTED (attempt {retries}): your previous proposal duplicated an already "
                "evaluated candidate. Propose a genuinely new design."
            )
            cur_ctx = replace(
                cur_ctx,
                role="explore",
                hide_champion=True,
                parents=(),
                recent_asi=cur_ctx.recent_asi + (clone_msg,),
            )

    def _record_clone_flag(self, had_dup: bool) -> None:
        self._recent_clone_flags.append(had_dup)
        if len(self._recent_clone_flags) > 48:
            self._recent_clone_flags = self._recent_clone_flags[-48:]

    def step(
        self,
        propose_fn: Callable[[ProposalContext], Candidate | Any],
        *,
        batch_size: int | None = None,
        cost_budget: float | None = None,
        deadline: float | None = None,
        max_workers: int = 1,
        catch_exceptions: bool | None = None,
    ) -> list[EliteEntry]:
        """Run one generation: ask -> propose (optionally parallel) -> evaluate via SpecEval -> tell."""
        safe = self.catch_exceptions if catch_exceptions is None else bool(catch_exceptions)
        contexts = self.ask(batch_size=batch_size)
        proposed: list[tuple[ProposalContext, Candidate | None]] = []

        if max_workers > 1 and len(contexts) > 1:

            def _safe_call(c: ProposalContext) -> tuple[Any, Exception | None]:
                try:
                    return propose_fn(c), None
                except Exception as exc:
                    if not safe:
                        raise
                    return None, exc

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(contexts))) as ex:
                raw_results = list(ex.map(_safe_call, contexts))

            batch_fps: set[Hashable] = set()
            for ctx, (raw, err) in zip(contexts, raw_results):
                if err is not None:
                    self._record_error("propose", ctx, err)
                    proposed.append((ctx, None))
                    continue
                self._eval_counter += 1
                cand = _coerce_candidate(
                    raw,
                    default_id=f"g{ctx.generation:02d}_s{ctx.slot}_{self._eval_counter:04d}",
                )
                fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
                if fp is not None and (fp in self._seen_fingerprints or fp in batch_fps):
                    self._record_clone_flag(True)
                    if self.max_clone_retries > 0:
                        clone_msg = (
                            "CLONE REJECTED: proposal duplicated an archived candidate; "
                            "invent a distinct variant."
                        )
                        retry_ctx = replace(
                            ctx,
                            role="explore",
                            hide_champion=True,
                            parents=(),
                            recent_asi=ctx.recent_asi + (clone_msg,),
                        )
                        cand, _ = self._propose_unique(
                            propose_fn,
                            retry_ctx,
                            batch_fps,
                            max_retries=self.max_clone_retries - 1,
                            catch_exceptions=safe,
                        )
                    else:
                        cand = None
                    if cand is None:
                        self.clone_skips += 1
                else:
                    self._record_clone_flag(False)
                    if fp is not None:
                        batch_fps.add(fp)
                proposed.append((ctx, cand))
        else:
            batch_fps = set()
            for ctx in contexts:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                cand, n_dups = self._propose_unique(propose_fn, ctx, batch_fps, catch_exceptions=safe)
                self._record_clone_flag(n_dups > 0)
                if cand is None and n_dups > 0:
                    self.clone_skips += 1
                proposed.append((ctx, cand))

        entries: list[EliteEntry] = []
        for ctx, cand in proposed:
            if cand is None:
                continue
            if cost_budget is not None and self.total_cost >= cost_budget:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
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
                        "hypothesis": cand.hypothesis,
                        **cand.meta,
                    },
                )
            except Exception as exc:
                if not safe:
                    raise
                self._record_error("evaluate", ctx, exc)
                continue
            entries.append(self.tell(cand, res, role=ctx.role, generation=ctx.generation))
        return entries

    @property
    def total_cost(self) -> float:
        return sum(r.total_cost for r in self.evaluator.results)

    def run(
        self,
        propose_fn: Callable[[ProposalContext], Candidate | Any],
        *,
        generations: int = 10,
        cost_budget: float | None = None,
        timeout_s: float | None = None,
        max_workers: int = 1,
        catch_exceptions: bool | None = None,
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
            failed_proposals=self.failed_proposals,
            clustering_triggers=self.clustering_triggers,
            role_counts=dict(self.role_counts),
            role_improvements=dict(self.role_improvements),
            stopped_reason=stopped_reason,
        )
