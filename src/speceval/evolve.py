"""Built-in diversity-aware evolutionary optimization loop for SpecEval.

SpecEval works in two modes:
1. **Standalone evaluator** — drop ``SpecEval`` underneath any external optimizer (GEPA,
   AlphaEvolve, OpenEvolve, Optuna, DSPy, or a custom search loop).
2. **Built-in evolutionary loop (``SpecEvolve``)** — pairs SpecEval's conformal /
   expected-value cascade with a zero-dependency MAP-Elites quality-diversity archive,
   anti-clustering escalation (driven directly by ``SpecEval.diversity_stats()``),
   zero-cost clone suppression, and structured ASI feedback.

Because SpecEval yields its largest speedups when proposals span genuinely diverse
architectures and hypotheses—cheaply pruning failed swings while protecting unusual
breakthroughs—combining both sides into one closed loop prevents local-basin collapse
and maximizes both speedup and frontier quality.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .engine import SpecEval
from .policy import AdaptiveVOIPolicy
from .types import CascadeResult, Probe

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


@dataclass(frozen=True)
class EliteEntry:
    """An evaluated candidate stored in ``SpecEvolve``'s history and MAP-Elites archive."""

    candidate: Candidate
    result: CascadeResult
    generation: int
    role: str
    niche: str

    @property
    def score(self) -> float | None:
        return self.result.score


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
    history: list[EliteEntry]
    generations: int
    total_cost: float
    eval_stats: dict[str, Any]
    clone_skips: int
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
    raw: Candidate | Any, *, default_id: str, default_context: str | None = None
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


def _role_directive(role: SlotRole, *, niche_target: str | None = None, clustered: bool = False) -> str:
    if role == "exploit":
        return (
            "Refine the current #1 elite with targeted, evidence-driven improvements using the diagnostics."
        )
    if role == "niche":
        target = f" in niche '{niche_target}'" if niche_target else ""
        return (
            f"Mutate the specialist elite{target} to push its distinct strategy higher rather than "
            "collapsing toward the #1 overall solution."
        )
    if role == "crossover":
        return "Combine the complementary strengths of the two distinct parent elites into a stronger hybrid."
    prefix = "Proposals are clustering narrowly — break out of the local basin. " if clustered else ""
    return (
        f"{prefix}Clean-slate exploration: invent a structurally distinct approach from scratch "
        "without copying the incumbent champion. Weak ideas exit cheaply in SpecEval, so take bold swings."
    )


class SpecEvolve:
    """Built-in MAP-Elites + anti-clustering evolutionary loop powered by ``SpecEval``.

    Supports both:
    - **Integrated mode (``run`` / ``step``):** pass a ``propose_fn(ctx: ProposalContext) -> Candidate``
      and optional ``max_workers`` for parallel proposal generation.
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
        fingerprint_fn: Callable[[Candidate], Hashable | None] | None = _default_fingerprint,
        explore_fraction: float = 0.25,
        clustered_explore_fraction: float = 0.75,
        max_clone_retries: int = 2,
        asi_window: int = 6,
        leaderboard_size: int = 6,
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
        self.fingerprint_fn = fingerprint_fn
        self.explore_fraction = float(explore_fraction)
        self.clustered_explore_fraction = float(clustered_explore_fraction)
        self.max_clone_retries = max(0, int(max_clone_retries))
        self.asi_window = max(1, int(asi_window))
        self.leaderboard_size = max(1, int(leaderboard_size))
        self.rng = random.Random(seed)

        self.generation: int = 0
        self.history: list[EliteEntry] = []
        self.elites: dict[str, EliteEntry] = {}
        self._feature_specialists: dict[str, tuple[float, EliteEntry]] = {}
        self._niche_visits: dict[str, int] = {}
        self._seen_fingerprints: set[Hashable] = set()
        self._recent_asi: list[str] = []
        self._recent_clone_flags: list[bool] = []
        self._best_score: float | None = None
        self.best_entry: EliteEntry | None = None
        self.clone_skips: int = 0
        self.clustering_triggers: int = 0
        self.role_counts: dict[str, int] = {}
        self.role_improvements: dict[str, int] = {}
        self._eval_counter: int = 0

        if seeds:
            self.seed(seeds)

    def seed(self, candidates: Sequence[Candidate | Any]) -> list[EliteEntry]:
        """Evaluate initial Gen-0 seed candidates and populate the MAP-Elites archive."""
        entries: list[EliteEntry] = []
        for idx, raw in enumerate(candidates):
            cand = _coerce_candidate(raw, default_id=f"seed_{idx:02d}")
            fp = self.fingerprint_fn(cand) if self.fingerprint_fn is not None else None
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

    def tell(
        self,
        candidate: Candidate | Any,
        result: CascadeResult,
        *,
        role: str = "external",
        generation: int | None = None,
    ) -> EliteEntry:
        """Ingest an evaluated candidate into the MAP-Elites archive and diversity tracker."""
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
        entry = EliteEntry(
            candidate=cand,
            result=result,
            generation=gen,
            role=role,
            niche=primary_niche,
        )
        self.history.append(entry)
        self.role_counts[role] = self.role_counts.get(role, 0) + 1

        # Record diagnostic ASI for early exits, invalid candidates, or weak full evals
        if result.exited_early or result.invalid:
            self._recent_asi.append(self.evaluator.format_asi(result, include_steps=False))
            if len(self._recent_asi) > self.asi_window * 2:
                self._recent_asi = self._recent_asi[-self.asi_window * 2 :]

        # Update MAP-Elites archive & overall champion only on valid full evaluations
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

            # Track probe-dimension specialists automatically (free secondary niches)
            for pname, pval in result.probe_scalars.items():
                probe = self.evaluator.probes.get(pname)
                if probe is not None and (probe.is_target or probe.is_validation):
                    continue
                cur_sp = self._feature_specialists.get(pname)
                if cur_sp is None or pval > cur_sp[0]:
                    self._feature_specialists[pname] = (float(pval), entry)

        return entry

    def _valid_ranked(self) -> list[EliteEntry]:
        valid = [
            e
            for e in self.history
            if not e.result.invalid and not e.result.exited_early and e.score is not None
        ]
        valid.sort(key=lambda e: float(e.score), reverse=True)  # type: ignore[arg-type]
        return valid

    def _pick_niche_elite(self) -> tuple[str | None, EliteEntry | None]:
        champ_id = self.best_entry.result.candidate_id if self.best_entry is not None else None
        pool: list[tuple[str, EliteEntry]] = []
        for niche, entry in self.elites.items():
            if entry.result.candidate_id != champ_id:
                pool.append((niche, entry))
        for pname, (_, entry) in self._feature_specialists.items():
            if entry.result.candidate_id != champ_id:
                pool.append((f"specialist:{pname}", entry))

        if not pool:
            # Fall back to any distinct valid archive member or champion
            ranked = self._valid_ranked()
            if len(ranked) > 1:
                return ranked[1].niche, ranked[1]
            if self.best_entry is not None:
                return self.best_entry.niche, self.best_entry
            return None, None

        # Prefer the least-visited niche (breaking ties by score, then RNG)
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

    def _pick_crossover_parents(self) -> tuple[EliteEntry, ...]:
        if self.best_entry is None:
            return ()
        _, partner = self._pick_niche_elite()
        if partner is not None and partner.result.candidate_id != self.best_entry.result.candidate_id:
            return (self.best_entry, partner)
        ranked = self._valid_ranked()
        for entry in ranked[1:]:
            if entry.result.candidate_id != self.best_entry.result.candidate_id:
                return (self.best_entry, entry)
        return (self.best_entry,)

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
            if role == "explore":
                parents: tuple[EliteEntry, ...] = ()
                hide_champion = True
            elif role == "exploit":
                parents = (self.best_entry,) if self.best_entry is not None else ()
            elif role == "niche":
                niche_target, niche_parent = self._pick_niche_elite()
                parents = (niche_parent,) if niche_parent is not None else ()
            else:  # crossover
                parents = self._pick_crossover_parents()

            contexts.append(
                ProposalContext(
                    generation=gen,
                    slot=slot,
                    batch_size=k,
                    role=role,
                    directive=_role_directive(role, niche_target=niche_target, clustered=clustered),
                    parents=parents,
                    champion_metrics=champion_metrics,
                    leaderboard=leaderboard,
                    recent_asi=recent_asi,
                    diversity=div,
                    niche_target=niche_target,
                    hide_champion=hide_champion,
                )
            )
        return contexts

    def _propose_unique(
        self,
        propose_fn: Callable[[ProposalContext], Candidate | Any],
        ctx: ProposalContext,
        batch_fps: set[Hashable],
        *,
        max_retries: int | None = None,
    ) -> tuple[Candidate | None, int]:
        limit = self.max_clone_retries if max_retries is None else max(0, int(max_retries))
        retries = 0
        cur_ctx = ctx
        while True:
            raw = propose_fn(cur_ctx)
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
        max_workers: int = 1,
    ) -> list[EliteEntry]:
        """Run one generation: ask -> propose (optionally parallel) -> evaluate via SpecEval -> tell."""
        contexts = self.ask(batch_size=batch_size)
        proposed: list[tuple[ProposalContext, Candidate | None]] = []

        if max_workers > 1 and len(contexts) > 1:
            # Generate initial batch concurrently, then deduplicate & retry clones serially
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(contexts))) as ex:
                raw_batch = list(ex.map(propose_fn, contexts))
            batch_fps: set[Hashable] = set()
            for ctx, raw in zip(contexts, raw_batch):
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
                cand, n_dups = self._propose_unique(propose_fn, ctx, batch_fps)
                self._record_clone_flag(n_dups > 0)
                if cand is None:
                    self.clone_skips += 1
                proposed.append((ctx, cand))

        entries: list[EliteEntry] = []
        for ctx, cand in proposed:
            if cand is None:
                continue
            if cost_budget is not None and self.total_cost >= cost_budget:
                break
            res = self.evaluator.evaluate(
                cand.payload,
                candidate_id=cand.candidate_id,
                context=cand.context,
                meta={
                    "role": ctx.role,
                    "generation": ctx.generation,
                    "niche_target": ctx.niche_target,
                    "hypothesis": cand.hypothesis,
                    **cand.meta,
                },
            )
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
        max_workers: int = 1,
    ) -> EvolutionResult:
        """Run up to ``generations`` of SpecEval-coupled MAP-Elites evolution."""
        stopped_reason = "completed_generations"
        for _ in range(generations):
            if cost_budget is not None and self.total_cost >= cost_budget:
                stopped_reason = "cost_budget_reached"
                break
            self.step(propose_fn, cost_budget=cost_budget, max_workers=max_workers)
            if cost_budget is not None and self.total_cost >= cost_budget:
                stopped_reason = "cost_budget_reached"
                break
        return self.summary(stopped_reason=stopped_reason)

    def summary(self, *, stopped_reason: str = "in_progress") -> EvolutionResult:
        """Return a structured ``EvolutionResult`` snapshot of the archive and SpecEval stats."""
        return EvolutionResult(
            best_candidate=self.best_entry.candidate if self.best_entry is not None else None,
            best_result=self.best_entry.result if self.best_entry is not None else None,
            elites=dict(self.elites),
            history=list(self.history),
            generations=self.generation,
            total_cost=round(self.total_cost, 6),
            eval_stats=self.evaluator.stats(),
            clone_skips=self.clone_skips,
            clustering_triggers=self.clustering_triggers,
            role_counts=dict(self.role_counts),
            role_improvements=dict(self.role_improvements),
            stopped_reason=stopped_reason,
        )
