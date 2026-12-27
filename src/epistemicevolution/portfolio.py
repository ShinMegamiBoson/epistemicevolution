"""Steady-state scheduling for independent SpecEvolve proposals."""

from __future__ import annotations

import ast
import hashlib
import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .critic import PriorArtItem, format_prior_art, normalize_prior_art
from .deduction import _SKILL_OUTPUT
from .evolve import ProposalContext
from .skills import try_parse_skill_deck
from .types import CascadeResult

ParentKey = tuple[float, ...]

_RESEARCH_TASTE_ARMS = (
    (
        "confound_repair",
        (
            "Start strictly from a failure, regression, instability or bottleneck in measured telemetry. "
            "Identify its root cause and implement one targeted, general repair. Preserve strong regimes."
        ),
    ),
    (
        "problem_gate_deletion",
        (
            "Question whether a mechanism, clamp, heuristic or state buffer should exist at all. "
            "Before adding machinery, delete, simplify or invert a bloated or conflicting design choice. "
            "Improve generalization, speed and scale transfer while meeting or beating the objective."
        ),
    ),
    (
        "irreducible_recombine",
        (
            "Break prior evidence and specialist elites into irreducible operators, signals and guardrails. "
            "Trace their observed wins and losses. Cross two orthogonal, supported components so their "
            "interaction achieves what neither parent can do alone. Reject minor scalar or schedule tweaks "
            "unless telemetry shows a sharp boundary."
        ),
    ),
    (
        "literature_transfer",
        (
            "Explore independently without anchoring on the incumbent. If prior art is supplied, transfer "
            "one concrete mechanism from it. Cite its exact ID in a brief code comment and explain how "
            "the mechanism addresses a weakness in the evidence. Otherwise transfer a non-obvious mechanism "
            "from an adjacent field of machine learning or numerical methods."
        ),
    ),
    (
        "scale_invariant_guardrail",
        (
            "Find where the parent's rule breaks across width, depth, horizon, sparsity or learning-rate "
            "scale. Replace fragile constants with an inexpensive dimensionless observable such as relative "
            "magnitudes, normalized variance, alignment or hit reliability. Adapt without fingerprinting "
            "the benchmark."
        ),
    ),
)

_SKILL_ARMS = (
    (
        "refine_weakest_regime_cards: Find where the parent scores worst. Clarify the trigger and "
        "verification steps on the cards responsible while preserving advice that works elsewhere."
    ),
    (
        "add_failure_grounded_card: Cover a recurring failure with one actionable card. Cite only "
        "trace IDs present in the evidence. If space is tight, merge redundant advice first."
    ),
    (
        "prune_and_sharpen_escalation_rules: Remove redundant cards and specify what evidence "
        "warrants escalation and what would resolve the uncertainty."
    ),
    (
        "crossover_two_skill_decks: Combine complementary cards from both parents. Reconcile "
        "conflicting guidance and merge overlapping triggers. If only one deck is available, "
        "combine its strongest cards with a new approach to its weakest cases."
    ),
    (
        "reframe_trigger_and_anti_patterns: Narrow ambiguous triggers and describe the benign "
        "cases that should prevent a false positive. Preserve coverage of genuine failures."
    ),
)


def _validate_proposal_strategy(strategy: str) -> str:
    if strategy not in ("default", "research_taste"):
        raise ValueError(f"Invalid proposal_strategy={strategy!r}, expected 'default' or 'research_taste'")
    return strategy


@dataclass(frozen=True)
class PortfolioProposal:
    """A single dispatch, with decisions fixed at proposal time."""

    serial: int
    context: ProposalContext
    arm: int
    focus: str | None
    prompt: str
    effort: str
    rescue: bool
    arm_name: str = ""


class PortfolioEvolutionScheduler:
    """Balance five mutation strategies using feedback from completed evaluations.

    The coordinator owns scheduling and credit. Workers may call claim concurrently
    so even equivalent proposals finishing together spend only one evaluation.
    """

    def __init__(
        self,
        width: int,
        batch_size: int,
        default_effort: str = "medium",
        artifact_kind: str = "code",
        proposal_strategy: str = "default",
        prior_art: Sequence[PriorArtItem | Mapping[str, Any]] = (),
        *,
        milestone_margin: float = 0.0,
    ) -> None:
        if not math.isfinite(milestone_margin) or milestone_margin < 0:
            raise ValueError("milestone_margin must be finite and non-negative")
        self.artifact_kind = artifact_kind
        self.proposal_strategy = _validate_proposal_strategy(proposal_strategy)
        self.prior_art = normalize_prior_art(prior_art)
        self.prior_art_text = format_prior_art(self.prior_art)
        self.width = max(1, width)
        self.batch = max(4, batch_size, self.width)
        self.default_effort = default_effort
        self._lock = threading.Lock()
        self.seen: set[str] = set()
        self.sequence = 0
        self.completed = 0
        self.full_count = 0
        self.explore_dispatches = 0
        self.stale = 0
        self.best = -math.inf
        self._archive_best = -math.inf
        self.milestone_margin = milestone_margin
        self.milestone_count = 0
        self.milestone_score = -math.inf
        self.rejected_ideas: deque[dict[str, Any]] = deque(maxlen=32)
        self.errors: deque[str] = deque(maxlen=5)
        self.successes: deque[str] = deque(maxlen=5)
        self.recent_changes: deque[str] = deque(maxlen=5)
        self.regime_best: dict[str, float] = {}
        self.regime_center: dict[str, float] = {}
        self.regime_count: dict[str, int] = {}
        self.regime_history: deque[dict[str, float]] = deque(maxlen=24)
        self.parent_visits: dict[ParentKey, int] = {}
        self.arm_trials = [0] * 5
        self.arm_reward = [0.0] * 5
        self.recent_arms: deque[int] = deque(maxlen=8)
        self.recent_full: deque[int] = deque(maxlen=12)
        self.inflight: dict[int, tuple[int, ParentKey, str | None]] = {}
        self.parent_pending: dict[ParentKey, int] = {}
        self.focus_pending: dict[str, int] = {}
        self.arm_pending = [0] * 5

    @staticmethod
    def fingerprint(code: str) -> str:
        try:
            canonical = ast.dump(ast.parse(code), include_attributes=False)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            canonical = code.strip()
        # JSON decks also parse as Python dict expressions. In either case,
        # compare their active advice independently of JSON and card order.
        deck = try_parse_skill_deck(code)
        if deck is not None:
            return deck.canonical_fingerprint()
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def claim(self, code: str) -> bool:
        key = self.fingerprint(code)
        with self._lock:
            if key in self.seen:
                return False
            self.seen.add(key)
        return True

    @staticmethod
    def numeric(values: object) -> dict[str, float]:
        if not isinstance(values, Mapping):
            return {}
        return {
            str(key): float(value)
            for key, value in values.items()
            if isinstance(value, (int, float)) and math.isfinite(value)
        }

    def observe_regimes(self, scores: Mapping[str, float]) -> None:
        if not scores:
            return
        self.regime_history.append(dict(scores))
        for key, value in scores.items():
            self.regime_best[key] = max(self.regime_best.get(key, -math.inf), value)
            count = self.regime_count.get(key, 0) + 1
            self.regime_count[key] = count
            old = self.regime_center.get(key, value)
            self.regime_center[key] = old + (value - old) / min(count, 12)

    @staticmethod
    def parent_score(ctx: ProposalContext) -> float:
        scores = [
            p.score for p in ctx.parents if isinstance(p.score, (int, float)) and math.isfinite(p.score)
        ]
        return max(scores) if scores else -math.inf

    @staticmethod
    def parent_key(ctx: ProposalContext) -> ParentKey:
        scores = [
            round(p.score, 7)
            for p in ctx.parents
            if isinstance(p.score, (int, float)) and math.isfinite(p.score)
        ]
        return tuple(scores)

    def choose_context(self, contexts: Sequence[ProposalContext], serial: int, progress: float) -> int:
        scores = [self.parent_score(ctx) for ctx in contexts]
        leader = max(range(len(contexts)), key=lambda i: scores[i])
        top = scores[leader]

        # Keep proposal scheduling tied to the visible archive, even when a full
        # result has already advanced the global best ahead of the next ask.
        if top > self._archive_best:
            if self._archive_best != -math.inf:
                self.successes.append(f"new archive frontier {top:.6g}")
                self.stale = 0
            self._archive_best = top
            if self.best == -math.inf:
                self.milestone_score = top
            self.best = max(self.best, top)

        if len(contexts) == 1:
            return 0

        stalled = self.stale >= max(5, self.width)
        if serial == 1:
            return leader

        # Cover clean-slate exploration once, even for a single four-slot run.
        if serial == self.batch and self.explore_dispatches == 0:
            for i, ctx in enumerate(contexts):
                if ctx.hide_champion or "explore" in ctx.role.lower():
                    return i

        if progress >= 0.78:
            exploit = serial % 4 != 0
        elif stalled:
            exploit = serial % 3 == 1
        else:
            exploit = serial % 5 in (1, 3, 0)

        if exploit:
            return leader

        finite = [s for s in scores if s != -math.inf]
        spread = max(finite) - min(finite) if finite else 0.0
        spread = max(spread, 0.000001)
        preferred = (serial - 1) % len(contexts)
        best_index = preferred
        best_value = -math.inf

        for i, ctx in enumerate(contexts):
            key = self.parent_key(ctx)
            role = ctx.role.lower()
            visits = self.parent_visits.get(key, 0)
            pending = self.parent_pending.get(key, 0)
            quality = 0.0
            if scores[i] != -math.inf and top != -math.inf:
                quality = max(0.0, 1.0 - (top - scores[i]) / spread)

            value = 0.42 * quality
            value += 0.45 / math.sqrt(1.0 + visits)
            value -= 0.42 * pending
            if "niche" in role:
                value += 0.42
            elif "cross" in role:
                value += 0.23
            elif "explore" in role:
                value += 0.16 if stalled else 0.06
            if i == preferred:
                value += 0.15
            if i == leader:
                value -= 0.30
            if value > best_value:
                best_value = value
                best_index = i

        return best_index

    def choose_arm(self, serial: int, progress: float, specialist: bool) -> int:
        # The first wave deliberately covers different decision mechanisms.
        opening = (0, 1, 2, 3, 4)
        if serial <= len(opening):
            return opening[serial - 1]

        total = sum(self.arm_trials) + sum(self.arm_pending)
        stalled = self.stale >= max(5, self.width)
        best_value = -math.inf
        selected = 0

        for arm in range(len(self.arm_trials)):
            n = self.arm_trials[arm]
            pending = self.arm_pending[arm]
            mean = (self.arm_reward[arm] + 0.45) / (n + 1.5)
            uncertainty = math.sqrt(math.log(2.0 + total) / (1.0 + n + pending))
            value = mean + 0.36 * uncertainty - 0.13 * pending
            value -= 0.025 * self.recent_arms.count(arm)
            if specialist and arm in (1, 2, 4):
                value += 0.10
            if stalled and arm in (1, 2, 3):
                value += 0.12
            if progress > 0.70 and arm in (0, 4):
                value += 0.15
            if progress > 0.88 and arm == 3:
                value -= 0.20
            if value > best_value:
                best_value = value
                selected = arm
        return selected

    def regime_scale(self, key: str) -> float:
        center = self.regime_center.get(key, 0.0)
        values = [row[key] for row in self.regime_history if key in row]
        if len(values) < 2:
            return max(0.0001, 0.02 * abs(center))
        spread = sum(abs(v - center) for v in values) / len(values)
        return max(spread, 0.002 * abs(center), 0.000001)

    def choose_focus(self, serial: int, arm: int) -> str | None:
        if not self.regime_best or arm == 0:
            return None

        keys = list(self.regime_best)
        best_key = None
        best_value = -math.inf
        for i, key in enumerate(keys):
            center = self.regime_center[key]
            gap = self.regime_best[key] - center
            scale = self.regime_scale(key)
            opportunity = min(3.0, gap / scale)
            reliability = min(1.0, self.regime_count[key] / 4.0)
            value = opportunity * (0.5 + 0.5 * reliability)
            value -= 0.85 * self.focus_pending.get(key, 0)
            if (i + serial) % len(keys) == 0:
                value += 0.22
            if value > best_value:
                best_value = value
                best_key = key

        return best_key

    @staticmethod
    def instruction(arm: int) -> str:
        if arm == 0:
            return (
                "Preserve the parent's successful architecture. Find its most "
                "consequential decision error and implement one substantive "
                "localized correction. Prefer a better comparison or estimate "
                "over adding many independent heuristics. Preserve its fast path."
            )
        if arm == 1:
            return (
                "Look for coupled decisions that the parent makes independently. "
                "An attractive immediate choice can consume a scarce resource, "
                "eliminate future options, or create a downstream bottleneck. "
                "Improve the decision rule using a cheap estimate of opportunity "
                "cost, future flexibility, or marginal congestion. Apply it only "
                "where the problem semantics justify it. Keep a cheap fallback "
                "when the alternatives are equivalent or the estimate is noisy."
            )
        if arm == 2:
            return (
                "Improve a myopic decision using bounded lookahead or local "
                "repair. First shortlist a few promising alternatives with the "
                "existing fast rule, then distinguish them by their downstream "
                "effect. Reuse intermediate state instead of recomputing all "
                "choices. Adapt the work to input size and return the original "
                "feasible choice if refinement cannot safely improve it."
            )
        if arm == 3:
            return (
                "Develop the distinctive strategy of this parent rather than "
                "copying the overall leader. Identify a limitation in its state "
                "representation or update mechanism. Replace that limitation "
                "with a genuinely different mechanism that exploits information "
                "already available in the input. Retain reliable behavior for "
                "small, degenerate, or unusually large instances."
            )
        return (
            "Find where the parent's otherwise effective rule breaks down. "
            "Use an inexpensive observable property of the current state to "
            "adapt between aggressive and conservative decisions. Derive the "
            "switch from relative magnitudes, uncertainty, or remaining options, "
            "not from benchmark identity or arbitrary case-specific thresholds. "
            "Preserve the parent's behavior outside the affected states."
        )

    def focus_note(self, focus: str | None) -> str:
        if focus is None or self.regime_count.get(focus, 0) < 2:
            return ""
        center = self.regime_center[focus]
        best = self.regime_best[focus]
        return (
            f"Development evidence: slice {str(focus)[:90]} has a recent "
            f"population center of {center:.6g} and best {best:.6g}. "
            "These are population statistics, not necessarily this parent's "
            "scores. Infer a transferable input property behind the difference. "
            "Improve that property without testing slice names or sacrificing "
            "the common cases."
        )

    def ask(self, contexts: Sequence[ProposalContext], progress: float) -> PortfolioProposal:
        """Select and reserve one proposal from a fresh SpecEvolve context set."""
        self.sequence += 1
        serial = self.sequence
        ctx = contexts[self.choose_context(contexts, serial, progress)]
        skills = self.artifact_kind == "skill_deck"
        research = self.proposal_strategy == "research_taste" and not skills
        role = ctx.role.lower()
        specialist = (
            "niche" in role
            or "explore" in role
            or "cross" in role
            or self.parent_score(ctx) < self._archive_best
        )
        arm = self.choose_arm(serial, progress, specialist)
        if (skills and arm == 3) or (research and arm == 2):
            ctx = next((c for c in contexts if len(c.parents) >= 2 and not c.hide_champion), ctx)
            role = ctx.role.lower()
            specialist = specialist or len(ctx.parents) >= 2
        elif research and arm == 3:
            ctx = next((c for c in contexts if c.hide_champion), None) or replace(
                ctx,
                role="explore",
                directive="Design an independent solution from the available evidence.",
                hide_champion=True,
                parents=(),
                focus_component=None,
            )
            role = ctx.role.lower()
            specialist = False
        if ctx.hide_champion or "explore" in role:
            self.explore_dispatches += 1
            if not ctx.hide_champion:
                ctx = replace(ctx, hide_champion=True)
        parent_key = self.parent_key(ctx)
        focus = self.choose_focus(serial, arm)
        arm_name = ""
        if research:
            arm_name, instruction = _RESEARCH_TASTE_ARMS[arm]
            direction = f"{arm_name}: {instruction}"
        else:
            direction = _SKILL_ARMS[arm] if skills else self.instruction(arm)

        if specialist:
            direction += (
                " Preserve the specialist's distinctive advantage. Borrow "
                "complementary ideas only when they address a clear weakness."
            )

        stalled = self.stale >= max(5, self.width)
        if stalled and arm != 0:
            direction += (
                " The archive has stalled. Rethink when the agent should apply the advice."
                if skills
                else " The archive has stalled. Avoid another minor weight change; "
                "change which information governs the decision."
            )

        notes = []
        if ctx.hide_champion:
            notes.append(
                "CHAMPION-HIDDEN EXPLORE: Design a fresh deck from the observed failures."
                if skills
                else "CHAMPION-HIDDEN EXPLORE: Invent a distinct, fast architecture grounded "
                "in the domain physics and problem constraints."
            )
        focus_note = self.focus_note(focus)
        if focus_note:
            notes.append(focus_note)
        if self.errors:
            label = "Avoid recent deck failures:\n" if skills else "Avoid recent implementation failures:\n"
            notes.append(label + "\n".join(list(self.errors)[-3:]))
        if self.successes:
            notes.append("Recent development evidence: " + "; ".join(list(self.successes)[-3:]))
        if self.recent_changes and arm != 3:
            notes.append(
                "Observed full-evaluation improvements: " + "; ".join(list(self.recent_changes)[-2:])
            )
        if self.prior_art and self.proposal_strategy == "research_taste" and (
            arm == 3 or ctx.hide_champion or stalled
        ):
            notes.append("Supplied prior art:\n" + self.prior_art_text)

        output = (
            _SKILL_OUTPUT
            if skills
            else (
                "Optimize overall quality under the actual execution limits. "
                "Use only the allowed imports and builtins. Preserve all required "
                "signatures, output shapes, feasibility constraints, and state "
                "semantics. Check initialization, empty inputs, ties, boundary "
                "conditions, and loop termination. Avoid expensive unrestricted "
                "search and unnecessary rewrites. Never hardcode measured examples "
                "or infer hidden identifiers. Return exactly one complete candidate "
                "in a fenced python block, with no additional prose."
            )
        )
        prompt = (
            f"{ctx.to_prompt_context()}\n\n"
            f"Independent proposal {serial}. {direction}\n" + "\n".join(notes) + "\n" + output
        )

        fast = (
            (serial == 1 and self.width > 1)
            or (serial > self.width and arm == 0 and serial % 3 == 0)
            or progress >= 0.88
        )
        effort = "low" if fast else self.default_effort
        rescue = progress < 0.84 and (specialist or arm in (1, 2, 3))

        self.inflight[serial] = (arm, parent_key, focus)
        self.parent_visits[parent_key] = self.parent_visits.get(parent_key, 0) + 1
        self.parent_pending[parent_key] = self.parent_pending.get(parent_key, 0) + 1
        if focus is not None:
            self.focus_pending[focus] = self.focus_pending.get(focus, 0) + 1
        self.arm_pending[arm] += 1
        self.recent_arms.append(arm)

        return PortfolioProposal(serial, ctx, arm, focus, prompt, effort, rescue, arm_name)

    def release(self, serial: int) -> tuple[int, str | None]:
        arm, key, focus = self.inflight.pop(serial)
        self.arm_pending[arm] -= 1
        self.parent_pending[key] -= 1
        if focus is not None:
            self.focus_pending[focus] -= 1
        return arm, focus

    def credit(self, scores: Mapping[str, float], focus: str | None) -> tuple[float, bool]:
        # Estimate broad improvement and specialist gains separately so that
        # one exceptional slice cannot dominate repeated broad regressions.
        if not scores:
            return 0.25, False

        normalized = []
        gains = []
        focus_gain = 0.0

        for key, value in scores.items():
            if key not in self.regime_center:
                continue
            center = self.regime_center[key]
            scale = self.regime_scale(key)
            delta = (value - center) / scale
            normalized.append(max(-2.0, min(2.0, delta)))
            old_best = self.regime_best[key]
            if value > old_best:
                gain = min(2.0, (value - old_best) / scale)
                gains.append((gain, key, value))
                if key == focus:
                    focus_gain = gain

        if not normalized:
            return 0.25, False

        broad = sum(normalized) / len(normalized)
        positive = sum(1 for x in normalized if x > 0.0)
        breadth = positive / len(normalized)
        reward = 0.22 + 0.17 * broad + 0.16 * breadth
        reward += 0.12 * min(1.0, focus_gain)
        if gains:
            reward += 0.18 * min(1.0, sum(g[0] for g in gains))
            gain, key, value = max(gains, key=lambda g: g[0])
            if gain > 0.02:
                self.recent_changes.append(f"{str(key)[:60]} reached {value:.6g}")

        productive = broad > 0.12 and breadth >= 0.5 and bool(gains)
        return max(0.02, min(1.0, reward)), productive

    def record_rejection(
        self,
        idea_id: str,
        summary: str,
        score: float | None,
        payload_ref: Any = None,
        *,
        incumbent_score_at_rejection: float | None = None,
    ) -> None:
        """Retain one entry per idea. The caller owns the referenced payload."""
        incumbent = self.best if incumbent_score_at_rejection is None else incumbent_score_at_rejection
        # A rejection reported late may predate the current milestone.
        last_probed = self.milestone_count - int(incumbent < self.milestone_score)
        for idea in self.rejected_ideas:
            if idea["idea_id"] == idea_id:
                last_probed = max(last_probed, idea["last_probed_milestone"])
                self.rejected_ideas.remove(idea)
                break
        self.rejected_ideas.append(
            {
                "idea_id": idea_id,
                "summary": summary,
                "score": score if score is not None and math.isfinite(score) else None,
                "incumbent_score_at_rejection": incumbent if math.isfinite(incumbent) else None,
                "payload_ref": payload_ref,
                "last_probed_milestone": last_probed,
            }
        )

    def record_milestone(self, score: float | None = None) -> bool:
        """Advance once the global best exceeds the last milestone by the configured margin."""
        score = self.best if score is None else score
        if not math.isfinite(score) or score < self.best:
            return False
        self.best = score
        if score <= self.milestone_score + self.milestone_margin:
            return False
        self.milestone_count += 1
        self.milestone_score = score
        return True

    def pop_reprobe_candidates(self, limit: int = 2) -> list[dict[str, Any]]:
        """Return each eligible idea at most once per milestone, in rejection order."""
        picked = []
        for idea in self.rejected_ideas:
            if len(picked) >= limit:
                break
            incumbent = idea["incumbent_score_at_rejection"]
            if incumbent is not None and incumbent >= self.best:
                continue
            if idea["last_probed_milestone"] < self.milestone_count:
                idea["last_probed_milestone"] = self.milestone_count
                picked.append(idea.copy())
        return picked

    def ingest(self, serial: int, result: CascadeResult | None = None, *, error: str | None = None) -> None:
        """Settle a proposal. A duplicate has neither a result nor an error."""
        arm, focus = self.release(serial)
        self.arm_trials[arm] += 1
        self.stale += 1
        if result is None:
            if error and error not in self.errors:
                self.errors.append(error)
            return

        self.completed += 1
        meta = result.meta
        self.recent_full.append(1 if result.is_full_eval else 0)

        if result.is_full_eval:
            self.full_count += 1
            if result.score is not None and result.score > self.best:
                self.record_milestone(result.score)
            scores = self.numeric(meta.get("regime_means"))
            reward, productive = self.credit(scores, focus)
            self.arm_reward[arm] += reward
            self.observe_regimes(scores)
            if productive:
                self.stale = max(0, self.stale - 2)
        else:
            traces = meta.get("failure_traces")
            if traces:
                message = str(traces)[:280]
                if message not in self.errors:
                    self.errors.append(message)
            else:
                self.arm_reward[arm] += 0.035

    def to_state_dict(self) -> dict[str, Any]:
        """Snapshot durable statistics. Reservations expire with the worker pool."""
        with self._lock:
            seen = sorted(self.seen)
        return {
            "proposal_strategy": self.proposal_strategy,
            "sequence": self.sequence,
            "completed": self.completed,
            "full_count": self.full_count,
            "explore_dispatches": self.explore_dispatches,
            "stale": self.stale,
            "best": self.best if math.isfinite(self.best) else None,
            "archive_best": self._archive_best if math.isfinite(self._archive_best) else None,
            "milestone_margin": self.milestone_margin,
            "milestone_count": self.milestone_count,
            "milestone_score": self.milestone_score if math.isfinite(self.milestone_score) else None,
            "rejected_ideas": [idea.copy() for idea in self.rejected_ideas],
            "seen": seen,
            "arm_trials": list(self.arm_trials),
            "arm_reward": list(self.arm_reward),
            "recent_arms": list(self.recent_arms),
            "recent_full": list(self.recent_full),
            "parent_visits": [[list(k), n] for k, n in self.parent_visits.items()],
            "regime_best": dict(self.regime_best),
            "regime_center": dict(self.regime_center),
            "regime_count": dict(self.regime_count),
            "regime_history": list(self.regime_history),
            "errors": list(self.errors),
            "successes": list(self.successes),
            "recent_changes": list(self.recent_changes),
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        """Restore into an idle scheduler, retaining the current run's worker settings."""
        self.proposal_strategy = _validate_proposal_strategy(d.get("proposal_strategy", "default"))
        self.inflight.clear()
        self.arm_pending = [0] * 5
        self.parent_pending.clear()
        self.focus_pending.clear()
        self.sequence = int(d.get("sequence", 0))
        self.completed = int(d.get("completed", 0))
        self.full_count = int(d.get("full_count", 0))
        self.explore_dispatches = int(d.get("explore_dispatches", 0))
        self.stale = int(d.get("stale", 0))
        self.best = float(d["best"]) if d.get("best") is not None else -math.inf
        archive_best = d.get("archive_best", self.best)
        self._archive_best = float(archive_best) if archive_best is not None else -math.inf
        self.milestone_margin = float(d.get("milestone_margin", self.milestone_margin))
        self.milestone_count = int(d.get("milestone_count", 0))
        milestone_score = d.get("milestone_score", self.best)
        self.milestone_score = float(milestone_score) if milestone_score is not None else -math.inf
        self.rejected_ideas.clear()
        self.rejected_ideas.extend(dict(idea) for idea in d.get("rejected_ideas", []))
        self.seen = set(d.get("seen", []))
        self.arm_trials = list(d.get("arm_trials", [0] * 5))
        self.arm_reward = list(d.get("arm_reward", [0.0] * 5))
        self.parent_visits = {tuple(k): int(n) for k, n in d.get("parent_visits", [])}
        self.regime_center = self.numeric(d.get("regime_center"))
        self.regime_best = self.numeric(d.get("regime_best")) or dict(self.regime_center)
        self.regime_count = {k: int(n) for k, n in d.get("regime_count", {}).items()}
        for key, value in self.regime_best.items():
            self.regime_center.setdefault(key, value)
            self.regime_count.setdefault(key, 1)
        for name in ("recent_arms", "recent_full", "regime_history", "errors", "successes", "recent_changes"):
            history = getattr(self, name)
            history.clear()
            history.extend(d.get(name, []))
