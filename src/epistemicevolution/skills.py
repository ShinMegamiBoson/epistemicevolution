"""Advisory skill decks and recurring action sequences for a fixed evaluation harness."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from heapq import nlargest
from itertools import combinations
from statistics import mean, stdev
from typing import Any

from .deduction import CandidateRecord, extract_json_object


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _text(data: Mapping[str, Any], key: str, default: str = "") -> str:
    value = data.get(key, default)
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


@dataclass(frozen=True)
class SkillCard:
    """One piece of advice, including when to apply it and when to hold back."""

    skill_id: str
    title: str
    trigger: str
    guidance: str
    escalation_rule: str = ""
    anti_pattern: str = ""
    source_traces: tuple[str, ...] = ()
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "title": self.title,
            "trigger": self.trigger,
            "guidance": self.guidance,
            "escalation_rule": self.escalation_rule,
            "anti_pattern": self.anti_pattern,
            "source_traces": list(self.source_traces),
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillCard:
        if not isinstance(data, Mapping):
            raise TypeError("Each card must be an object")
        traces = data.get("source_traces", ())
        if not isinstance(traces, (list, tuple)) or not all(isinstance(t, str) for t in traces):
            raise ValueError("source_traces must be an array of strings")
        active = data.get("active", True)
        if not isinstance(active, bool):
            raise TypeError("active must be a boolean")
        return cls(
            skill_id=_text(data, "skill_id"),
            title=_text(data, "title"),
            trigger=_text(data, "trigger"),
            guidance=_text(data, "guidance"),
            escalation_rule=_text(data, "escalation_rule"),
            anti_pattern=_text(data, "anti_pattern"),
            source_traces=tuple(traces),
            active=active,
        )

    def _fields(self) -> tuple[str, ...]:
        return self.title, self.trigger, self.guidance, self.escalation_rule, self.anti_pattern

    def canonical_text(self) -> str:
        # Preserve field boundaries even when the same words move between fields.
        return json.dumps([_normalize(s) for s in self._fields()], ensure_ascii=False)


@dataclass(frozen=True)
class SkillDeck:
    """A bounded collection of advisory cards. Inactive cards stay in the archive."""

    name: str
    role: str = "agent"
    cards: tuple[SkillCard, ...] = ()
    max_cards: int = 16
    max_chars: int = 12_000
    notes: str = ""

    def active_cards(self) -> tuple[SkillCard, ...]:
        return tuple(card for card in self.cards if card.active)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "cards": [card.to_dict() for card in self.cards],
            "max_cards": self.max_cards,
            "max_chars": self.max_chars,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillDeck:
        if not isinstance(data, Mapping) or not isinstance(data.get("cards"), list):
            raise TypeError("A SkillDeck must be an object with a cards array")
        max_cards, max_chars = data.get("max_cards", cls.max_cards), data.get("max_chars", cls.max_chars)
        if type(max_cards) is not int or type(max_chars) is not int:
            raise ValueError("max_cards and max_chars must be integers")
        return cls(
            name=_text(data, "name"),
            role=_text(data, "role", cls.role),
            cards=tuple(SkillCard.from_dict(card) for card in data["cards"]),
            max_cards=max_cards,
            max_chars=max_chars,
            notes=_text(data, "notes"),
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> SkillDeck:
        try:
            return cls.from_dict(json.loads(text))
        except (TypeError, RecursionError) as exc:
            raise ValueError(str(exc)) from exc

    def render_prompt(self, header: str | None = None) -> str:
        blocks = [f"## {self.name.strip()}" if header is None else header.strip()]
        for card in self.active_cards():
            lines = [
                f"### {card.title.strip()} ({card.skill_id.strip()})",
                f"When: {card.trigger.strip()}",
                f"Verify: {card.guidance.strip()}",
            ]
            if card.escalation_rule.strip():
                lines.append(f"Before dismissing / Escalate: {card.escalation_rule.strip()}")
            if card.anti_pattern.strip():
                lines.append(f"Avoid false positives: {card.anti_pattern.strip()}")
            blocks.append("\n".join(lines))
        return "\n\n".join(filter(None, blocks))

    def canonical_fingerprint(self) -> str:
        cards = sorted(card.canonical_text() for card in self.active_cards())
        payload = json.dumps([_normalize(self.role), cards], ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def structural_features(self) -> tuple[float, ...]:
        from .features import _skill_deck_features

        return _skill_deck_features(self)

    def validate(self) -> tuple[bool, str]:
        if not self.name.strip():
            return False, "Deck name is required"
        active = self.active_cards()
        if not active:
            return False, "At least one active card is required"
        ids: set[str] = set()
        for card in self.cards:
            key = card.skill_id.strip()
            if not key:
                return False, "Every card needs a non-empty skill_id"
            if key in ids:
                return False, f"Duplicate skill_id: {key}"
            ids.add(key)
            if card.active:
                for attr in ("title", "trigger", "guidance"):
                    if not getattr(card, attr).strip():
                        return False, f"Card {key} needs a non-empty {attr}"
        if len(active) > self.max_cards:
            return False, f"Active card count exceeds max_cards={self.max_cards}"
        if len(self.render_prompt()) > self.max_chars:
            return False, f"Rendered prompt exceeds max_chars={self.max_chars}"
        return True, ""

    def diff_summary(self, parent: SkillDeck) -> str:
        before = {c.skill_id: c for c in parent.cards}
        after = {c.skill_id: c for c in self.cards}
        changes = [f"+{key}" for key in sorted(after.keys() - before.keys())]
        changes.extend(f"-{key}" for key in sorted(before.keys() - after.keys()))
        changes.extend(f"~{key}" for key in sorted(before.keys() & after.keys()) if before[key] != after[key])
        return " ".join(changes)


def extract_skill_deck(text: str) -> SkillDeck:
    """Read a raw or fenced JSON deck from a model reply."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a SkillDeck response string")
    try:
        if text.lstrip().startswith(("{", "[")):
            return SkillDeck.from_json(text)
        return SkillDeck.from_dict(extract_json_object(text))
    except (TypeError, RecursionError) as exc:
        raise ValueError(str(exc)) from exc


def try_parse_skill_deck(text: Any) -> SkillDeck | None:
    """Recognize serialized decks without scanning arbitrary prose for embedded JSON."""
    if not isinstance(text, str) or not text.lstrip().startswith("{"):
        return None
    try:
        return SkillDeck.from_json(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class SkillCardAttribution:
    """Measured effect of keeping one card while holding the rest of the deck fixed."""

    skill_id: str
    title: str
    baseline_score: float
    ablated_score: float
    marginal_delta: float
    slice_deltas: dict[str, float]
    char_delta: int
    classification: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _without_cards(deck: SkillDeck, ids: set[str]) -> SkillDeck:
    return replace(deck, cards=tuple(card for card in deck.cards if card.skill_id not in ids))


def _score(result: Mapping[str, Any]) -> float:
    score = float(result["score"])
    if not math.isfinite(score):
        raise ValueError("Skill deck evaluation requires a finite score")
    return score


def _slices(result: Mapping[str, Any]) -> Mapping[str, float]:
    return result.get("regimes") or result.get("slice_scores") or {}


@dataclass(frozen=True)
class NoiseCalibration:
    """Score variation on repeats of one seed and across seed means."""

    same_seed_std: float
    cross_seed_std: float
    same_seed_se: float
    recommended_tol: float
    paired_variance_ratio: float
    eval_calls: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SeededEval = Callable[[SkillDeck, int], Mapping[str, Any]]
_SeedCache = Mapping[int, Sequence[Mapping[str, Any]]]


def _check_seeds(seeds: Sequence[int]) -> None:
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty sequence of distinct integers")


def _check_tolerance(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def calibrate_eval_noise(
    deck: SkillDeck,
    seeded_eval_fn: _SeededEval,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    repeat_same_seed: int = 2,
    min_tol: float = 1e-6,
    z: float = 1.645,
) -> tuple[NoiseCalibration, dict[int, list[dict[str, Any]]]]:
    """Measure paired noise and keep every baseline draw for subsequent comparisons.

    Each seed has equal weight in the cross-seed estimate. With just one seed
    only repeat noise can be estimated and the cross-seed spread is reported as zero.
    """
    _check_seeds(seeds)
    if type(repeat_same_seed) is not int or repeat_same_seed < 2:
        raise ValueError("repeat_same_seed must be an integer of at least two")
    _check_tolerance(min_tol, "min_tol")
    _check_tolerance(z, "z")
    cache: dict[int, list[dict[str, Any]]] = {}
    for seed in seeds:
        cache[seed] = []
        for _ in range(repeat_same_seed if seed == seeds[0] else 1):
            row = dict(seeded_eval_fn(deck, seed))
            _score(row)
            cache[seed].append(row)
    same = stdev(map(_score, cache[seeds[0]]))
    cross = stdev(mean(map(_score, rows)) for rows in cache.values()) if len(seeds) > 1 else 0.0
    se = math.sqrt(2) * same
    return NoiseCalibration(
        same_seed_std=same,
        cross_seed_std=cross,
        same_seed_se=se,
        recommended_tol=max(min_tol, z * se),
        paired_variance_ratio=cross / max(same, 1e-12),
        eval_calls=sum(map(len, cache.values())),
    ), cache


def _average(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if len(rows) == 1:
        _score(rows[0])
        return rows[0]
    slices = [_slices(row) for row in rows]
    return {
        "score": mean(map(_score, rows)),
        "regimes": {k: mean(float(s[k]) for s in slices) for k in slices[0] if all(k in s for s in slices)},
    }


@dataclass(frozen=True)
class _Comparison:
    baseline: Mapping[str, Any]
    candidate: Mapping[str, Any]
    tol: float

    @property
    def gain(self) -> float:
        return _score(self.candidate) - _score(self.baseline)

    @property
    def allows_removal(self) -> bool:
        return _score(self.candidate) >= _score(self.baseline) - self.tol

    def attribution(self, card: SkillCard, char_delta: int) -> SkillCardAttribution:
        delta = -self.gain
        slices, other = _slices(self.baseline), _slices(self.candidate)
        classification = "neutral"
        if delta > self.tol:
            classification = "beneficial"
        elif delta < -self.tol:
            classification = "harmful"
        return SkillCardAttribution(
            skill_id=card.skill_id,
            title=card.title,
            baseline_score=_score(self.baseline),
            ablated_score=_score(self.candidate),
            marginal_delta=delta,
            slice_deltas={k: float(v) - float(other[k]) for k, v in slices.items() if k in other},
            char_delta=char_delta,
            classification=classification,
        )


def _validate_ablation(deck: SkillDeck, neutral_tol: float, max_workers: int) -> None:
    _check_tolerance(neutral_tol, "neutral_tol")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    if len(deck.active_cards()) > 1:
        valid, reason = deck.validate()
        if not valid:
            raise ValueError(reason)


def ablate_skill_deck(
    deck: SkillDeck,
    eval_fn: Callable[[SkillDeck], Mapping[str, Any]],
    *,
    baseline_result: Mapping[str, Any] | None = None,
    neutral_tol: float = 1e-6,
    max_workers: int = 1,
) -> tuple[dict[str, Any], list[SkillCardAttribution]]:
    """Measure each active card in deck order. Positive deltas favor keeping the card."""
    _validate_ablation(deck, neutral_tol, max_workers)
    active = deck.active_cards()
    baseline = dict(eval_fn(deck) if baseline_result is None else baseline_result)
    if len(active) <= 1:
        return baseline, []
    _score(baseline)
    chars = len(deck.render_prompt())

    def measure(card: SkillCard) -> SkillCardAttribution:
        ablated = _without_cards(deck, {card.skill_id})
        check = _Comparison(baseline, eval_fn(ablated), neutral_tol)
        return check.attribution(card, chars - len(ablated.render_prompt()))

    if max_workers == 1:
        return baseline, [measure(card) for card in active]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return baseline, list(pool.map(measure, active))


def _check_repeats(repeats: int) -> None:
    if type(repeats) is not int or repeats < 1:
        raise ValueError("confirm_repeats must be a positive integer")


class _DeckChecks:
    """Compare against the current incumbent, sharing draws only within this operation."""

    def __init__(
        self,
        deck: SkillDeck,
        eval_fn: Callable[[SkillDeck], Mapping[str, Any]],
        *,
        baseline_result: Mapping[str, Any] | None,
        neutral_tol: float,
        confirm_repeats: int,
        seeded_eval_fn: _SeededEval | None,
        noise_calibration: NoiseCalibration | None,
        adaptive_confirm: bool,
        noise_z: float,
        seed_cache: _SeedCache | None,
        confirm_seeds: Sequence[int] | None = None,
    ) -> None:
        self.calls = self.escalated = 0
        self.eval_fn = eval_fn
        self.seeded = seeded_eval_fn
        self.calibration = noise_calibration
        self.repeats = confirm_repeats
        self.adaptive = adaptive_confirm
        self.tol = neutral_tol
        self.z = noise_z
        self.threshold = 0.0
        self._cache: dict[tuple[str, ...], dict[int, Mapping[str, Any]]] = {}
        if seeded_eval_fn is None:
            if noise_calibration is not None:
                _check_tolerance(noise_z, "noise_z")
                threshold = noise_z * math.sqrt(2) * noise_calibration.cross_seed_std
                self.calibration = replace(noise_calibration, recommended_tol=max(neutral_tol, threshold))
                self.tol = max(neutral_tol, threshold / math.sqrt(confirm_repeats))
            self.seeds = (0,)
            self._rows(deck)[0] = self._repeated(deck, baseline_result)
            return

        _check_tolerance(noise_z, "noise_z")
        cache = dict(seed_cache or {})
        if confirm_seeds is None:
            seeds = tuple(dict.fromkeys((*cache, *range(max(3, confirm_repeats)))))
        else:
            seeds = tuple(confirm_seeds)
        _check_seeds(seeds)
        self.seeds = seeds[:confirm_repeats]
        if baseline_result is not None:
            cache.setdefault(seeds[0], [baseline_result])
        if noise_calibration is None and (adaptive_confirm or confirm_repeats > 1):
            existing = {s: iter(rows) for s, rows in cache.items()}

            def calibrate(candidate: SkillDeck, seed: int) -> Mapping[str, Any]:
                row = next(existing[seed], None) if seed in existing else None
                if row is not None:
                    return row
                self.calls += 1
                return seeded_eval_fn(candidate, seed)

            calibration, measured = calibrate_eval_noise(
                deck, calibrate, seeds=seeds[:3], min_tol=neutral_tol, z=noise_z
            )
            self.calibration = replace(calibration, eval_calls=self.calls)
            cache.update(measured)
        if self.calibration is not None:
            self.threshold = noise_z * self.calibration.same_seed_se
        self._rows(deck).update({s: _average(rows) for s, rows in cache.items() if rows})
        self._draw(deck, seeds[0])

    def _rows(self, deck: SkillDeck) -> dict[int, Mapping[str, Any]]:
        # IDs identify the fixed cards within this search. Neither the deck nor
        # its metadata needs to be hashable.
        key = tuple(c.skill_id for c in deck.active_cards())
        return self._cache.setdefault(key, {})

    def _repeated(self, deck: SkillDeck, first: Mapping[str, Any] | None = None) -> dict[str, float]:
        self.calls += self.repeats - int(first is not None)
        scores = (
            _score(first if i == 0 and first is not None else self.eval_fn(deck)) for i in range(self.repeats)
        )
        return {"score": mean(scores)}

    def _draw(self, deck: SkillDeck, seed: int) -> Mapping[str, Any]:
        rows = self._rows(deck)
        if seed not in rows:
            assert self.seeded is not None
            rows[seed] = dict(self.seeded(deck, seed))
            _score(rows[seed])
            self.calls += 1
        return rows[seed]

    def screen_parallel(self, candidates: Sequence[SkillDeck], max_workers: int) -> None:
        """Only the independent first draws run concurrently. The coordinator owns the cache."""
        if max_workers > 1 and candidates:
            assert self.seeded is not None
            first = self.seeds[0]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                rows = pool.map(self.seeded, candidates, [first] * len(candidates))
                for candidate, row in zip(candidates, rows):
                    self._rows(candidate)[first] = dict(row)
                    self.calls += 1

    def compare(self, incumbent: SkillDeck, candidate: SkillDeck) -> _Comparison:
        if self.seeded is None:
            # Preserve independent confirmation draws for the original pruning path.
            result = self._repeated(candidate)
            self._rows(candidate)[0] = result
            return _Comparison(self._rows(incumbent)[0], result, self.tol)

        baseline, trial, deltas = [], [], []
        for n, seed in enumerate(self.seeds, start=1):
            if self.adaptive and n == 2 and seed not in self._rows(candidate):
                self.escalated += 1
            baseline.append(self._draw(incumbent, seed))
            trial.append(self._draw(candidate, seed))
            deltas.append(_score(trial[-1]) - _score(baseline[-1]))
            if self.adaptive:
                # Different seeds may also change the card's effect. Only stop
                # early for a clear sign or an interval inside the noise band.
                spread = max(self.threshold, self.z * stdev(deltas)) if n > 1 else self.threshold
                width = spread / math.sqrt(n)
                effect = abs(mean(deltas))
                if effect > width or (n > 1 and effect + width < self.threshold):
                    break
        tol = max(self.tol, self.threshold / math.sqrt(len(deltas)))
        return _Comparison(_average(baseline), _average(trial), tol)

    def scores(self, original: SkillDeck, final: SkillDeck) -> tuple[float, float]:
        # Match the reported scores even if greedy steps used different numbers of seeds.
        before, after = self._rows(original), self._rows(final)
        seeds = [s for s in self.seeds if s in before and s in after]
        return mean(_score(before[s]) for s in seeds), mean(_score(after[s]) for s in seeds)

    def report(self) -> dict[str, Any]:
        return {
            "noise_calibration": self.calibration.to_dict() if self.calibration else None,
            "eval_calls_used": self.calls,
            "escalated_checks": self.escalated,
        }


def prune_skill_deck(
    deck: SkillDeck,
    eval_fn: Callable[[SkillDeck], Mapping[str, Any]],
    *,
    baseline_result: Mapping[str, Any] | None = None,
    neutral_tol: float = 1e-6,
    drop_neutral: bool = True,
    max_workers: int = 1,
    confirm_repeats: int = 1,
    seeded_eval_fn: _SeededEval | None = None,
    noise_calibration: NoiseCalibration | None = None,
    adaptive_confirm: bool = False,
    confirm_seeds: Sequence[int] | None = None,
    noise_z: float = 1.645,
    seed_cache: _SeedCache | None = None,
) -> tuple[SkillDeck, dict[str, Any]]:
    """Verify removals together, then individually if the combined removal loses score.

    By default, attribution uses one draw and verification uses fresh repeats.
    With a seeded evaluator, each comparison uses the same seeds on both sides.
    Adaptive checks stop on a clear difference or a confirmed neutral result.
    Each additional pair narrows the noise tolerance by the square root of the
    draw count, down to ``neutral_tol``. A supplied baseline must be for the first
    seed. Pass a calibration's cache only for the deck it measured. On rejection,
    ``pruned_score`` describes the failed combined trial, if any.
    """
    _check_repeats(confirm_repeats)
    if seeded_eval_fn is None:
        baseline, attributions = ablate_skill_deck(
            deck, eval_fn, baseline_result=baseline_result, neutral_tol=neutral_tol, max_workers=max_workers
        )
    else:
        _validate_ablation(deck, neutral_tol, max_workers)
        baseline = baseline_result
    checks = _DeckChecks(
        deck,
        eval_fn,
        baseline_result=baseline,
        neutral_tol=neutral_tol,
        confirm_repeats=confirm_repeats,
        seeded_eval_fn=seeded_eval_fn,
        noise_calibration=noise_calibration,
        adaptive_confirm=adaptive_confirm,
        noise_z=noise_z,
        seed_cache=seed_cache,
        confirm_seeds=confirm_seeds,
    )
    before = len(deck.render_prompt())
    if seeded_eval_fn is None:
        checks.calls += len(attributions) + int(baseline_result is None)
    else:
        active = deck.active_cards()
        candidates = [_without_cards(deck, {card.skill_id}) for card in active] if len(active) > 1 else []
        checks.screen_parallel(candidates, max_workers)
        attributions = [
            checks.compare(deck, trial).attribution(card, before - len(trial.render_prompt()))
            for card, trial in zip(active, candidates)
        ]
    removable = [
        a
        for a in attributions
        if a.classification == "harmful" or (drop_neutral and a.classification == "neutral")
    ]
    if removable and len(removable) == len(attributions):
        removable.remove(max(removable, key=lambda a: a.marginal_delta))

    candidate = deck
    selected, fallback_used = deck, False
    dropped: list[str] = []
    if removable:
        ids = [a.skill_id for a in removable]
        candidate = _without_cards(deck, set(ids))
        if checks.compare(deck, candidate).allows_removal:
            selected, dropped = candidate, ids
        elif len(removable) > 1:
            for card in sorted(removable, key=lambda a: (a.marginal_delta, -a.char_delta, a.skill_id)):
                if len(selected.active_cards()) <= 1:
                    break
                trial = _without_cards(selected, {card.skill_id})
                if checks.compare(selected, trial).allows_removal:
                    selected = trial
                    dropped.append(card.skill_id)
            if dropped:
                candidate, fallback_used = selected, True
    baseline_score, pruned_score = checks.scores(deck, candidate)
    after = len(selected.render_prompt())
    return selected, {
        **checks.report(),
        "baseline_score": baseline_score,
        "pruned_score": pruned_score,
        "accepted": bool(dropped),
        "fallback_used": fallback_used,
        "confirm_repeats": confirm_repeats,
        "dropped_skill_ids": dropped,
        "kept_skill_ids": [card.skill_id for card in selected.active_cards()],
        "prompt_chars_before": before,
        "prompt_chars_after": after,
        "char_reduction_pct": 100.0 * (before - after) / before,
        "attributions": [a.to_dict() for a in attributions],
    }


def _with_cards(deck: SkillDeck, additions: Sequence[SkillCard]) -> SkillDeck | None:
    """Reactivate archived IDs in place and append new cards, subject to both limits."""
    new = {card.skill_id.strip(): replace(card, active=True) for card in additions}
    cards = [new.pop(card.skill_id.strip(), card) for card in deck.cards]
    candidate = replace(deck, cards=(*cards, *new.values()))
    return candidate if candidate.validate()[0] else None


def reprobe_skill_cards(
    deck: SkillDeck,
    candidate_cards: Sequence[SkillCard],
    eval_fn: Callable[[SkillDeck], Mapping[str, Any]],
    *,
    seeded_eval_fn: _SeededEval | None = None,
    baseline_result: Mapping[str, Any] | None = None,
    noise_calibration: NoiseCalibration | None = None,
    neutral_tol: float = 1e-6,
    confirm_repeats: int = 1,
    adaptive_confirm: bool = False,
    noise_z: float = 1.645,
    probe_pairs: bool = False,
    max_pairs: int = 3,
    seed_cache: _SeedCache | None = None,
) -> tuple[SkillDeck, dict[str, Any]]:
    """Retest inactive or rejected cards after the incumbent changes.

    Seeded comparisons start on seed zero or the first cached seed. Only reuse
    draws from this incumbent. If no single card helps, optionally test pairs
    ranked by the sum of their gains, keeping the best qualifying pair.
    """
    _check_repeats(confirm_repeats)
    _check_tolerance(neutral_tol, "neutral_tol")
    if type(max_pairs) is not int or max_pairs < 0:
        raise ValueError("max_pairs must be a non-negative integer")
    seen = {card.skill_id.strip() for card in deck.active_cards()}
    trials = []
    for card in candidate_cards:
        key = card.skill_id.strip()
        if key not in seen and (trial := _with_cards(deck, [card])) is not None:
            seen.add(key)
            trials.append((card, trial))

    if not trials:
        # Only the reported baseline is needed when nothing fits.
        confirm_repeats, adaptive_confirm = 1, False
    checks = _DeckChecks(
        deck,
        eval_fn,
        baseline_result=baseline_result,
        neutral_tol=neutral_tol,
        confirm_repeats=confirm_repeats,
        seeded_eval_fn=seeded_eval_fn,
        noise_calibration=noise_calibration,
        adaptive_confirm=adaptive_confirm,
        noise_z=noise_z,
        seed_cache=seed_cache,
    )
    singles = [(card, trial, checks.compare(deck, trial)) for card, trial in trials]
    winners = [(card, trial, check) for card, trial, check in singles if check.gain > check.tol]
    selected = deck
    admitted: list[str] = []
    pairs_tested = 0
    fallback = False
    if len(winners) == 1:
        card, selected, _ = winners[0]
        admitted.append(card.skill_id)
    elif winners:
        cards = [card for card, _, _ in winners]
        combined = _with_cards(deck, cards)
        if combined is not None and (check := checks.compare(deck, combined)).gain > check.tol:
            selected = combined
            admitted = [card.skill_id for card in cards]
        else:
            fallback = True
            for card, single, _ in sorted(winners, key=lambda item: -item[2].gain):
                if selected is deck:
                    selected = single
                else:
                    trial = _with_cards(selected, [card])
                    if trial is None or trial == combined:
                        continue
                    check = checks.compare(selected, trial)
                    if check.gain <= check.tol:
                        continue
                    selected = trial
                admitted.append(card.skill_id)
    elif probe_pairs and max_pairs and len(deck.active_cards()) + 2 <= deck.max_cards:
        pairs = (
            (a.gain + b.gain, left, right, trial)
            for (left, _, a), (right, _, b) in combinations(singles, 2)
            if (trial := _with_cards(deck, [left, right])) is not None
        )
        best_gain = 0.0
        for _, left, right, trial in nlargest(max_pairs, pairs, key=lambda item: item[0]):
            pairs_tested += 1
            check = checks.compare(deck, trial)
            if check.gain > max(check.tol, best_gain):
                selected, best_gain = trial, check.gain
                admitted = [left.skill_id, right.skill_id]

    baseline_score, final_score = checks.scores(deck, selected)
    return selected, {
        **checks.report(),
        "admitted_skill_ids": admitted,
        "tested_skill_ids": [card.skill_id for card, _ in trials],
        "pairs_tested": pairs_tested,
        "baseline_score": baseline_score,
        "final_score": final_score,
        "accepted": bool(admitted),
        "fallback_used": fallback,
    }


@dataclass(frozen=True)
class ToolConsolidationCandidate:
    """A contiguous action sequence that could become one reusable tool."""

    sequence: tuple[str, ...]
    occurrences: int
    distinct_items: int
    example_item_ids: tuple[str, ...]
    mean_cost_or_steps: float
    success_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": list(self.sequence),
            "occurrences": self.occurrences,
            "distinct_items": self.distinct_items,
            "example_item_ids": list(self.example_item_ids),
            "mean_cost_or_steps": self.mean_cost_or_steps,
            "success_rate": self.success_rate,
        }


@dataclass
class _SequenceStats:
    count: int = 0
    items: set[str] = field(default_factory=set)
    cost: float = 0.0
    successes: int = 0


def detect_consolidation_candidates(
    traces: Sequence[Mapping[str, Any]],
    *,
    min_occurrences: int = 3,
    min_length: int = 2,
    max_length: int = 4,
    top_k: int = 10,
) -> list[ToolConsolidationCandidate]:
    """Rank recurring sequences by coverage, frequency and length.

    Overlapping matches count separately. Each occurrence contributes its trace's
    cost (or action count) and success flag to the averages.
    """
    if min_length < 1 or max_length < min_length or min_occurrences < 1:
        raise ValueError("Expected 1 <= min_length <= max_length and min_occurrences >= 1")
    if top_k <= 0:
        return []
    stats: dict[tuple[str, ...], _SequenceStats] = defaultdict(_SequenceStats)
    for trace in traces:
        actions = trace["actions"]
        if isinstance(actions, str) or not all(isinstance(action, str) for action in actions):
            raise ValueError("actions must be a sequence of strings")
        actions = tuple(actions)
        cost = float(trace.get("cost", len(actions)))
        success = bool(trace.get("success", True))
        for length in range(min_length, min(max_length, len(actions)) + 1):
            for start in range(len(actions) - length + 1):
                row = stats[actions[start : start + length]]
                row.count += 1
                row.items.add(trace["item_id"])
                row.cost += cost
                row.successes += success

    # Counts and item sets can only grow when shortening a sequence. Any exact
    # match with a longer sequence must also match an immediate extension.
    subsumed = set()
    for seq, row in stats.items():
        if len(seq) > min_length and row.count >= min_occurrences:
            for part in (seq[:-1], seq[1:]):
                if stats[part].count == row.count and stats[part].items == row.items:
                    subsumed.add(part)
    ranked = [
        (seq, row) for seq, row in stats.items() if row.count >= min_occurrences and seq not in subsumed
    ]
    ranked.sort(key=lambda pair: (len(pair[1].items), pair[1].count, len(pair[0])), reverse=True)
    return [
        ToolConsolidationCandidate(
            sequence=seq,
            occurrences=row.count,
            distinct_items=len(row.items),
            example_item_ids=tuple(sorted(row.items)),
            mean_cost_or_steps=row.cost / row.count,
            success_rate=row.successes / row.count,
        )
        for seq, row in ranked[:top_k]
    ]


class SkillEvolutionAdapter:
    """Evolve advice while all computation stays in caller-supplied callbacks.

    eval_fn(deck) returns a numeric score and optionally other CandidateRecord
    fields such as regime_scores or failure_traces. diagnostic_fn(deck) can
    supply cheaper measurements such as a paired delta. Without it, diagnostics
    report deck size without running a full evaluation.
    """

    domain_name = "skill_deck"
    regime_names: tuple[str, ...] = ()

    def __init__(
        self,
        seed_decks: Sequence[SkillDeck],
        eval_fn: Callable[[SkillDeck], dict[str, Any]],
        diagnostic_fn: Callable[[SkillDeck], Any] | None = None,
        role_description: str = "",
        max_cards: int = SkillDeck.max_cards,
        max_chars: int = SkillDeck.max_chars,
    ) -> None:
        self.seed_decks = tuple(seed_decks)
        self.eval_fn = eval_fn
        self.diagnostic_fn = diagnostic_fn
        self.max_cards = max_cards
        self.max_chars = max_chars
        self.domain_system_prompt = (
            "Improve the agent's advisory SkillDeck while keeping the evaluation harness frozen. "
            "A deck is a JSON object with name, role and a cards array. Each card needs a unique "
            "skill_id, title, trigger and guidance. Optional fields are escalation_rule, anti_pattern, "
            "source_traces (an array of trace IDs) and active (a boolean). "
            f"Use at most {max_cards} active cards and {max_chars} rendered characters. "
            f"{role_description}"
        ).strip()
        self.diagnostic_api_docs = (
            "The frozen diagnostic callback measures one proposed SkillDeck."
            if diagnostic_fn is not None
            else "Diagnostics report active card count and rendered character count."
        )

    def _validated(self, deck: SkillDeck) -> SkillDeck:
        # A proposal cannot raise the harness limits by declaring larger limits of its own.
        bounded = replace(
            deck, max_cards=min(deck.max_cards, self.max_cards), max_chars=min(deck.max_chars, self.max_chars)
        )
        ok, error = bounded.validate()
        if not ok:
            raise ValueError(error)
        return deck

    def validate_candidate_code(self, code: str) -> tuple[bool, str]:
        try:
            self._validated(SkillDeck.from_json(code))
        except ValueError as exc:
            return False, str(exc)
        return True, ""

    def extract_candidate_code(self, text: str) -> str:
        return self._validated(extract_skill_deck(text)).to_json(indent=2)

    def seed_candidates(self) -> list[CandidateRecord]:
        records = []
        for i, deck in enumerate(self.seed_decks):
            record = self.evaluate_candidate(deck.to_json(), f"seed_{i}", records, parent_cid=None)
            record.round_idx = 0
            record.hypothesis = deck.name
            records.append(record)
        self.regime_names = tuple(dict.fromkeys(k for rec in records for k in rec.regime_scores))
        return records

    def run_diagnostic(
        self,
        code: str,
        archive: list[CandidateRecord],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[bool, Any, str, str | None, float]:
        start = time.perf_counter()
        try:
            deck = self._validated(SkillDeck.from_json(code))
            result = (
                self.diagnostic_fn(deck)
                if self.diagnostic_fn is not None
                else {"active_cards": len(deck.active_cards()), "rendered_chars": len(deck.render_prompt())}
            )
        except Exception as exc:  # noqa: BLE001 - report callback failures to the diagnostic loop
            return False, None, "", str(exc), time.perf_counter() - start
        elapsed = time.perf_counter() - start
        if elapsed > timeout_s:
            return False, None, "", "Diagnostic exceeded its time budget", elapsed
        return True, result, "", None, elapsed

    def evaluate_candidate(
        self,
        code: str,
        cid: str,
        archive: list[CandidateRecord],
        *,
        parent_cid: str | None = None,
    ) -> CandidateRecord:
        start = time.perf_counter()
        try:
            deck = self._validated(SkillDeck.from_json(code))
            result = dict(self.eval_fn(deck))
            result.setdefault("regime_scores", result.get("regime_means", {}))
            result.setdefault("eval_cpu_s", time.perf_counter() - start)
            result.setdefault("eval_items_used", len(result.get("item_scores") or {}))
            result.update(code=code, cid=cid, round_idx=1, parent_cid=parent_cid)
            record = CandidateRecord.from_dict(result)
            if not record.invalid and (record.score is None or not math.isfinite(record.score)):
                raise ValueError("eval_fn must return a finite score")
            return record
        except Exception as exc:  # noqa: BLE001 - a failed harness call invalidates only this candidate
            return CandidateRecord(
                cid=cid,
                round_idx=1,
                code=code,
                score=None,
                parent_cid=parent_cid,
                invalid=True,
                error=str(exc),
                eval_cpu_s=time.perf_counter() - start,
            )
