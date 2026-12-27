"""Deterministic checks for shared-seed decisions and post-merge card recovery."""

import json
import math
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from random import Random

import pytest

from epistemicevolution import (
    CascadeResult,
    NoiseCalibration,
    PortfolioEvolutionScheduler,
    ProposalContext,
    SkillCard,
    SkillDeck,
    calibrate_eval_noise,
    prune_skill_deck,
    reprobe_skill_cards,
)


def _card(key):
    return SkillCard(key, key.title(), "On review", "Check the evidence.")


CORE, FIRST, SECOND, THIRD = map(_card, ("core", "first", "second", "third"))
BASE = SkillDeck("Review", cards=(CORE,))
CONTEXT = ProposalContext(1, 0, 1, "explore", "", (), {}, (), (), {})


def _unexpected(*args):
    pytest.fail("Unexpected evaluator call")


def _ingest(scheduler, score, **fields):
    proposal = scheduler.ask([CONTEXT], progress=0.5)
    result = CascadeResult.from_dict({"candidate_id": str(proposal.serial), "score": score, **fields})
    scheduler.ingest(proposal.serial, result)


def test_calibration_uses_sample_std_and_weights_seed_means_equally():
    draws = iter((8, 10, 12, 16, 22))
    noise, cache = calibrate_eval_noise(
        BASE, lambda _, s: {"score": next(draws), "seed": s}, seeds=(9, 5, 7), repeat_same_seed=3, z=2
    )
    assert isinstance(noise, NoiseCalibration)
    assert cache[9] == [{"score": x, "seed": 9} for x in (8, 10, 12)]
    assert cache[5] == [{"score": 16, "seed": 5}]
    assert cache[7] == [{"score": 22, "seed": 7}]
    assert noise.to_dict() == pytest.approx(
        {
            "same_seed_std": 2,
            "cross_seed_std": 6,
            "same_seed_se": math.sqrt(8),
            "recommended_tol": 2 * math.sqrt(8),
            "paired_variance_ratio": 3,
            "eval_calls": 5,
        }
    )
    with pytest.raises(FrozenInstanceError):
        noise.eval_calls = 99
    exact, _ = calibrate_eval_noise(BASE, lambda _, s: {"score": s}, min_tol=0.1)
    assert exact.recommended_tol == 0.1
    assert exact.paired_variance_ratio == 1e12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seeds": ()},
        {"seeds": (1, 1)},
        {"repeat_same_seed": 1},
        {"repeat_same_seed": True},
        {"z": math.inf},
        {"min_tol": -1},
    ],
)
def test_invalid_calibration_never_spends_calls(kwargs):
    with pytest.raises(ValueError):
        calibrate_eval_noise(BASE, _unexpected, **kwargs)


def test_legacy_pruning_allows_list_inputs_and_counts_only_new_calls():
    deck = replace(BASE, cards=[CORE, FIRST])
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        return {"score": 3 * (CORE in candidate.cards) - (FIRST in candidate.cards)}

    selected, report = prune_skill_deck(deck, evaluate, baseline_result={"score": 2}, confirm_repeats=3)
    assert selected == BASE and report["noise_calibration"] is None
    assert report["eval_calls_used"] == len(calls) == 7 and report["escalated_checks"] == 0


def test_unpaired_noise_uses_cross_seed_spread_and_custom_cached_seeds_keep_their_order():
    def seeded(deck, seed):
        return {"score": 10 * seed + (FIRST in deck.cards)}

    noise, cache = calibrate_eval_noise(BASE, seeded, seeds=(9, 3, 7))
    selected, report = reprobe_skill_cards(
        BASE,
        [FIRST],
        lambda d: seeded(d, 9),
        noise_calibration=noise,
        noise_z=1,
    )
    assert selected is BASE
    assert report["noise_calibration"]["recommended_tol"] == pytest.approx(
        math.sqrt(2) * noise.cross_seed_std
    )
    selected, report = reprobe_skill_cards(
        BASE,
        [FIRST],
        _unexpected,
        seeded_eval_fn=seeded,
        noise_calibration=noise,
        seed_cache=cache,
        adaptive_confirm=True,
        confirm_repeats=3,
    )
    assert selected.cards == (CORE, FIRST)
    assert report["baseline_score"] == 90 and report["final_score"] == 91
    assert report["eval_calls_used"] == 1


def test_confirmed_neutrality_stops_early_and_tolerance_is_strict():
    noise = NoiseCalibration(1 / math.sqrt(2), 5, 1, 1, 5 * math.sqrt(2), 4)
    _, report = reprobe_skill_cards(
        BASE,
        [FIRST],
        _unexpected,
        seeded_eval_fn=lambda d, s: {"score": 10 * s + 0.1 * (FIRST in d.cards)},
        noise_calibration=noise,
        noise_z=1,
        confirm_repeats=5,
        adaptive_confirm=True,
    )
    assert not report["accepted"] and report["escalated_checks"] == 1
    assert report["eval_calls_used"] == 4
    _, report = reprobe_skill_cards(
        BASE,
        [FIRST],
        lambda d: {"score": 0.25 * (FIRST in d.cards)},
        neutral_tol=0.25,
    )
    assert not report["accepted"]


def test_nonfinite_draws_fail_in_calibration_and_confirmation():
    with pytest.raises(ValueError, match="finite"):
        calibrate_eval_noise(BASE, lambda *_: {"score": math.inf})
    with pytest.raises(ValueError, match="finite"):
        reprobe_skill_cards(
            BASE,
            [FIRST],
            _unexpected,
            confirm_repeats=2,
            seeded_eval_fn=lambda d, s: {"score": math.nan if FIRST in d.cards and s else 1},
        )


def test_shared_baseline_cancels_seed_shifts_and_only_close_calls_escalate():
    deck = replace(BASE, cards=(CORE, FIRST, SECOND))
    calls = Counter()

    def seeded(candidate, seed):
        cards = candidate.active_cards()
        calls[cards, seed] += 1
        score = 100 * seed + 5 * (CORE in cards) - 3 * (FIRST in cards)
        if SECOND not in cards:
            # The first two confirmations disagree, requiring the full budget.
            score += {7: 0.1, 9: -1, 2: 1, 8: -1, 5: -1}[seed]
        if candidate == deck and seed == 7:
            score += -0.1 if calls[cards, seed] == 1 else 0.1
        return {"score": score, "regimes": {"all": score}}

    selected, report = prune_skill_deck(
        deck,
        _unexpected,
        seeded_eval_fn=seeded,
        adaptive_confirm=True,
        confirm_seeds=(7, 9, 2, 8, 5, 0),
        confirm_repeats=5,
        max_workers=2,
    )
    assert selected.cards == (CORE, SECOND)
    assert report["accepted"] and report["dropped_skill_ids"] == ["first"]
    assert report["baseline_score"] == 702 and report["pruned_score"] == 705
    assert report["escalated_checks"] == 1
    assert report["noise_calibration"]["same_seed_se"] == pytest.approx(0.2)
    assert report["eval_calls_used"] == sum(calls.values()) == 13
    assert calls[deck.cards, 7] == 2
    assert calls[(CORE, SECOND), 7] == 1
    assert all(calls[deck.cards, s] == calls[(CORE, FIRST), s] == 1 for s in (9, 2, 8, 5))
    assert not any(s == 0 for _, s in calls)
    last = report["attributions"][-1]
    assert last["classification"] == "beneficial"
    assert last["marginal_delta"] == pytest.approx(0.38)
    assert last["slice_deltas"]["all"] == pytest.approx(0.38)


def test_external_cache_reuse_fixed_pairing_and_no_spurious_escalations():
    deck = replace(BASE, cards=(CORE, FIRST))
    calls = []

    def seeded(candidate, seed):
        calls.append((candidate, seed))
        return {"score": 100 * seed + 3 * (CORE in candidate.cards) - (FIRST in candidate.cards)}

    noise, cache = calibrate_eval_noise(deck, seeded)
    selected, report = prune_skill_deck(
        deck,
        _unexpected,
        seeded_eval_fn=seeded,
        noise_calibration=noise,
        seed_cache=cache,
        confirm_repeats=3,
    )
    assert selected == BASE and report["escalated_checks"] == 0
    assert report["eval_calls_used"] == 6
    assert report["baseline_score"] == 102 and report["pruned_score"] == 103
    assert calls.count((deck, 0)) == 2 and len(calls) == noise.eval_calls + 6
    calls.clear()
    selected, report = reprobe_skill_cards(
        deck,
        [SECOND],
        _unexpected,
        seeded_eval_fn=seeded,
        noise_calibration=noise,
        seed_cache=cache,
        confirm_repeats=5,
        adaptive_confirm=True,
    )
    assert selected is deck and report["escalated_checks"] == 1
    assert [s for candidate, s in calls if candidate == deck] == [3, 4]
    assert report["eval_calls_used"] == len(calls) == 7
    assert report["noise_calibration"] == noise.to_dict()
    assert list(cache) == [0, 1, 2]


def test_seeded_reprobe_reuses_first_baseline_and_rejects_a_first_seed_mirage():
    calls = []

    def seeded(candidate, seed):
        calls.append((candidate, seed))
        if candidate == BASE:
            return {"score": 0.2 if seed == 0 else 100 * seed}
        return {"score": 0.2 if seed == 0 else 100 * seed - 1}

    selected, report = reprobe_skill_cards(
        BASE,
        [FIRST],
        _unexpected,
        seeded_eval_fn=seeded,
        baseline_result={"score": 0},
        confirm_repeats=3,
        adaptive_confirm=True,
    )
    assert selected is BASE and not report["accepted"]
    assert report["escalated_checks"] == 1 and report["eval_calls_used"] == len(calls) == 6
    assert calls.count((BASE, 0)) == 1


def test_reprobe_skips_active_ids_reactivates_archived_card_and_repeats_unseeded():
    inactive = replace(FIRST, active=False)
    deck = replace(BASE, cards=(inactive, CORE))
    calls = []

    def score(candidate):
        calls.append(candidate)
        assert candidate.validate()[0]
        return {"score": 5 + (FIRST in candidate.active_cards())}

    selected, report = reprobe_skill_cards(
        deck,
        [CORE, inactive, FIRST, SECOND],
        score,
        baseline_result={"score": 5},
        confirm_repeats=3,
    )
    assert selected.cards == (FIRST, CORE)
    assert report["tested_skill_ids"] == ["first", "second"]
    assert report["admitted_skill_ids"] == ["first"] and report["accepted"]
    assert report["noise_calibration"] is None
    assert report["baseline_score"] == 5 and report["final_score"] == 6
    assert report["eval_calls_used"] == len(calls) == 8
    assert calls.count(deck) == 2


@pytest.mark.parametrize("paired", [False, True])
def test_reprobe_rechecks_combination_then_uses_last_accepted_incumbent(paired):
    def score(candidate, seed=0):
        cards = candidate.active_cards()
        value = 3 * (FIRST in cards) + 2 * (SECOND in cards) + (THIRD in cards)
        if FIRST in cards and SECOND in cards:
            value -= 7
        return {"score": 100 * seed + value}

    selected, report = reprobe_skill_cards(
        BASE,
        [THIRD, SECOND, FIRST],
        score,
        seeded_eval_fn=score if paired else None,
        confirm_repeats=3,
    )
    assert selected.cards == (CORE, FIRST, THIRD)
    assert report["fallback_used"] and report["admitted_skill_ids"] == ["first", "third"]
    assert report["final_score"] - report["baseline_score"] == 4
    combined, report = reprobe_skill_cards(BASE, [FIRST, THIRD], score, probe_pairs=True)
    assert combined == selected and not report["fallback_used"] and not report["pairs_tested"]


def test_reprobe_ranks_borderline_pairs_and_enforces_pair_limit():
    def score(candidate):
        cards = candidate.active_cards()
        value = -3 * (THIRD in cards) - 0.1 * (SECOND in cards)
        return {"score": value + 2 * (FIRST in cards and SECOND in cards)}

    for limit in (0, 1):
        selected, report = reprobe_skill_cards(
            BASE,
            [THIRD, FIRST, SECOND],
            score,
            probe_pairs=True,
            max_pairs=limit,
        )
        assert report["pairs_tested"] == limit and report["eval_calls_used"] == 4 + limit
        assert report["accepted"] == bool(limit)
        assert selected.cards == ((CORE, FIRST, SECOND) if limit else (CORE,))


@pytest.mark.parametrize("by_chars", [False, True])
def test_card_and_character_limits_apply_before_scoring_singles_groups_and_pairs(by_chars):
    size = len(replace(BASE, cards=(CORE, SECOND)).render_prompt())
    bounded = replace(BASE, max_chars=size) if by_chars else replace(BASE, max_cards=2)

    def evaluate(candidate):
        assert candidate.validate()[0] and len(candidate.active_cards()) <= 2
        return {"score": (FIRST in candidate.cards) + 2 * (SECOND in candidate.cards)}

    selected, report = reprobe_skill_cards(bounded, [FIRST, SECOND], evaluate)
    assert selected.cards == (CORE, SECOND) and report["fallback_used"]
    _, report = reprobe_skill_cards(bounded, [FIRST, SECOND], lambda _: {"score": 0}, probe_pairs=True)
    assert report["tested_skill_ids"] == ["first", "second"] and report["pairs_tested"] == 0
    _, report = reprobe_skill_cards(
        selected,
        [FIRST],
        _unexpected,
        seeded_eval_fn=_unexpected,
        baseline_result={"score": 2},
        confirm_repeats=5,
        adaptive_confirm=True,
    )
    assert report["tested_skill_ids"] == [] and report["eval_calls_used"] == 0


def test_milestones_require_full_scores_and_survive_resume_without_replaying_ideas():
    scheduler = PortfolioEvolutionScheduler(1, 4, milestone_margin=0.5)
    _ingest(scheduler, 5)
    for name in ("one", "two", "three"):
        scheduler.record_rejection(name, "Consider later", 4.5, payload_ref=name)
    for flag in ("invalid", "exited_early", "accepted_early"):
        _ingest(scheduler, 100, **{flag: True})
    _ingest(scheduler, 5.5)
    assert scheduler.best == 5.5 and scheduler.milestone_score == 5
    assert scheduler.milestone_count == 1 and not scheduler.pop_reprobe_candidates()
    _ingest(scheduler, 5.75)
    assert scheduler.milestone_count == 2 and scheduler.milestone_score == 5.75
    scheduler.record_rejection("four", "New", 5.5)
    assert not scheduler.pop_reprobe_candidates(0)
    first = scheduler.pop_reprobe_candidates()
    assert [item["idea_id"] for item in first] == ["one", "two"]
    assert all(item["incumbent_score_at_rejection"] == 5 for item in first)
    state = scheduler.to_state_dict()
    resumed = PortfolioEvolutionScheduler(2, 5)
    resumed.load_state_dict(json.loads(json.dumps(state, allow_nan=False)))
    assert resumed.to_state_dict() == state
    assert [item["payload_ref"] for item in resumed.pop_reprobe_candidates()] == ["three"]
    assert not resumed.pop_reprobe_candidates() and not resumed.record_milestone(5.75)
    assert resumed.record_milestone(7)
    assert len(resumed.pop_reprobe_candidates(10)) == 4
    assert scheduler.to_state_dict() == state
    resumed.load_state_dict({"best": 6.0})
    assert not resumed.rejected_ideas and resumed.milestone_count == 0 and resumed.milestone_score == 6


def test_rejection_history_is_bounded_and_deduplicated():
    scheduler = PortfolioEvolutionScheduler(1, 4)
    for i in range(35):
        scheduler.record_rejection(str(i), "first", -1)
    scheduler.record_rejection("3", "updated", -2)
    assert len(scheduler.rejected_ideas) == scheduler.rejected_ideas.maxlen == 32
    assert scheduler.rejected_ideas[0]["idea_id"] == "4"
    assert scheduler.rejected_ideas[-1]["summary"] == "updated"
    scheduler.record_milestone(1)
    assert len(scheduler.pop_reprobe_candidates(35)) == 32
    assert scheduler.pop_reprobe_candidates() == []


def test_late_rejection_can_be_retried_once_on_an_already_improved_incumbent():
    scheduler = PortfolioEvolutionScheduler(1, 4)
    scheduler.record_milestone(4)
    for expected in (1, 0):
        scheduler.record_rejection("late", "Late result", 1, incumbent_score_at_rejection=3)
        assert len(scheduler.pop_reprobe_candidates()) == expected


EFFECTS = {"harmful": -1.5, "borderline": 0.7, "neutral": 0.0, "beneficial": 2.0}
NOISY_DECK = SkillDeck("Noisy review", cards=tuple(map(_card, EFFECTS)))


def _noise_trial(trial, paired):
    # Both methods see the same streams. Unseeded calls draw a fresh offset each
    # time. A shared seed repeats only the offset, never the independent noise.
    offsets, residuals = Random(2 * trial), Random(2 * trial + 1)
    by_seed = {}
    calls = 0

    def evaluate(candidate, seed=None):
        nonlocal calls
        if seed is None:
            seed = calls
        if seed not in by_seed:
            by_seed[seed] = offsets.gauss(0, 2.0)
        calls += 1
        value = sum(EFFECTS[c.skill_id] for c in candidate.active_cards())
        return {"score": value + by_seed[seed] + residuals.gauss(0, 0.20)}

    _, report = prune_skill_deck(
        NOISY_DECK,
        evaluate,
        confirm_repeats=5,
        seeded_eval_fn=evaluate if paired else None,
        adaptive_confirm=paired,
    )
    assert calls == report["eval_calls_used"]
    kept = set(report["kept_skill_ids"])
    classifications = {row["skill_id"]: row["classification"] for row in report["attributions"]}
    return Counter(
        calls=calls,
        false_drops=len({"borderline", "beneficial"} - kept),
        false_keeps=int("harmful" in kept),
        detected=int("borderline" in kept and classifications["borderline"] == "beneficial"),
    )


def run_noise_reprobe_benchmark():
    """Compare 200 matched trials. Each has three nonneutral keep/drop decisions."""
    trials = 200
    results = {}
    print("Method                 Evaluator calls   Wrong drops   Wrong keeps   Error rate   +0.7 detected")
    for paired, label, key in (
        (False, "Fixed five repeats", "fixed"),
        (True, "Adaptive shared seeds", "paired_adaptive"),
    ):
        counts = Counter()
        for trial in range(trials):
            counts.update(_noise_trial(trial, paired))
        drops, keeps = counts["false_drops"], counts["false_keeps"]
        rate = (drops + keeps) / (3 * trials)
        power = counts["detected"] / trials
        results[f"calls_{key}"] = counts["calls"]
        results[f"mirage_rate_{key}"] = rate
        results[f"power_{key}"] = power
        results[f"false_drops_{key}"] = drops
        results[f"false_keeps_{key}"] = keeps
        print(
            f"{label:<22} {counts['calls']:>15,} {drops:>10}/400 {keeps:>9}/200 {rate:>11.2%} {power:>15.2%}"
        )
    reduction = 100 * (1 - results["calls_paired_adaptive"] / results["calls_fixed"])
    results["call_reduction_pct"] = reduction
    print(f"Evaluator calls fell by {reduction:.2f}% including calibration.")
    return results


def test_noise_benchmark():
    results = run_noise_reprobe_benchmark()
    assert results["call_reduction_pct"] >= 25
    for metric in ("mirage_rate", "false_drops", "false_keeps"):
        assert results[f"{metric}_paired_adaptive"] <= results[f"{metric}_fixed"]
    assert results["power_paired_adaptive"] > results["power_fixed"]


def _stack_shift(kind, strength):
    scheduler = PortfolioEvolutionScheduler(1, 4)
    merged = replace(BASE, cards=(CORE, THIRD))
    candidates = [FIRST, SECOND] if kind == "pair" else [FIRST]

    def evaluate(candidate):
        cards = candidate.active_cards()
        active = sum(card in cards for card in candidates)
        score = 10 - 0.25 * active
        if THIRD in cards:
            score += 2
            if kind == "single" and active:
                score += 0.25 + strength
            elif kind == "pair" and active == 2:
                score += 0.5 + strength
            elif kind == "decoy":
                score -= strength * active
        return {"score": score}

    original = evaluate(BASE)
    _ingest(scheduler, original["score"])
    _, old = reprobe_skill_cards(BASE, candidates, evaluate, baseline_result=original, probe_pairs=True)
    assert not old["accepted"]
    for card in candidates:
        rejected = evaluate(replace(BASE, cards=(*BASE.cards, card)))
        scheduler.record_rejection(card.skill_id, card.title, rejected["score"], payload_ref=card.skill_id)
    assert not scheduler.pop_reprobe_candidates()
    current = evaluate(merged)
    _ingest(scheduler, current["score"])
    by_id = {card.skill_id: card for card in candidates}
    to_retry = [by_id[row["payload_ref"]] for row in scheduler.pop_reprobe_candidates()]
    assert to_retry == candidates and not scheduler.pop_reprobe_candidates()
    selected, report = reprobe_skill_cards(
        merged,
        to_retry,
        evaluate,
        baseline_result=current,
        probe_pairs=True,
    )
    assert report["pairs_tested"] == int(kind == "pair")
    assert evaluate(selected)["score"] == report["final_score"]
    if report["accepted"]:
        assert report["admitted_skill_ids"] == [card.skill_id for card in candidates]
    return report["accepted"]


def run_stack_shift_benchmark():
    """Test six newly helpful cards, two jointly helpful pairs and four harmful decoys."""
    wins = sum(_stack_shift("single", x) for x in (0.1, 0.25, 0.5, 0.75, 1.0, 2.0))
    pairs = sum(_stack_shift("pair", x) for x in (0.2, 1.5))
    false_admissions = sum(_stack_shift("decoy", x) for x in (0.1, 0.5, 1.0, 2.0))
    print(
        f"Recovered {wins}/6 single cards and {pairs}/2 pairs. Admitted {false_admissions}/4 harmful cards."
    )
    return {"recovered": wins + pairs, "false_admissions": false_admissions}


def test_stack_shift_benchmark():
    assert run_stack_shift_benchmark() == {"recovered": 8, "false_admissions": 0}
