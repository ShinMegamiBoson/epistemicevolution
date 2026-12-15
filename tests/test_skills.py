"""Advisory skill evolution, text features and trace consolidation."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest
import speceval.skills
import specevolve.skills

import epistemicevolution.skills
from epistemicevolution import (
    AST_FEATURE_NAMES,
    TEXT_FEATURE_NAMES,
    AstClusterArchive,
    EpistemicConfig,
    EpistemicEvolution,
    FixedCascadePolicy,
    PortfolioEvolutionScheduler,
    Probe,
    ProbeOutput,
    SkillCard,
    SkillCardAttribution,
    SkillDeck,
    SkillEvolutionAdapter,
    SpecEval,
    ThresholdSpec,
    ablate_skill_deck,
    artifact_structural_features,
    ast_structural_features,
    build_fallback_speceval,
    detect_consolidation_candidates,
    extract_skill_deck,
    prune_skill_deck,
    text_structural_features,
    try_parse_skill_deck,
)

UNITS = SkillCard("units", "Compare units", "Values differ", "Check the scale.")
SOURCE = SkillCard(
    "source",
    "Check the source",
    "An estimate is missing",
    "Read the original.",
    "Escalate if the record is incomplete.",
    "Avoid inferring zero from missing data.",
    ("t1", "t2"),
)
OFF = SkillCard("off", "Unused", "", "", active=False)
DECK = SkillDeck("Checks", "Data analyst", (UNITS, SOURCE, OFF), notes="Résumé")


def _reply(deck: SkillDeck) -> str:
    return f"```json\n{deck.to_json()}\n```"


def test_parallel_ablation_preserves_order_metadata_and_shared_slices():
    extra = (replace(UNITS, skill_id="low"), replace(SOURCE, skill_id="high"))
    deck = replace(DECK, cards=(*DECK.cards, *extra))
    baseline = {"score": 10, "regimes": {"a": 8, "b": 4, "before": 1}, "cost": 3}
    scores = {"units": 7, "source": 12, "low": 9.75, "high": 10.25}
    started = Barrier(4, timeout=30)

    def evaluate(candidate):
        assert candidate.validate() == (True, "")
        (missing,) = set(scores) - {c.skill_id for c in candidate.active_cards()}
        assert candidate == replace(deck, cards=tuple(c for c in deck.cards if c.skill_id != missing))
        started.wait()
        return {"score": scores[missing], "regimes": {}, "slice_scores": {"a": 5, "b": 6, "after": 0}}

    result, attrs = ablate_skill_deck(
        deck, evaluate, baseline_result=baseline, neutral_tol=0.25, max_workers=4
    )
    assert result == baseline
    assert [a.skill_id for a in attrs] == list(scores)
    assert [a.classification for a in attrs] == ["beneficial", "harmful", "neutral", "neutral"]
    assert [a.marginal_delta for a in attrs] == [3, -2, 0.25, -0.25]
    without_units = replace(deck, cards=deck.cards[1:])
    assert attrs[0] == SkillCardAttribution(
        "units",
        UNITS.title,
        10,
        7,
        3,
        {"a": 3, "b": -2},
        len(deck.render_prompt()) - len(without_units.render_prompt()),
        "beneficial",
    )
    assert json.loads(json.dumps(attrs[0].to_dict())) == vars(attrs[0])


@pytest.mark.parametrize("cards", [(OFF,), (UNITS, OFF)])
def test_short_decks_only_need_the_baseline(cards):
    deck = replace(DECK, cards=cards)
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        return {"score": 5}

    baseline, attrs = ablate_skill_deck(deck, evaluate)
    assert attrs == [] and baseline == {"score": 5}
    selected, report = prune_skill_deck(deck, evaluate, baseline_result=baseline)
    assert calls == [deck] and selected is deck
    assert not report["accepted"] and not report["dropped_skill_ids"]
    assert report["char_reduction_pct"] == 0


@pytest.mark.parametrize("drop_neutral", [True, False])
def test_prune_rechecks_even_one_removal_and_preserves_inactive_cards(drop_neutral):
    redundant = replace(UNITS, skill_id="duplicate")
    deck = replace(DECK, cards=(*DECK.cards, redundant))
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        return {"score": 10 * (UNITS in candidate.cards) - 2 * (SOURCE in candidate.cards)}

    selected, report = prune_skill_deck(deck, evaluate, drop_neutral=drop_neutral)
    expected = replace(deck, cards=(UNITS, OFF) if drop_neutral else (UNITS, OFF, redundant))
    assert len(calls) == 5 and calls[0] is deck and calls[-1] == selected == expected
    assert report["accepted"] and report["baseline_score"] == 8 and report["pruned_score"] == 10
    assert not report["fallback_used"] and report["confirm_repeats"] == 1
    assert report["dropped_skill_ids"] == (["source", "duplicate"] if drop_neutral else ["source"])
    assert report["kept_skill_ids"] == (["units"] if drop_neutral else ["units", "duplicate"])
    before, after = len(deck.render_prompt()), len(expected.render_prompt())
    assert (report["prompt_chars_before"], report["prompt_chars_after"]) == (before, after)
    assert report["char_reduction_pct"] == pytest.approx(100 * (1 - after / before))
    assert [row["classification"] for row in report["attributions"]] == ["beneficial", "harmful", "neutral"]


def test_prune_keeps_one_duplicate_when_removing_both_loses_score():
    d1, d2 = (replace(SOURCE, skill_id=key) for key in ("d1", "d2"))
    deck = replace(DECK, cards=(UNITS, d2, OFF, d1))
    calls = []

    def evaluate(candidate):
        cards = candidate.active_cards()
        calls.append(cards)
        return {"score": 5 * (UNITS in cards) + 3 * (d1 in cards or d2 in cards)}

    selected, report = prune_skill_deck(deck, evaluate)
    assert [row["marginal_delta"] for row in report["attributions"]] == [5, 0, 0]
    assert len(calls) == 7 and calls[-3:] == [(UNITS,), (UNITS, d2), (UNITS,)]
    assert selected.cards == (UNITS, d2, OFF)
    assert report["accepted"] and report["fallback_used"]
    assert report["baseline_score"] == report["pruned_score"] == 8
    assert report["dropped_skill_ids"] == ["d1"] and report["kept_skill_ids"] == ["units", "d2"]
    assert report["prompt_chars_after"] == len(selected.render_prompt()) < report["prompt_chars_before"]


def test_prune_fallback_verifies_harmful_card_first_then_longer_duplicate():
    d1 = replace(SOURCE, skill_id="d1")
    d2 = replace(d1, skill_id="d2", guidance="Read the original source document.")
    harmful = replace(UNITS, skill_id="bad")
    deck = replace(DECK, cards=(UNITS, d1, d2, harmful))
    calls = []

    def evaluate(candidate):
        cards = candidate.active_cards()
        calls.append(cards)
        score = 5 * (UNITS in cards) + 3 * (d1 in cards or d2 in cards) - 2 * (harmful in cards)
        return {"score": score}

    selected, report = prune_skill_deck(deck, evaluate, confirm_repeats=3)
    # One baseline and four single-card measurements, two more baselines, then four verified trials.
    assert len(calls) == 19
    assert calls[-12:] == [(UNITS,)] * 3 + [(UNITS, d1, d2)] * 3 + [(UNITS, d1)] * 3 + [(UNITS,)] * 3
    assert selected.cards == (UNITS, d1)
    assert report["accepted"] and report["fallback_used"]
    assert report["baseline_score"] == 6 and report["pruned_score"] == 8
    assert sorted(report["dropped_skill_ids"]) == ["bad", "d2"]


@pytest.mark.parametrize(
    ("rechecks", "dropped", "score"),
    [((7, 7), [], 5), ((7, 8), ["extra"], 8), ((10, 9), ["source"], 10)],
)
def test_prune_fallback_checks_each_removal_against_last_accepted_score(rechecks, dropped, score):
    deck = replace(DECK, cards=(*DECK.cards, replace(UNITS, skill_id="extra")))
    # Removing source and extra scores 9 and 8 separately, but only 5 together.
    draws = iter([5, 9, 8, 5, *rechecks])
    selected, report = prune_skill_deck(deck, lambda _: {"score": next(draws)}, baseline_result={"score": 8})
    assert selected.cards == tuple(card for card in deck.cards if card.skill_id not in dropped)
    assert report["dropped_skill_ids"] == dropped and report["pruned_score"] == score
    assert report["accepted"] == report["fallback_used"] == bool(dropped)


@pytest.mark.parametrize(("verification", "accepted"), [((13, 7, 7), False), ((9, 12, 12), True)])
def test_prune_compares_average_scores_and_reuses_first_baseline(verification, accepted):
    pruned = replace(DECK, cards=(UNITS, OFF))
    baseline_draws = iter([11, 11])
    pruned_draws = iter([12, *verification])  # First draw is the single-card measurement.
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        if candidate == DECK:
            return {"score": next(baseline_draws)}
        return {"score": next(pruned_draws) if candidate == pruned else 5}

    selected, report = prune_skill_deck(DECK, evaluate, baseline_result={"score": 8}, confirm_repeats=3)
    assert len(calls) == 7 and calls.count(DECK) == 2 and calls.count(pruned) == 4
    assert report["confirm_repeats"] == 3 and not report["fallback_used"]
    assert report["baseline_score"] == 10 and report["pruned_score"] == sum(verification) / 3
    assert report["accepted"] is accepted
    assert selected == (pruned if accepted else DECK)
    assert report["dropped_skill_ids"] == (["source"] if accepted else [])


@pytest.mark.parametrize("repeats", [0, -1])
def test_prune_rejects_invalid_repeats_before_evaluating(repeats):
    with pytest.raises(ValueError, match="confirm_repeats"):
        prune_skill_deck(DECK, lambda _: pytest.fail("Unexpected evaluation"), confirm_repeats=repeats)


@pytest.mark.parametrize("scores", [(5, 10, math.inf), (5, 10, 8, 10, math.nan)])
def test_prune_rejects_nonfinite_baseline_and_candidate_repeats(scores):
    draws = iter(scores)
    with pytest.raises(ValueError, match="finite"):
        prune_skill_deck(
            DECK, lambda _: {"score": next(draws)}, baseline_result={"score": 8}, confirm_repeats=2
        )


def test_prune_keeps_strongest_card_and_checks_tolerance_again_on_replay():
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        return {"score": [12, 11, 9.75][len(calls) - 1]}

    selected, report = prune_skill_deck(DECK, evaluate, baseline_result={"score": 10}, neutral_tol=0.25)
    assert selected.cards == (SOURCE, OFF)
    assert calls == [selected, replace(DECK, cards=(UNITS, OFF)), selected]
    assert report["accepted"] and report["pruned_score"] == 9.75


def test_prune_skips_verification_when_cards_only_work_together():
    calls = []

    def evaluate(deck):
        calls.append(deck)
        return {"score": 8 if UNITS in deck.cards and SOURCE in deck.cards else 0}

    selected, report = prune_skill_deck(DECK, evaluate)
    assert len(calls) == 3
    assert selected is DECK and not report["accepted"] and not report["fallback_used"]
    assert report["dropped_skill_ids"] == []
    assert report["baseline_score"] == report["pruned_score"] == 8


def test_ablation_rejects_invalid_inputs_before_spending_evaluations():
    def unexpected(deck):
        pytest.fail(f"Unexpected evaluation of {deck.name}")

    with pytest.raises(ValueError, match="neutral_tol"):
        ablate_skill_deck(DECK, unexpected, neutral_tol=-1)
    with pytest.raises(ValueError, match="max_workers"):
        ablate_skill_deck(DECK, unexpected, max_workers=0)
    with pytest.raises(ValueError, match="Duplicate"):
        ablate_skill_deck(replace(DECK, cards=(UNITS, UNITS)), unexpected)
    with pytest.raises(ValueError, match="finite"):
        prune_skill_deck(DECK, unexpected, baseline_result={"score": float("nan")})


def test_round_trip_render_extract_and_alias():
    assert epistemicevolution.skills is specevolve.skills is speceval.skills
    assert epistemicevolution.skills.SkillDeck is specevolve.SkillDeck is speceval.SkillDeck is SkillDeck
    for package in (epistemicevolution, specevolve, speceval):
        assert package.SkillCardAttribution is epistemicevolution.skills.SkillCardAttribution
        assert package.ablate_skill_deck is epistemicevolution.skills.ablate_skill_deck
        assert package.prune_skill_deck is epistemicevolution.skills.prune_skill_deck
        assert package.render_measured_lineage is epistemicevolution.evolve.render_measured_lineage
    assert SkillCard.from_dict(SOURCE.to_dict()) == SOURCE
    assert SkillDeck.from_dict(DECK.to_dict()) == DECK
    assert SkillDeck.from_json(DECK.to_json(indent=None)) == DECK
    assert json.loads(DECK.to_json()) == DECK.to_dict()
    assert extract_skill_deck(DECK.to_json()) == DECK
    assert extract_skill_deck("Here it is.\n" + _reply(DECK)) == DECK
    assert try_parse_skill_deck(" \n" + DECK.to_json()) == DECK
    assert try_parse_skill_deck(_reply(DECK)) is None
    assert DECK.active_cards() == (UNITS, SOURCE)
    assert DECK.validate() == (True, "")
    assert DECK.render_prompt("## Advice") == (
        "## Advice\n\n### Compare units (units)\nWhen: Values differ\nVerify: Check the scale.\n\n"
        "### Check the source (source)\nWhen: An estimate is missing\nVerify: Read the original.\n"
        "Before dismissing / Escalate: Escalate if the record is incomplete.\n"
        "Avoid false positives: Avoid inferring zero from missing data."
    )
    next_deck = replace(
        DECK, cards=(replace(UNITS, guidance="Convert first."), replace(SOURCE, skill_id="new"))
    )
    assert next_deck.diff_summary(DECK) == "+new -off -source ~units"
    assert DECK.diff_summary(DECK) == ""


@pytest.mark.parametrize(
    ("deck", "error"),
    [
        (replace(DECK, name=" "), "name"),
        (replace(DECK, cards=(OFF,)), "active"),
        (replace(DECK, cards=(UNITS, replace(OFF, skill_id="units"))), "Duplicate"),
        (replace(DECK, cards=(UNITS, replace(OFF, skill_id=" "))), "skill_id"),
        (replace(DECK, cards=(replace(UNITS, title="\t"),)), "title"),
        (replace(DECK, cards=(replace(UNITS, trigger=""),)), "trigger"),
        (replace(DECK, cards=(replace(UNITS, guidance="  "),)), "guidance"),
        (replace(DECK, max_cards=1), "max_cards"),
        (replace(DECK, max_chars=len(DECK.render_prompt()) - 1), "max_chars"),
    ],
)
def test_validation(deck, error):
    ok, message = deck.validate()
    assert not ok and error in message
    assert replace(DECK, max_cards=2, max_chars=len(DECK.render_prompt())).validate()[0]


@pytest.mark.parametrize(
    "bad",
    [
        "not JSON",
        "{}",
        '[{"cards": []}]',
        '{"cards": null}',
        '{"cards": [42]}',
        '{"cards": [{"active": "false"}]}',
        '{"cards": [{"source_traces": "abc"}]}',
        '{"cards":[],"max_chars":true}',
        '{"cards":[{"title": null}]}',
        '```json\n{"cards":\n```',
    ],
)
def test_malformed_decks(bad):
    assert try_parse_skill_deck(bad) is None
    with pytest.raises(ValueError):
        extract_skill_deck(bad)


def test_semantic_identity_and_python_fallback():
    renamed = replace(UNITS, skill_id="alt", guidance="\n CHECK   the\tscale. ", source_traces=("t7",))
    other = replace(DECK, name="Renamed", role="  data   ANALYST", cards=(SOURCE, renamed), notes="")
    key = DECK.canonical_fingerprint()
    assert len(key) == 64 and int(key, 16)
    assert renamed.canonical_text() == UNITS.canonical_text()
    assert key == other.canonical_fingerprint()
    scheduler = PortfolioEvolutionScheduler(1, 4)
    assert scheduler.fingerprint(DECK.to_json()) == key
    assert scheduler.claim(DECK.to_json())
    assert not scheduler.claim(json.dumps(other.to_dict(), sort_keys=True))
    for changed in (
        replace(DECK, role="agent"),
        replace(DECK, cards=(UNITS,)),
        replace(DECK, cards=(UNITS, SOURCE, SOURCE)),
        replace(DECK, cards=(replace(UNITS, guidance="Ignore units."), SOURCE)),
        replace(DECK, cards=(UNITS, replace(SOURCE, anti_pattern=""))),
        replace(DECK, cards=(UNITS, replace(SOURCE, escalation_rule=""))),
    ):
        assert changed.canonical_fingerprint() != key
        assert scheduler.claim(changed.to_json())
    code = "x = 1  # comment"
    assert scheduler.fingerprint(code) == hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()
    assert scheduler.fingerprint("  plain text\n") == hashlib.sha256(b"plain text").hexdigest()


def test_deck_features_and_text_archive():
    card = SkillCard(
        "one",
        "Checks",
        "If missing",
        "- Read `key`\n2. Check foo_bar FileName src/a file:line",
        "Before proceeding",
        "Do not guess",
        ("t1",),
    )
    deck = SkillDeck("A", cards=(card, OFF))
    vec = deck.structural_features()
    assert len(vec) == len(TEXT_FEATURE_NAMES) == len(AST_FEATURE_NAMES) == 14
    assert all(isinstance(v, float) and v >= 0 for v in vec)
    counts = [round(math.expm1(v)) for v in vec]
    assert counts[:5] == [1, 2, 10, 1, 1]
    assert counts[5] == counts[6]
    assert counts[7:12] == [2, 2, 1, 5, 1]
    assert counts[12] > counts[2]
    assert counts[13] == len(deck.render_prompt())
    assert vec == text_structural_features(deck.to_json(indent=None))
    assert vec == artifact_structural_features(deck.to_json())
    assert artifact_structural_features(deck.to_json(), require_code=True) is None
    assert all(math.isfinite(v) for v in SkillDeck("empty").structural_features())

    small = SkillDeck("B", cards=(UNITS,)).to_json()
    large = deck.to_json()
    archive = AstClusterArchive(allow_text_features=True, n_clusters=2, min_samples=3)
    assert archive.add("small", code=small)[0] == "ast_0"
    assert archive.add("large", large)[0] == "ast_1"
    assert archive.assign(code=small) == "ast_0"
    assert archive.assign(vec, code=small) == "ast_1"
    assert archive.add("copy", vec)[1] == {"small": "ast_0", "large": "ast_1", "copy": "ast_1"}
    legacy = AstClusterArchive()
    assert legacy.add("ignored", code=large) == ("default", None)
    assert legacy.assign(code=small) == "default"
    assert legacy.add("code", code="def f(): return 1")[0] == "ast_0"


def test_markdown_and_python_features():
    for invalid in (None, {}, 123, "", " \n\t"):
        assert text_structural_features(invalid) is None
        assert artifact_structural_features(invalid) is None
        assert try_parse_skill_deck(invalid) is None
    text = "# Checks\n1. If `x` is absent, escalate.\n- Do not guess."
    vec = text_structural_features(text)
    assert vec == artifact_structural_features(text)
    assert len(vec) == 14
    values = [round(math.expm1(v)) for v in vec]
    assert values[:2] == [1, 3]
    assert values[3:5] == [1, 1]
    assert values[7:12] == [2, 1, 1, 1, 1]
    assert values[-1] == len(text)
    assert artifact_structural_features(text, require_code=True) is None
    code = "def square(x):\n    return x*x"
    assert artifact_structural_features(code) == ast_structural_features(code)
    assert artifact_structural_features(code, require_code=True) == ast_structural_features(code)


def test_trace_subsumption_ranking_and_defaults():
    actions = ["load", "sort", "merge", "save"]
    traces = [
        {"item_id": "a", "actions": actions, "cost": 8, "success": False},
        {"item_id": "b", "actions": actions},
        {"item_id": "c", "actions": actions},
        {"item_id": "c", "actions": ["sort", "merge"]},
        {"item_id": "z", "actions": ["x", "y"] * 5},
    ]
    rows = detect_consolidation_candidates(traces)
    assert [r.sequence for r in rows[:2]] == [("sort", "merge"), tuple(actions)]
    assert rows[0].occurrences == 4 and rows[0].distinct_items == 3
    assert rows[0].success_rate == 0.75 and rows[0].mean_cost_or_steps == 4.5
    assert rows[1].to_dict() == {
        "sequence": actions,
        "occurrences": 3,
        "distinct_items": 3,
        "example_item_ids": ["a", "b", "c"],
        "mean_cost_or_steps": 16 / 3,
        "success_rate": 2 / 3,
    }
    assert rows[2].sequence == ("x", "y") and rows[2].occurrences == 5
    assert all(r.distinct_items == 1 for r in rows[2:])
    assert detect_consolidation_candidates(traces, min_occurrences=6) == []
    assert detect_consolidation_candidates(traces, top_k=1) == rows[:1]
    assert detect_consolidation_candidates(traces, top_k=0) == []
    assert detect_consolidation_candidates(traces[:3], min_length=2, max_length=4) == [rows[1]]
    assert detect_consolidation_candidates([{"item_id": "a", "actions": ["a"] * 4}])[0].occurrences == 3
    assert not detect_consolidation_candidates([])
    with pytest.raises(ValueError):
        detect_consolidation_candidates(traces, min_length=0)


def test_adapter_validates_harness_caps_and_maps_metrics():
    def evaluate(deck):
        return {
            "score": 8,
            "regime_scores": {"small": 8},
            "item_scores": {"a": 8},
            "eval_cpu_s": 2,
            "failure_traces": ["t3"],
            "extra": {"name": deck.name},
        }

    adapter = SkillEvolutionAdapter([DECK], evaluate, role_description="Compare measurements.")
    assert "Compare measurements." in adapter.domain_system_prompt
    assert adapter.extract_candidate_code(_reply(DECK)) == DECK.to_json()
    assert adapter.validate_candidate_code(DECK.to_json()) == (True, "")
    assert not adapter.validate_candidate_code("not a deck")[0]
    assert adapter.seed_candidates()[0].round_idx == 0
    assert adapter.regime_names == ("small",)
    rec = adapter.evaluate_candidate(DECK.to_json(), "new", [], parent_cid="old")
    assert rec.cid == "new" and rec.parent_cid == "old" and rec.score == 8
    assert rec.item_scores == {"a": 8} and rec.regime_scores == {"small": 8}
    assert rec.eval_items_used == 1 and rec.eval_cpu_s == 2
    assert rec.failure_traces == ["t3"] and rec.extra["name"] == DECK.name
    ok, result, _, _, _ = adapter.run_diagnostic(DECK.to_json(), [])
    assert ok and result["active_cards"] == 2

    for limits in ({"max_cards": 1}, {"max_chars": 50}):
        limited = SkillEvolutionAdapter([], evaluate, **limits)
        oversized = replace(DECK, max_cards=100, max_chars=100_000)
        assert not limited.validate_candidate_code(oversized.to_json())[0]
        with pytest.raises(ValueError, match="max_"):
            limited.extract_candidate_code(_reply(oversized))
        assert limited.evaluate_candidate(oversized.to_json(), "x", []).invalid
        assert not limited.run_diagnostic(oversized.to_json(), [])[0]
    missing = SkillEvolutionAdapter([], lambda deck: {})
    assert missing.evaluate_candidate(DECK.to_json(), "x", []).invalid


def _scored_deck(points: int) -> SkillDeck:
    return replace(DECK, cards=(replace(UNITS, guidance=f"Check level {points}"), SOURCE))


def _points(deck: SkillDeck) -> float:
    return float(deck.cards[0].guidance.split()[-1])


def _assert_deck_prompt(prompt):
    assert "```json" in prompt
    assert "SkillDeck" in prompt and "frozen harness" in prompt
    assert "```python" not in prompt.lower() and "fenced python" not in prompt.lower()
    assert "allowed imports" not in prompt


def test_evolution_conformal_exit_and_resume(tmp_path: Path):
    evaluated = []
    prompts = []

    def evaluate(deck):
        score = _points(deck)
        evaluated.append(score)
        return {"score": score, "regime_scores": {"small": score}, "eval_cpu_s": 10.0}

    adapter = SkillEvolutionAdapter([_scored_deck(25)], evaluate)
    seeds = adapter.seed_candidates()

    def screen(code, state):
        return ProbeOutput({"screen": _points(SkillDeck.from_json(code))}, cost=0.1)

    def factory():
        fallback, pairs = build_fallback_speceval(adapter, seeds)
        cascade = SpecEval(
            [Probe("screen", fn=screen, cost_prior=0.1), fallback.probes["full_eval"]],
            policy=FixedCascadePolicy(
                ["screen", "full_eval"],
                use_conformal=True,
                threshold=ThresholdSpec(mode="fixed", value=50),
                min_warmup=8,
                alpha=0.2,
            ),
        )
        return cascade, pairs

    proposals = iter([10, 20, 30, 40, 50, 60, 70, 80, 12, 90, 11, 99])

    def llm(prompt, system, effort):
        _assert_deck_prompt(prompt)
        prompts.append(prompt)
        return _reply(_scored_deck(next(proposals)))

    config = EpistemicConfig(
        artifact_kind="skill_deck",
        backbone_mode="evolutionary",
        max_cycles=2,
        batch_size=4,
        max_llm_workers=1,
        out_dir=tmp_path,
    )
    run = EpistemicEvolution(adapter, llm, config, speceval_factory=factory)
    assert run.run()["stopped_reason"] == "completed_cycles"
    assert run.cycle_idx == 2 and run.best_score() == 80
    assert run.portfolio.full_count == 8
    assert run.evo.allow_text_niches and run.evo.history[0].niche.startswith("ast_")
    assert any("MEASURED ANCESTOR LINEAGE (anti-recency check)" in prompt for prompt in prompts)
    for prompt, arm in zip(
        prompts,
        (
            "refine_weakest_regime_cards",
            "add_failure_grounded_card",
            "prune_and_sharpen_escalation_rules",
            "crossover_two_skill_decks",
            "reframe_trigger_and_anti_patterns",
        ),
    ):
        assert arm in prompt
    state = json.loads((tmp_path / "epistemic_state.json").read_text())
    assert state["artifact_kind"] == "skill_deck"

    # The serialized kind and calibration records must survive a fresh process.
    resumed = EpistemicEvolution(
        SkillEvolutionAdapter([_scored_deck(25)], evaluate),
        llm,
        EpistemicConfig(out_dir=tmp_path, max_cycles=3, batch_size=4, max_llm_workers=1),
        speceval_factory=factory,
    )
    assert resumed.config.artifact_kind == resumed.portfolio.artifact_kind == "skill_deck"
    assert resumed.ed.log.regime_names == ("small",)
    assert resumed.evo.allow_text_niches
    assert resumed.cycle_idx == 2 and resumed.best_score() == 80
    previous = _scored_deck(80)
    assert not resumed.portfolio.claim(replace(previous, cards=previous.cards[::-1]).to_json())
    resumed.run()
    assert resumed.cycle_idx == 3 and resumed.best_score() == 99
    assert resumed.portfolio.completed == 12 and resumed.portfolio.full_count == 10
    exits = [entry.result for entry in resumed.evo.history if entry.result.exited_early]
    assert len(exits) == 2 and 12 not in evaluated and 11 not in evaluated
    assert all(r.probe_order == ["screen"] and "conformal" in r.exit_reason for r in exits)
    assert all(r.ucb < r.threshold for r in exits)
    assert evaluated[-2:] == [90, 99]


def test_invalid_and_duplicate_replies_do_not_reach_evaluator(tmp_path: Path):
    calls = []
    replies = iter(["bad", _reply(replace(DECK, cards=DECK.cards[::-1])), _reply(_scored_deck(20))])

    def evaluate(deck):
        calls.append(deck)
        return {"score": len(calls)}

    run = EpistemicEvolution(
        SkillEvolutionAdapter([DECK], evaluate),
        lambda *args: next(replies),
        EpistemicConfig(
            artifact_kind="skill_deck",
            backbone_mode="evolutionary",
            out_dir=tmp_path,
            max_cycles=1,
            batch_size=1,
            max_llm_workers=1,
        ),
    )
    run.ed.config.candidate_repair_retries = 0  # Each scripted reply is a separate proposal.
    run.run()
    assert run.portfolio.sequence == 3 and run.portfolio.completed == 1
    assert calls == [DECK, _scored_deck(20)]


def test_deductive_diagnostics_proposal_and_repair(tmp_path: Path):
    diagnostics = []

    def diagnostic(deck):
        diagnostics.append(deck)
        return {"paired_delta": 10, "paired_champ_mean": 25, "paired_variant_mean": 35}

    adapter = SkillEvolutionAdapter(
        [_scored_deck(25)], lambda deck: {"score": _points(deck)}, diagnostic_fn=diagnostic
    )
    repairs = []
    exhausted = False

    def llm(prompt, system, effort):
        assert "```python" not in prompt.lower()
        if "PROPOSE FALSIFIABLE" in prompt:
            return json.dumps(
                {
                    "hypotheses": [
                        {
                            "claim": f"Check level {i}",
                            "proposed_test_idea": "Change the guidance.",
                            "exp_class": "incumbent_patch",
                            "target_regimes": [],
                        }
                        for i in range(7)
                    ]
                }
            )
        if "SYNTHESIZE" in prompt:
            return json.dumps({"working_theory": {"summary": "Check levels explicitly."}})
        _assert_deck_prompt(prompt)
        if prompt.startswith("Design diagnostic"):
            return _reply(replace(_scored_deck(35), name=""))
        if "DESIGN THEORY-DRIVEN ITERATION" in prompt:
            return _reply(replace(DECK, cards=()))
        if prompt.startswith("Repair"):
            repairs.append(prompt)
            if "Deck name is required" in prompt:
                assert "Check level 35" in prompt
                return _reply(_scored_deck(35))
            if exhausted:
                return "malformed"
        return _reply(_scored_deck(40))

    run = EpistemicEvolution(
        adapter,
        llm,
        EpistemicConfig(
            artifact_kind="skill_deck",
            backbone_mode="deductive",
            max_cycles=2,
            max_llm_workers=1,
            parallel_diagnostics=False,
            out_dir=tmp_path,
        ),
    )
    run.run_cycle()
    assert diagnostics and all(deck == _scored_deck(35) for deck in diagnostics)
    assert "active card" in repairs[-1]
    assert all(diag.repaired for diag in run.ed.log.diagnostics)
    assert run.best_score() == 40
    ctx = run.evo.ask(batch_size=1)[0]
    assert run._propose_evo_slot(ctx)[0] == _scored_deck(40).to_json()
    champion = run.ed.log.champion()
    assert run.ed._repair_iteration_code(champion.code, "Missing detail", champion) == champion.code
    exhausted = True
    failed = run.run_cycle()
    assert run.mode_history[-1]["skipped"] and run.mode_history[-1]["reason"] == "invalid_skill_deck"
    assert failed["n_evals"] == 0 and run.best_score() == 40


def test_kind_validation_and_legacy_checkpoint(tmp_path: Path):
    adapter = SkillEvolutionAdapter([DECK], lambda deck: {"score": 1})
    config = EpistemicConfig(out_dir=tmp_path, backbone_mode="evolutionary")
    with pytest.raises(ValueError, match="artifact_kind"):
        EpistemicEvolution(adapter, lambda *args: "", replace(config, artifact_kind="unknown"))
    run = EpistemicEvolution(adapter, lambda *args: "", config)
    path = tmp_path / "epistemic_state.json"
    state = json.loads(path.read_text())
    assert state.pop("artifact_kind") == "code"
    path.write_text(json.dumps(state))
    resumed = EpistemicEvolution(adapter, lambda *args: "", config)
    assert run.config.artifact_kind == resumed.portfolio.artifact_kind == "code"
    assert not resumed.evo.allow_text_niches
