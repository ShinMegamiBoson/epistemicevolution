"""Single-draft empirical review, research roles and stopping in the portfolio runner."""

from __future__ import annotations

import importlib
import json
import threading
from dataclasses import FrozenInstanceError, replace
from itertools import count
from types import MappingProxyType

import pytest
from test_epistemic import _ToyTwoRegimeAdapter

import epistemicevolution as ee
import speceval
import specevolve
from epistemicevolution import (
    EmpiricalCritique,
    EpistemicConfig,
    EpistemicEvolution,
    PortfolioEvolutionScheduler,
    PriorArtItem,
    ReplyCutOff,
    SkillCard,
    SkillDeck,
    SkillEvolutionAdapter,
    build_empirical_critic_prompt,
    build_empirical_repair_prompt,
    format_prior_art,
    normalize_prior_art,
    parse_empirical_critique,
)
from epistemicevolution.portfolio import PortfolioProposal

PAPER = {"id": "P-17", "title": "Relative updates", "summary": "Normalize by observed scale."}
CLEAN = EmpiricalCritique((), "Loss rises at double width", 0.8, "Keep the signed update", False)
TRAP = replace(CLEAN, traps=("Division by zero on empty inputs",))
INVALID = "```python\ndef solve(:\n```"


def _review(critique=CLEAN):
    return json.dumps({"review": critique.to_dict()})


def _code(score):
    return f"def solve(regime, idx):\n    return {score}"


def _proposal(score):
    return f"```python\n{_code(score)}\n```"


class _Script:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def __call__(self, prompt, system, effort):
        self.calls.append((prompt, system, effort))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def efforts(self):
        return [effort for _, _, effort in self.calls]


def _config(tmp_path, **changes):
    base = EpistemicConfig(
        out_dir=tmp_path, backbone_mode="evolutionary", max_cycles=1, max_llm_workers=1, batch_size=1
    )
    return replace(base, **changes)


def _engine(tmp_path, llm, *, critic=None, **changes):
    return EpistemicEvolution(_ToyTwoRegimeAdapter(), llm, _config(tmp_path, **changes), critic_llm_fn=critic)


def test_exact_public_symbol_parity():
    expected = {
        "critic",
        "EmpiricalCritique",
        "PriorArtItem",
        "normalize_prior_art",
        "format_prior_art",
        "parse_empirical_critique",
        "build_empirical_critic_prompt",
        "build_empirical_repair_prompt",
    }
    assert expected <= set(ee.__all__)
    assert ee.__version__ == "0.15.0"
    for package in (ee, speceval, specevolve):
        assert package.__all__ == ee.__all__
        assert importlib.import_module(f"{package.__name__}.critic") is ee.critic
        for symbol in ee.__all__:
            assert getattr(package, symbol) is getattr(ee, symbol)


def test_critique_round_trip_and_conditional_repair():
    assert not CLEAN.needs_repair
    assert TRAP.needs_repair and replace(CLEAN, fatal_flaw=True).needs_repair
    assert CLEAN.to_dict()["traps"] == []
    assert parse_empirical_critique(_review()) == CLEAN
    assert parse_empirical_critique(json.dumps(TRAP.to_dict())) == TRAP
    with pytest.raises(FrozenInstanceError):
        CLEAN.fatal_flaw = True
    fields = dict(
        CLEAN.to_dict(),
        traps=["   ", " spacing  ", ""],
        evidence_grounding=1,
        kill_condition=" test  ",
        preserved_mechanism="   core ",
    )
    assert parse_empirical_critique(f"Notes\n```json\n{json.dumps(fields)}\n```") == EmpiricalCritique(
        ("spacing",), "test", 1.0, "core", False
    )
    assert parse_empirical_critique(_review(replace(CLEAN, evidence_grounding=0))) is not None
    for key in fields:
        assert parse_empirical_critique(json.dumps({k: v for k, v in fields.items() if k != key})) is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("traps", "one trap"),
        ("traps", [None]),
        ("traps", [1, "ok"]),
        ("kill_condition", " "),
        ("kill_condition", 0),
        ("preserved_mechanism", ""),
        ("preserved_mechanism", []),
        ("fatal_flaw", 1),
        ("fatal_flaw", "false"),
        ("evidence_grounding", True),
        ("evidence_grounding", "0.1"),
        ("evidence_grounding", -0.1),
        ("evidence_grounding", 1.01),
        ("evidence_grounding", float("nan")),
        ("evidence_grounding", float("inf")),
        ("evidence_grounding", 10**500),
    ],
)
def test_invalid_critique_fields(key, value):
    assert parse_empirical_critique(json.dumps({"review": {**CLEAN.to_dict(), key: value}})) is None


def test_malformed_critique_fails_open():
    for text in (
        None,
        "",
        "no JSON",
        "{",
        '{"review": []}',
        '{"review": null}',
        f"[{_review()}]",
        '{"review":' * 2000 + "}" * 2000,
    ):
        assert parse_empirical_critique(text) is None


def test_prior_art_is_compact_ordered_and_bounded():
    paper = PriorArtItem(**PAPER)
    other = MappingProxyType(
        {
            "id": " P-18 ",
            "title": " Width ",
            "summary": " Adapt to width. ",
            "mechanism": " Relative variance ",
            "caution": " Check zero variance. ",
        }
    )
    items = [{}, paper, {"title": "No identifier"}, PriorArtItem("", "", ""), other]
    assert normalize_prior_art(items) == (
        paper,
        PriorArtItem("P-18", "Width", "Adapt to width.", "Relative variance", "Check zero variance."),
    )
    assert format_prior_art([]) == format_prior_art([{}]) == format_prior_art(items, max_items=0) == ""
    assert format_prior_art(items, max_items=1) == format_prior_art([PAPER])
    text = format_prior_art(items)
    assert text.count("- [") == 2
    assert all(
        value in text for value in (*PAPER.values(), "P-18", "Relative variance", "Check zero variance.")
    )
    assert len(format_prior_art([PAPER] * 10).splitlines()) == 8


@pytest.mark.parametrize("kind,fence", [("code", "```python"), ("skill_deck", "```json")])
def test_audit_and_surgical_repair_prompts(kind, fence):
    art = format_prior_art([PAPER])
    prompt, system = build_empirical_critic_prompt(
        "draft", "evidence", artifact_kind=kind, prior_art_text=art
    )
    assert all(value in prompt for value in ("draft", "evidence", art, fence))
    assert (
        "Do not reward timid 'do nothing' abstentions or revert bold mechanisms when the evidence supports "
        "a testable hypothesis. If the draft is already well-guarded with no concrete empirical or numerical "
        'traps, return "traps": [] and "fatal_flaw": false.'
    ) in system
    assert set(json.loads(system.splitlines()[-1])["review"]) == set(CLEAN.to_dict())
    assert build_empirical_critic_prompt("draft", art, prior_art_text=art)[0].count(art) == 1
    repair = build_empirical_repair_prompt("draft", TRAP, "evidence", artifact_kind=kind)
    assert all(
        value in repair
        for value in (
            TRAP.preserved_mechanism,
            TRAP.traps[0],
            TRAP.kill_condition,
            "draft",
            "evidence",
            fence,
            "ONLY",
            "verbatim",
            "revert to the parent",
        )
    )
    if kind == "skill_deck":
        assert "SkillDeck" in repair and "```python" not in repair


def test_research_roles_contexts_and_prior_art(tmp_path):
    run = _engine(tmp_path, _Script(), proposal_strategy="research_taste", prior_art=(PAPER,))
    scheduler = run.portfolio
    contexts = run.evo.ask(batch_size=4)
    leader = next(c for c in contexts if c.role == "exploit")
    explore = next(c for c in contexts if c.hide_champion)
    art = format_prior_art([PAPER])
    proposals = [scheduler.ask([leader], 0.1) for _ in range(5)]
    assert [p.arm_name for p in proposals] == [
        "confound_repair",
        "problem_gate_deletion",
        "irreducible_recombine",
        "literature_transfer",
        "scale_invariant_guardrail",
    ]
    assert all(p.arm_name in p.prompt for p in proposals)
    assert [art in p.prompt for p in proposals] == [False, False, False, True, False]
    transfer = proposals[3]
    assert transfer.context.hide_champion and leader.parents[0].candidate.payload not in transfer.prompt
    assert "exact ID" in transfer.prompt and "adjacent" in transfer.prompt
    assert art in scheduler.ask([explore], 0.3).prompt
    wide = PortfolioEvolutionScheduler(7, 4, proposal_strategy="research_taste", prior_art=(PAPER,))
    wide.stale = 6
    assert art not in wide.ask([leader], 0.3).prompt
    wide.stale = 7
    assert art in wide.ask([leader], 0.3).prompt

    other = PortfolioEvolutionScheduler(1, 4, prior_art=(PAPER,))
    other.stale = 5
    default = other.ask([explore], 0.1)
    assert PortfolioEvolutionScheduler.instruction(0) in default.prompt
    assert art not in default.prompt and default.arm_name == ""
    assert PortfolioProposal(1, leader, 0, None, "prompt", "high", False).arm_name == ""
    other.load_state_dict(json.loads(json.dumps(scheduler.to_state_dict())))
    assert other.proposal_strategy == "research_taste"
    assert not other.inflight and other.to_state_dict() == scheduler.to_state_dict()
    other.load_state_dict({})
    assert other.proposal_strategy == "default"


def test_recombination_prefers_two_parents_and_transfer_uses_explore(tmp_path):
    run = _engine(tmp_path, _Script(), proposal_strategy="research_taste")
    contexts = run.evo.ask(batch_size=4)
    proposals = [run.portfolio.ask(contexts, 0.0) for _ in range(4)]
    assert len(proposals[2].context.parents) == 2
    assert proposals[3].context.role == "explore"
    assert "Supplied prior art" not in proposals[3].prompt


def test_reject_bad_strategy(tmp_path):
    with pytest.raises(ValueError, match="proposal_strategy"):
        PortfolioEvolutionScheduler(1, 4, proposal_strategy="unknown")
    with pytest.raises(ValueError, match="proposal_strategy"):
        _engine(tmp_path, _Script(), proposal_strategy="unknown")
    with pytest.raises(ValueError, match="proposal_strategy"):
        PortfolioEvolutionScheduler(1, 4).load_state_dict({"proposal_strategy": "unknown"})


def test_clean_draft_uses_no_repair_call_and_records_audit(tmp_path):
    llm = _Script(_proposal(83), _review())
    run = _engine(
        tmp_path, llm, enable_empirical_critic=True, proposal_strategy="research_taste", prior_art=(PAPER,)
    )
    summary = run.run()
    assert summary["llm_calls"] == 2
    assert summary["n_critic_audits"] == summary["n_critic_clean_pass"] == 1
    assert summary["n_critic_repairs"] == summary["n_critic_fatal_caught"] == 0
    assert PAPER["id"] not in llm.calls[0][0]
    audit, system, effort = llm.calls[1]
    assert _code(83) in audit and PAPER["id"] in audit and run.adapter.domain_system_prompt in audit
    assert "ruthless empirical reviewer" in system and effort == "medium"
    rec = run.archive_records["steady_trial_1"]
    assert rec.code == _code(83) and rec.score == 83
    for meta in (rec.extra, run.evo.history[-1].candidate.meta):
        assert meta["arm_name"] == "confound_repair"
        assert meta["critic_traps_count"] == 0
        assert not meta["critic_repaired"] and not meta["critic_fatal_flaw"]


@pytest.mark.parametrize(
    "critique,only_traps", [(TRAP, True), (replace(CLEAN, fatal_flaw=True), True), (CLEAN, False)]
)
def test_targeted_repair_uses_proposer_after_cross_model_audit(tmp_path, critique, only_traps):
    proposer = _Script(_proposal(82), _proposal(92))
    critic = _Script(_review(critique))
    run = _engine(
        tmp_path,
        proposer,
        critic=critic,
        enable_empirical_critic=True,
        critic_only_when_traps=only_traps,
        critic_effort="high",
        critic_repair_effort="low",
    )
    summary = run.run()
    assert proposer.efforts == ["medium", "low"] and critic.efforts == ["high"]
    assert proposer.calls[1][1] == run.adapter.domain_system_prompt
    assert critique.preserved_mechanism in proposer.calls[1][0]
    assert _code(82) in critic.calls[0][0] and _code(82) in proposer.calls[1][0]
    assert summary["llm_calls"] == 3 and summary["n_evaluated"] == 1
    assert summary["n_critic_audits"] == summary["n_critic_repairs"] == 1
    assert summary["n_critic_clean_pass"] == 0
    assert summary["n_critic_fatal_caught"] == int(critique.fatal_flaw)
    rec = run.archive_records["steady_trial_1"]
    assert rec.score == 92 and rec.extra["critic_repaired"]
    assert rec.extra["critic_traps_count"] == len(critique.traps)
    assert rec.extra["critic_fatal_flaw"] is critique.fatal_flaw
    assert run.portfolio.fingerprint(_code(82)) not in run.portfolio.seen


@pytest.mark.parametrize("enabled,fast,expected", [(False, True, 0), (True, False, 0), (True, True, 1)])
def test_critic_off_by_default_and_fast_slot_opt_in(tmp_path, enabled, fast, expected):
    assert not EpistemicConfig().enable_empirical_critic
    llm = _Script(_proposal(85), _review())
    run = _engine(tmp_path, llm, effort="low", enable_empirical_critic=enabled, critic_on_fast_slots=fast)
    summary = run.run()
    assert summary["llm_calls"] == 1 + expected
    assert summary["n_critic_clean_pass"] == summary["n_critic_audits"] == expected
    assert summary["best_dev"] == 85


@pytest.mark.parametrize(
    "replies,audits",
    [
        (["bad JSON"], 0),
        ([ReplyCutOff("audit")], 0),
        ([_review(TRAP), ReplyCutOff("repair")], 1),
        ([_review(TRAP), INVALID, INVALID], 1),
        ([_review(TRAP), INVALID, ReplyCutOff("syntax")], 1),
    ],
)
def test_bad_or_truncated_review_or_repair_keeps_the_draft(tmp_path, replies, audits):
    llm = _Script(_proposal(86), *replies)
    run = _engine(tmp_path, llm, enable_empirical_critic=True)
    summary = run.run()
    assert summary["n_critic_audits"] == audits and summary["llm_calls"] == 1 + len(replies)
    assert summary["n_critic_clean_pass"] == summary["n_critic_repairs"] == summary["n_static_repairs"] == 0
    rec = run.archive_records["steady_trial_1"]
    assert rec.code == _code(86) and rec.score == 86
    assert not rec.extra.get("critic_repaired")
    if len(replies) == 3:
        assert llm.efforts[-1] == "low"


def test_static_repairs_before_and_after_review(tmp_path):
    llm = _Script(INVALID, INVALID, _proposal(80), _review(TRAP), INVALID, _proposal(95))
    run = _engine(tmp_path, llm, enable_empirical_critic=True, effort="high")
    summary = run.run()
    assert llm.efforts == ["high", "low", "low", "medium", "high", "low"]
    assert all("Static validation failed" in llm.calls[i][0] for i in (1, 2, 5))
    assert _code(80) in llm.calls[3][0]
    assert summary["n_static_repairs"] == 2 and summary["n_critic_repairs"] == 1
    assert summary["n_evaluated"] == 1 and summary["best_dev"] == 95


def test_adapter_syntax_exception_does_not_displace_valid_draft(tmp_path):
    class CompilingAdapter(_ToyTwoRegimeAdapter):
        def validate_candidate_code(self, code):
            compile(code, "<candidate>", "exec")

    llm = _Script(_proposal(86), _review(TRAP), INVALID, INVALID)
    run = EpistemicEvolution(CompilingAdapter(), llm, _config(tmp_path, enable_empirical_critic=True))
    summary = run.run()
    assert llm.efforts == ["medium", "medium", "medium", "low"]
    assert summary["n_critic_repairs"] == 0 and summary["best_dev"] == 86


def test_initial_repair_cutoff_and_exhausted_retries_skip_evaluation(tmp_path):
    llm = _Script(INVALID, ReplyCutOff("static"), INVALID, INVALID, INVALID, _proposal(89))
    run = _engine(tmp_path, llm)
    summary = run.run()
    assert llm.efforts == ["medium", "low", "medium", "low", "low", "medium"]
    assert run.portfolio.sequence == 3 and summary["n_evaluated"] == 1
    assert summary["n_static_repairs"] == 0 and summary["best_dev"] == 89


def test_claim_only_the_final_payload_and_skip_duplicate_repairs(tmp_path):
    proposer = _Script(_proposal(80), _proposal(91), _proposal(82), _proposal(91), _proposal(80))
    critic = _Script(_review(TRAP), _review(TRAP), _review())
    run = _engine(tmp_path, proposer, critic=critic, enable_empirical_critic=True, batch_size=2)
    summary = run.run()
    assert summary["llm_calls"] == 8 and summary["n_critic_repairs"] == 2
    assert run.portfolio.sequence == 3 and summary["n_evaluated"] == len(run.se.results) == 2
    assert "steady_trial_2" not in run.archive_records
    assert run.archive_records["steady_trial_1"].score == 91
    assert run.archive_records["steady_trial_3"].score == 80


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_budget_exhaustion_before_audit_repair_or_syntax_retry(tmp_path, limit):
    proposer = _Script(_proposal(81), INVALID)
    critic = _Script(_review(TRAP))
    run = _engine(tmp_path, proposer, critic=critic, max_llm_calls=limit, enable_empirical_critic=True)
    summary = run.run()
    assert summary["llm_calls"] == limit == len(proposer.calls) + len(critic.calls)
    assert summary["n_critic_audits"] == int(limit >= 2)
    assert summary["best_dev"] == 81 and summary["n_critic_repairs"] == 0


def test_initial_static_retry_respects_external_budget(tmp_path):
    llm = _Script(INVALID)
    run = EpistemicEvolution(
        _ToyTwoRegimeAdapter(), llm, _config(tmp_path), budget_exhausted_fn=lambda: bool(llm.calls)
    )
    summary = run.run()
    assert summary["stopped_reason"] == "external_budget_exhausted"
    assert summary["n_evaluated"] == summary["n_static_repairs"] == 0
    assert summary["llm_calls"] == 1 and not run.portfolio.inflight


@pytest.mark.parametrize("limit,audits,repairs", [(6, 2, 0), (9, 4, 1)])
def test_custom_critic_shares_atomic_budget_across_workers(tmp_path, limit, audits, repairs):
    drafts_ready = threading.Barrier(4, timeout=5)
    audits_ready = threading.Barrier(audits, timeout=5)
    scores = count(81)

    def propose(*args):
        score = next(scores)
        if score < 85:  # Let all four drafts reserve a call before competing for audits.
            drafts_ready.wait()
        return _proposal(score)

    def critic(*args):
        audits_ready.wait()
        return _review(TRAP)

    run = _engine(
        tmp_path,
        propose,
        critic=critic,
        max_llm_workers=4,
        batch_size=4,
        max_llm_calls=limit,
        enable_empirical_critic=True,
        critic_on_fast_slots=True,
    )
    summary = run.run()
    assert summary["llm_calls"] == limit
    assert summary["n_critic_audits"] == audits and summary["n_critic_repairs"] == repairs
    assert sum(r.extra.get("critic_repaired", False) for r in run.archive_records.values()) == repairs
    assert summary["n_evaluated"] == 4 and not run.portfolio.inflight


def test_skill_deck_keeps_advisory_roles_and_repairs_json(tmp_path):
    def deck(advice):
        return SkillDeck("Check", cards=(SkillCard("units", "Units", "Values differ", advice),))

    def reply(advice):
        return f"```json\n{deck(advice).to_json()}\n```"

    evaluated = []

    def evaluate(candidate):
        evaluated.append(candidate)
        return {"score": len(evaluated)}

    llm = _Script("bad", reply("Compare units"), _review(TRAP), "bad", reply("Check units and scale"))
    run = EpistemicEvolution(
        SkillEvolutionAdapter([deck("Check inputs")], evaluate),
        llm,
        _config(
            tmp_path,
            artifact_kind="skill_deck",
            proposal_strategy="research_taste",
            enable_empirical_critic=True,
        ),
    )
    summary = run.run()
    assert "refine_weakest_regime_cards" in llm.calls[0][0]
    assert llm.efforts == ["medium", "low", "medium", "medium", "low"]
    assert all("```json" in prompt and "```python" not in prompt for prompt, _, _ in llm.calls)
    assert evaluated == [deck("Check inputs"), deck("Check units and scale")]
    assert summary["n_critic_repairs"] == 1 and summary["n_static_repairs"] == 2


def test_review_counts_metadata_and_strategy_survive_resume_and_legacy_state(tmp_path):
    fatal = replace(CLEAN, fatal_flaw=True)
    llm = _Script(INVALID, _proposal(81), _review(fatal), _proposal(91), _proposal(82), _review())
    run = _engine(
        tmp_path, llm, enable_empirical_critic=True, batch_size=2, proposal_strategy="research_taste"
    )
    summary = run.run()
    counts = {
        "n_critic_audits": 2,
        "n_critic_clean_pass": 1,
        "n_critic_fatal_caught": 1,
        "n_critic_repairs": 1,
        "n_static_repairs": 1,
    }
    path = tmp_path / "epistemic_state.json"
    state = json.loads(path.read_text())
    assert state["portfolio"]["proposal_strategy"] == "research_taste"
    assert counts.items() <= state.items() and counts.items() <= summary.items()
    resumed = _engine(tmp_path, _Script(_proposal(93), _review()), max_cycles=2, enable_empirical_critic=True)
    assert resumed.portfolio.proposal_strategy == resumed.config.proposal_strategy == "research_taste"
    assert counts.items() <= resumed.build_summary().items()
    rec = resumed.archive_records["steady_trial_1"]
    assert rec.extra["critic_repaired"] and rec.extra["critic_fatal_flaw"]
    assert rec.extra["arm_name"] == "confound_repair"
    next_summary = resumed.run()
    assert next_summary["llm_calls"] == 8
    assert next_summary["n_critic_audits"] == 3 and next_summary["n_critic_clean_pass"] == 2
    assert resumed.archive_records["steady_trial_3"].extra["arm_name"] == "irreducible_recombine"

    legacy = json.loads(path.read_text())
    for key in counts:
        legacy.pop(key)
    legacy["portfolio"].pop("proposal_strategy")
    path.write_text(json.dumps(legacy))
    restored = _engine(tmp_path, _Script())
    assert restored.config.proposal_strategy == restored.portfolio.proposal_strategy == "default"
    assert all(getattr(restored, key) == 0 for key in counts)
    assert restored.ed.llm_calls == 8 and restored.best_score() == 93


def test_plateau_resets_on_improvement_commits_partial_cycle_and_stops_on_resume(tmp_path):
    llm = _Script(*map(_proposal, [80, 92, 91, 90, 89]))
    run = _engine(tmp_path, llm, max_cycles=10, batch_size=2, plateau_evals=3)
    summary = run.run()
    assert summary["stopped_reason"] == "plateau"
    assert summary["llm_calls"] == summary["n_evaluated"] == 5
    assert summary["best_dev"] == 92 and run.evals_since_global_best == 3
    assert [row["n_evals"] for row in summary["mode_history"]] == [2, 2, 1]
    resumed = _engine(tmp_path, _Script(), max_cycles=10, batch_size=2, plateau_evals=3)
    assert resumed.run()["stopped_reason"] == "plateau"
    assert resumed.ed.llm_calls == 5 and not resumed.portfolio.inflight
    continued = _engine(tmp_path, _Script(_proposal(88)), max_cycles=4)
    assert continued.run()["stopped_reason"] == "completed_cycles"
    assert continued.portfolio.completed == 6


@pytest.mark.parametrize("plateau,expected", [(1, 3), (5, 5)])
def test_parallel_plateau_finishes_first_batch_without_overshoot(tmp_path, plateau, expected):
    scores = count(50)
    run = _engine(
        tmp_path,
        lambda *args: _proposal(next(scores)),
        max_llm_workers=4,
        batch_size=3,
        max_cycles=10,
        plateau_evals=plateau,
    )
    summary = run.run()
    assert summary["stopped_reason"] == "plateau"
    assert run.portfolio.completed == summary["llm_calls"] == summary["n_evaluated"] == expected
    assert not run.portfolio.inflight
