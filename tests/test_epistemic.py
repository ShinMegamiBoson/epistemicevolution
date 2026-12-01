"""Tests for Epistemic Evolution (EmpiricalDeductionEngine + SpecEvolve + SpecEval)."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

import epistemicevolution
import speceval
import specevolve
from epistemicevolution import (
    AdaptiveVOIPolicy,
    CandidateRecord,
    CascadeResult,
    DeductionConfig,
    EpistemicConfig,
    EpistemicEvolution,
    EvaluationRecord,
    ExperimentLog,
    Probe,
    ProbeOutput,
    SpecEval,
    ThresholdSpec,
    build_fallback_speceval,
    evaluate_via_speceval,
)
from epistemicevolution.deduction import extract_python_block


class _ToyTwoRegimeAdapter:
    """Minimal self-contained two-regime DomainAdapter for deterministic unit tests."""

    domain_name = "Toy-TwoRegime"
    regime_names = ("reg_a", "reg_b")
    domain_system_prompt = "You are a toy algorithm optimizer."
    diagnostic_api_docs = "Set `RESULT = {'paired_delta': float, 'summary': str}`."

    def __init__(self, *, diag_s: float = 1.0, eval_s: float = 15.0) -> None:
        self._diag_s = diag_s
        self._eval_s = eval_s

    def seed_candidates(self) -> list[CandidateRecord]:
        return [
            CandidateRecord(
                cid="seed_a",
                round_idx=0,
                code="def solve(regime, idx):\n    return 88.0 if regime == 'reg_a' else 52.0\n",
                score=70.0,
                regime_scores={"reg_a": 88.0, "reg_b": 52.0},
                item_scores={
                    **{f"reg_a_{i}": 88.0 for i in range(6)},
                    **{f"reg_b_{i}": 52.0 for i in range(6)},
                },
                hypothesis="Seed specialist on reg_a",
                extra={"family": "seed_a"},
            ),
            CandidateRecord(
                cid="seed_b",
                round_idx=0,
                code="def solve(regime, idx):\n    return 54.0 if regime == 'reg_a' else 84.0\n",
                score=69.0,
                regime_scores={"reg_a": 54.0, "reg_b": 84.0},
                item_scores={
                    **{f"reg_a_{i}": 54.0 for i in range(6)},
                    **{f"reg_b_{i}": 84.0 for i in range(6)},
                },
                hypothesis="Seed specialist on reg_b",
                extra={"family": "seed_b"},
            ),
        ]

    def extract_candidate_code(self, text: str) -> str:
        return extract_python_block(text)

    def validate_candidate_code(self, code: str) -> str | None:
        if "def solve(" not in code:
            return "missing def solve(regime, idx)"
        try:
            compile(code, "<cand>", "exec")
        except SyntaxError as exc:
            return f"syntax error: {exc}"
        return None

    def run_diagnostic(
        self, code: str, archive: list[CandidateRecord], *, timeout_s: float = 15.0
    ) -> tuple[bool, Any, str, str | None, float]:
        ns: dict[str, Any] = {"ARCHIVE": archive}
        try:
            exec(compile(code, "<diag>", "exec"), ns, ns)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            return False, None, "", f"{type(exc).__name__}: {exc}", self._diag_s
        return True, ns.get("RESULT", {"paired_delta": 1.0}), "", None, self._diag_s

    def evaluate_candidate(
        self,
        code: str,
        cid: str,
        archive: list[CandidateRecord],
        *,
        parent_cid: str | None = None,
    ) -> CandidateRecord:
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<cand>", "exec"), ns, ns)  # noqa: S102
            fn = ns["solve"]
            reg_a = [float(fn("reg_a", i)) for i in range(6)]
            reg_b = [float(fn("reg_b", i)) for i in range(6)]
        except Exception as exc:  # noqa: BLE001
            return CandidateRecord(
                cid=cid,
                round_idx=1,
                code=code,
                score=None,
                invalid=True,
                error=f"{type(exc).__name__}: {exc}",
                eval_cpu_s=self._eval_s,
            )
        ma = sum(reg_a) / len(reg_a)
        mb = sum(reg_b) / len(reg_b)
        items = {
            **{f"reg_a_{i}": reg_a[i] for i in range(6)},
            **{f"reg_b_{i}": reg_b[i] for i in range(6)},
        }
        return CandidateRecord(
            cid=cid,
            round_idx=1,
            code=code,
            score=0.5 * (ma + mb),
            regime_scores={"reg_a": ma, "reg_b": mb},
            item_scores=items,
            eval_cpu_s=self._eval_s,
        )

    def build_speceval(
        self, *, ev_ratio: float = 0.25, seed: int = 42
    ) -> tuple[SpecEval, list[tuple[CandidateRecord, CascadeResult]]]:
        seeds = self.seed_candidates()

        def _make_shard(stage: str, idxs: list[int], share: float):
            def _fn(code: str, state: Any) -> ProbeOutput:
                ns: dict[str, Any] = {}
                try:
                    exec(compile(code, "<cand>", "exec"), ns, ns)  # noqa: S102
                    fn = ns["solve"]
                    va = [float(fn("reg_a", i)) for i in idxs]
                    vb = [float(fn("reg_b", i)) for i in idxs]
                except Exception as exc:  # noqa: BLE001
                    return ProbeOutput({}, cost=0.1, invalid=True, fail_reason=f"{type(exc).__name__}: {exc}")
                ma = sum(va) / len(va)
                mb = sum(vb) / len(vb)
                prev_cpu = float(state.scratch.get("eval_cpu_s", 0.0)) + self._eval_s * share
                state.scratch["eval_cpu_s"] = prev_cpu
                items = state.scratch.setdefault("items", {})
                for i, val in zip(idxs, va):
                    items[f"reg_a_{i}"] = val
                for i, val in zip(idxs, vb):
                    items[f"reg_b_{i}"] = val
                meta: dict[str, Any] = {
                    "eval_cpu_s": prev_cpu,
                    f"{stage}_regimes": {"reg_a": ma, "reg_b": mb},
                }
                if stage == "shard_3":
                    all_a = [items[f"reg_a_{i}"] for i in range(6)]
                    all_b = [items[f"reg_b_{i}"] for i in range(6)]
                    meta["regime_means"] = {
                        "reg_a": sum(all_a) / len(all_a),
                        "reg_b": sum(all_b) / len(all_b),
                    }
                    meta["item_scores"] = dict(items)
                return ProbeOutput({stage: 0.5 * (ma + mb)}, cost=float(len(idxs) * 2), meta=meta)

            return _fn

        probes = [
            Probe("shard_1", fn=_make_shard("shard_1", [0, 1], 1.0 / 3.0), cost_prior=4.0, shard_weight=1.0 / 3.0),
            Probe(
                "shard_2",
                fn=_make_shard("shard_2", [2, 3], 1.0 / 3.0),
                cost_prior=4.0,
                shard_weight=1.0 / 3.0,
                depends_on=("shard_1",),
            ),
            Probe(
                "shard_3",
                fn=_make_shard("shard_3", [4, 5], 1.0 / 3.0),
                cost_prior=4.0,
                shard_weight=1.0 / 3.0,
                depends_on=("shard_2",),
            ),
        ]
        policy = AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=2),
            min_warmup=6,
            audit_rate=0.0,
            score_bounds=(0.0, 100.0),
            exit_mode="expected_value",
            ev_ratio=ev_ratio,
        )
        se = SpecEval(probes, policy=policy, seed=seed)
        pairs: list[tuple[CandidateRecord, CascadeResult]] = []
        for s in seeds:
            se.add_record(
                EvaluationRecord(
                    candidate_id=s.cid,
                    context=str(s.extra.get("family") or "seed"),
                    features={"shard_1": float(s.score or 0.0), "shard_2": float(s.score or 0.0), "shard_3": float(s.score or 0.0)},
                    probe_scalars={"shard_1": float(s.score or 0.0), "shard_2": float(s.score or 0.0), "shard_3": float(s.score or 0.0)},
                    probe_costs={"shard_1": 4.0, "shard_2": 4.0, "shard_3": 4.0},
                    target_score=float(s.score or 0.0),
                    probe_order=["shard_1", "shard_2", "shard_3"],
                ),
                include_in_stats=False,
                update_costs=False,
            )
            cr = CascadeResult(
                candidate_id=s.cid,
                context=None,
                score=float(s.score or 0.0),
                predicted_score=float(s.score or 0.0),
                lcb=float(s.score or 0.0),
                ucb=float(s.score or 0.0),
                threshold=float(s.score or 0.0),
                exited_early=False,
                accepted_early=False,
                hard_failed=False,
                audited=False,
                would_have_exited_at=None,
                exit_stage=None,
                exit_reason="seed",
                total_cost=12.0,
                full_cost_estimate=12.0,
                cost_saved=0.0,
                features={"shard_1": float(s.score or 0.0), "shard_2": float(s.score or 0.0), "shard_3": float(s.score or 0.0)},
                probe_scalars={"shard_1": float(s.score or 0.0), "shard_2": float(s.score or 0.0), "shard_3": float(s.score or 0.0)},
                probe_order=["shard_1", "shard_2", "shard_3"],
                steps=[],
                meta={
                    "eval_cpu_s": 0.0,
                    "regime_means": dict(s.regime_scores),
                    "shard_1_regimes": dict(s.regime_scores),
                    "shard_2_regimes": dict(s.regime_scores),
                    "item_scores": dict(s.item_scores),
                    "extra": dict(s.extra),
                },
                invalid=False,
            )
            pairs.append((s, cr))
        return se, pairs


def _make_mock_llm(
    *,
    first_build_invalid: bool = False,
    seen: dict[str, Any] | None = None,
    cycle0_choice: str = "deductive",
):
    state = {"build_calls": 0, "evo_calls": 0, "synth_calls": 0, "diag_calls": 0}

    def mock_llm(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
        if "CYCLE-0 SEARCH BACKBONE CLASSIFICATION" in user_prompt:
            if seen is not None:
                seen["cycle0_calls"] = seen.get("cycle0_calls", 0) + 1
            return (
                "```json\n"
                + json.dumps(
                    {
                        "backbone": cycle0_choice,
                        "confidence": "high",
                        "reason": f"Mock Cycle-0 router picked {cycle0_choice}.",
                    }
                )
                + "\n```"
            )

        if "STEP 1" in user_prompt or "PROPOSE COMPETING ARCHITECTURES" in user_prompt or "TASK:\nPropose exactly" in user_prompt:
            cruc = "CRUCIBLE" in user_prompt
            cls = "rival_paradigm" if cruc else "incumbent_patch"
            hyps = [
                {
                    "claim": f"Separate dispatch for reg_b improves overall score ({i})",
                    "rationale": "Regime split unlocks reg_b headroom",
                    "target_regimes": ["reg_b"],
                    "exp_class": cls,
                    "diagnostic_plan": "Run paired A/B on reg_b",
                    "expected_gain": 12.0,
                    "p_success": 0.7,
                    "expected_diag_s": 1.0,
                }
                for i in range(1, 4)
            ]
            return "```json\n" + json.dumps({"hypotheses": hyps}) + "\n```"

        if (
            "DESIGN DIAGNOSTIC TEST" in user_prompt
            or "def run_experiment" in user_prompt
            or "DIAGNOSTIC" in user_prompt[:160]
        ):
            state["diag_calls"] += 1
            if seen is not None:
                seen["dedicated_diag_code_calls"] = state["diag_calls"]
            return (
                "```python\n"
                "RESULT = {\n"
                "    'paired_champ_mean': 70.0,\n"
                "    'paired_variant_mean': 86.0,\n"
                "    'paired_delta': 16.0,\n"
                "    'paired_regime_deltas': {'reg_a': 2.0, 'reg_b': 30.0},\n"
                "}\n"
                "```\n"
            )

        if "SYNTHESIZE" in user_prompt[:260]:
            state["synth_calls"] += 1
            if seen is not None and state["build_calls"] == 0:
                seen["synth_before_build"] = True
            return (
                "```json\n"
                + json.dumps(
                    {
                        "verdicts": [
                            {"hid": "H01", "verdict": "confirmed", "takeaway": "Separate reg_b dispatch adds +16"}
                        ],
                        "working_theory": {
                            "summary": "Separate dispatch for reg_a and reg_b unlocks +20 overall.",
                            "active_paradigm": "dual_router",
                            "domain_physics": [
                                {"id": "P1", "claim": "reg_a and reg_b have opposing optima", "scope": "all", "evidence": ["T01"]}
                            ],
                            "confirmed_laws": [
                                {"id": "L1", "claim": "routing reg_b separately lifts reg_b to 86+", "evidence": ["T01"]}
                            ],
                            "falsified_hypotheses": [],
                            "tested_paradigms": [
                                {"name": "dual_router", "best_score": 88.0, "strengths": "balanced", "ceiling": "untested"}
                            ],
                            "bottleneck_diagnosis": {"reg_b": "reg_b still trails reg_a"},
                            "design_principles": ["Dispatch reg_a and reg_b separately"],
                            "open_questions": ["Can both exceed 92?"],
                            "changelog": "Confirmed dual dispatch law L1.",
                        },
                    }
                )
                + "\n```"
            )

        if "POST-EVALUATION BUG FIX" in user_prompt or "Static validation failed" in user_prompt:
            if seen is not None:
                seen["bugfix_called"] = True
            return "```python\ndef solve(regime, idx):\n    return 92.0 if regime == 'reg_a' else 90.0\n```\n"

        if "DESIGN CLEAN-SLATE RIVAL" in user_prompt or "DESIGN" in user_prompt and "predicted_overall_delta" in user_prompt:
            state["build_calls"] += 1
            if first_build_invalid and state["build_calls"] == 1:
                body = "def solve(regime, idx):\n    return 1.0 / 0.0\n"
            else:
                bump = state["build_calls"] * 2.0
                body = f"def solve(regime, idx):\n    return {90.0 + bump} if regime == 'reg_a' else {86.0 + bump}\n"
            return (
                "```json\n"
                + json.dumps(
                    {
                        "parent_cid": "seed_a",
                        "paradigm_name": "dual_router",
                        "laws_used": ["P1", "L1"],
                        "hypothesis": "Dual regime dispatch from fresh theory",
                        "predicted_overall_delta": 16.0,
                        "predicted_regime_effects": {"reg_b": "+30"},
                    }
                )
                + "\n```\n```python\n"
                + body
                + "```\n"
            )

        state["evo_calls"] += 1
        k = state["evo_calls"]
        if "CHAMPION-HIDDEN EXPLORE" in user_prompt and seen is not None:
            assert "routing reg_b separately" not in user_prompt
            seen["explore_clean"] = True
        return (
            f"HYPOTHESIS: Evo candidate {k}\n```python\n"
            f"def solve(regime, idx):\n    return {91.0 + 0.5 * k} if regime == 'reg_a' else {89.0 + 0.5 * k}\n```\n"
        )

    return mock_llm


def test_public_exports_and_alias():
    assert epistemicevolution.EpistemicEvolution is specevolve.EpistemicEvolution is speceval.EpistemicEvolution
    assert epistemicevolution.EpistemicConfig is specevolve.EpistemicConfig is speceval.EpistemicConfig
    assert (
        epistemicevolution.EmpiricalDeductionEngine
        is specevolve.EmpiricalDeductionEngine
        is speceval.EmpiricalDeductionEngine
    )
    assert epistemicevolution.evaluate_via_speceval is specevolve.evaluate_via_speceval is speceval.evaluate_via_speceval
    assert epistemicevolution.__version__ == specevolve.__version__ == speceval.__version__ == "0.12.0"
    for forbidden in ("SpendGuard", "make_anthropic_llm_fn", "DEFAULT_PRICING", "DEFAULT_MODEL"):
        assert not hasattr(epistemicevolution, forbidden)
        assert not hasattr(specevolve, forbidden)
        assert not hasattr(speceval, forbidden)
    for cfg_cls in (EpistemicConfig, DeductionConfig):
        field_names = {f.name for f in fields(cfg_cls)}
        assert "api_cap_usd" not in field_names
        assert "max_llm_calls" in field_names
        assert "timeout_s" in field_names


def test_deductive_backbone_full_pipeline_bugfix_and_resume(tmp_path: Path):
    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=15.0)
    seen: dict[str, Any] = {}
    llm = _make_mock_llm(first_build_invalid=True, seen=seen)

    cfg = EpistemicConfig(
        max_cycles=3,
        batch_size=4,
        eval_cpu_budget_s=600.0,
        parallel_diagnostics=False,
        max_llm_workers=1,
        out_dir=tmp_path / "epistemic_deductive",
    )
    eng = EpistemicEvolution(adapter, llm, cfg, resume=False)
    summary = eng.run()

    assert summary["engine"] == "epistemic_evolution"
    assert summary["locked_backbone"] == "deductive"
    assert summary["backbone_source"] == "cycle0_llm+cycle1_verified"
    assert summary["cycle0_backbone"] == "deductive"
    assert seen.get("cycle0_calls") == 1
    assert summary["cal_ratio"] == pytest.approx(3.0 * 1.0 / 15.0, abs=0.05)
    assert seen.get("dedicated_diag_code_calls", 0) >= 2
    assert seen.get("synth_before_build") is True
    assert seen.get("bugfix_called") is True
    assert summary["n_bugfix_reruns"] == 1
    assert summary["best_dev"] >= 90.0
    assert summary["llm_calls"] > 0
    assert "total_api_usd" not in summary

    cfg2 = EpistemicConfig(
        max_cycles=4,
        batch_size=4,
        eval_cpu_budget_s=600.0,
        parallel_diagnostics=False,
        max_llm_workers=1,
        out_dir=cfg.out_dir,
    )
    eng2 = EpistemicEvolution(adapter, llm, cfg2, resume=True)
    assert eng2.cycle_idx == 3
    assert eng2.locked_backbone == "deductive"
    summary2 = eng2.run()
    assert summary2["cycles_completed"] == 4


def test_evolutionary_backbone_locks_permanently_and_caps_stall_crucibles(tmp_path: Path):
    adapter = _ToyTwoRegimeAdapter(diag_s=3.5, eval_s=12.0)
    seen: dict[str, Any] = {}
    llm = _make_mock_llm(first_build_invalid=False, seen=seen)

    cfg = EpistemicConfig(
        max_cycles=3,
        batch_size=4,
        eval_cpu_budget_s=480.0,
        parallel_diagnostics=False,
        max_llm_workers=1,
        out_dir=tmp_path / "epistemic_evolutionary",
    )
    eng = EpistemicEvolution(adapter, llm, cfg, resume=False)
    r1 = eng.run_cycle()
    assert r1["backbone"] == "evolutionary"
    assert eng.locked_backbone == "evolutionary"
    # Cycle-0 picked deductive, but empirical Cycle-1 timing backstop overrode it to evolutionary
    assert eng.backbone_source == "cycle1_timing_override"

    # Slow later evaluations must NOT flip the locked stationary backbone back to deductive
    adapter._eval_s = 45.0
    r2 = eng.run_cycle()
    assert eng.locked_backbone == "evolutionary"
    assert r2["mode"] in ("evo_batch", "evo_crossover")
    assert seen.get("explore_clean") is True

    # Stall crucibles stay capped below 10% diagnostic budget share
    eng.evals_since_global_best = 10
    eng.cycle_idx = 5
    eng.ed.total_diagnostic_cpu_s = 50.0
    r3 = eng.run_cycle()
    assert r3["mode"] in ("evo_batch", "evo_crossover")


def test_specialist_gated_cascade_prunes_duds_and_rescues_specialists():
    executed_probes: list[tuple[str, str]] = []

    def _make_probe(stage: str, cost: float):
        def _fn(code: str, state: Any) -> ProbeOutput:
            executed_probes.append((state.candidate_id, stage))
            spec = json.loads(code)
            if stage == "smoke_check":
                return ProbeOutput({"smoke_ok": 1.0}, cost=0.01)
            reg_map = spec[stage]
            mean_val = sum(reg_map.values()) / len(reg_map)
            meta: dict[str, Any] = {f"{stage}_regimes": dict(reg_map)}
            if stage == "shard_3":
                meta["regime_means"] = dict(spec["full"])
            return ProbeOutput({stage: float(mean_val)}, cost=cost, meta=meta)

        return _fn

    probes = [
        Probe("smoke_check", fn=_make_probe("smoke_check", 0.01), cost_prior=0.01, is_validation=True),
        Probe("shard_1", fn=_make_probe("shard_1", 10.0), cost_prior=10.0, shard_weight=0.1, depends_on=("smoke_check",)),
        Probe("shard_2", fn=_make_probe("shard_2", 20.0), cost_prior=20.0, shard_weight=0.2, depends_on=("shard_1",)),
        Probe("shard_3", fn=_make_probe("shard_3", 70.0), cost_prior=70.0, shard_weight=0.7, depends_on=("shard_2",)),
    ]
    policy = AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=4),
        min_warmup=10,
        audit_rate=0.0,
        score_bounds=(0.0, 100.0),
        exit_mode="expected_value",
        ev_ratio=0.25,
    )
    se = SpecEval(probes, policy=policy, seed=42)
    for i in range(24):
        sc = 70.0 + (i % 16)
        se.add_record(
            EvaluationRecord(
                candidate_id=f"warm_{i}",
                context="seed",
                features={"smoke_ok": 1.0, "shard_1": sc, "shard_2": sc, "shard_3": sc},
                probe_scalars={"shard_1": sc, "shard_2": sc, "shard_3": sc},
                probe_costs={"smoke_check": 0.01, "shard_1": 10.0, "shard_2": 20.0, "shard_3": 70.0},
                target_score=sc,
                probe_order=["smoke_check", "shard_1", "shard_2", "shard_3"],
            ),
            include_in_stats=False,
            update_costs=False,
        )

    elites = {
        "shard_1": {"rA": 80.0, "rB": 80.0},
        "shard_2": {"rA": 80.0, "rB": 80.0},
    }

    # Case A: Dud Crucible pruned at shard_1
    res_dud = evaluate_via_speceval(
        se,
        json.dumps(
            {
                "shard_1": {"rA": 60.0, "rB": 60.0},
                "shard_2": {"rA": 60.0, "rB": 60.0},
                "shard_3": {"rA": 60.0, "rB": 60.0},
                "full": {"rA": 60.0, "rB": 60.0},
            }
        ),
        candidate_id="cruc_dud",
        force_full_eval=True,
        specialist_shard_elites=elites,
    )
    assert res_dud.exited_early is True
    assert res_dud.exit_stage == "shard_1"
    assert ("cruc_dud", "shard_2") not in executed_probes

    # Case B: Stage-1 fluke rescued to shard_2, then pruned before shard_3
    res_fluke = evaluate_via_speceval(
        se,
        json.dumps(
            {
                "shard_1": {"rA": 81.0, "rB": 40.0},
                "shard_2": {"rA": 72.0, "rB": 42.0},
                "shard_3": {"rA": 70.0, "rB": 40.0},
                "full": {"rA": 71.0, "rB": 41.0},
            }
        ),
        candidate_id="cruc_fluke",
        force_full_eval=True,
        specialist_shard_elites=elites,
    )
    assert res_fluke.exited_early is True
    assert res_fluke.exit_stage == "shard_2"
    assert ("cruc_fluke", "shard_2") in executed_probes
    assert ("cruc_fluke", "shard_3") not in executed_probes

    # Case C: True regime specialist rescued through shard_3
    res_spec = evaluate_via_speceval(
        se,
        json.dumps(
            {
                "shard_1": {"rA": 95.0, "rB": 35.0},
                "shard_2": {"rA": 94.0, "rB": 36.0},
                "shard_3": {"rA": 93.0, "rB": 37.0},
                "full": {"rA": 93.5, "rB": 36.5},
            }
        ),
        candidate_id="cruc_spec",
        force_full_eval=True,
        specialist_shard_elites=elites,
    )
    assert res_spec.exited_early is False
    assert res_spec.score == pytest.approx(65.0, abs=0.05)
    assert res_spec.meta.get("specialist_rescued") is True
    assert ("cruc_spec", "shard_3") in executed_probes


def test_runtime_efficiency_note_and_fallback_builder():
    log_uniform = ExperimentLog(regime_names=["r1"])
    log_uniform.candidates = [
        CandidateRecord(cid="seed_0", round_idx=0, code="", score=55.0, regime_scores={"r1": 55.0}),
        CandidateRecord(cid="ed_r01", round_idx=1, code="", score=57.0, regime_scores={"r1": 57.0}, eval_cpu_s=8.8),
        CandidateRecord(cid="ed_r02", round_idx=2, code="", score=59.0, regime_scores={"r1": 59.0}, eval_cpu_s=9.1),
    ]
    sb_u = log_uniform.render_scoreboard(remaining_budget_s=600.0, total_budget_s=720.0)
    assert "eval=9.1s" in sb_u
    assert "RUNTIME EFFICIENCY NOTE" not in sb_u

    log_bloat = ExperimentLog(regime_names=["r1"])
    log_bloat.candidates = [
        CandidateRecord(cid="seed_0", round_idx=0, code="", score=67.8, regime_scores={"r1": 67.8}),
        CandidateRecord(cid="ed_r02", round_idx=2, code="", score=68.4, regime_scores={"r1": 68.4}, eval_cpu_s=12.8),
        CandidateRecord(cid="ed_r04", round_idx=4, code="", score=72.1, regime_scores={"r1": 72.1}, eval_cpu_s=35.8),
    ]
    sb_b = log_bloat.render_scoreboard(remaining_budget_s=426.0, total_budget_s=600.0)
    assert "RUNTIME EFFICIENCY NOTE" in sb_b
    assert "2.8x slower" in sb_b

    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=2.0)
    se, pairs = build_fallback_speceval(adapter, adapter.seed_candidates(), seed=42)
    assert len(pairs) == 2
    res = evaluate_via_speceval(se, adapter.seed_candidates()[0].code, candidate_id="fb_1")
    assert res.score == pytest.approx(70.0)


def test_paradigm_switch_resets_crossed_specialists(tmp_path: Path):
    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=15.0)
    llm = _make_mock_llm(first_build_invalid=False)
    cfg = EpistemicConfig(
        max_cycles=4,
        batch_size=4,
        eval_cpu_budget_s=600.0,
        parallel_diagnostics=False,
        max_llm_workers=1,
        out_dir=tmp_path / "epistemic_switch_reset",
    )
    eng = EpistemicEvolution(adapter, llm, cfg, resume=False)

    eng.crossed_specialist_cids.update(eng.seed_cids)
    eng.gen0_crossovers_done = cfg.max_gen0_specialist_crossovers
    assert eng._best_uncrossed_specialist(allow_seeds=True) is None

    res = eng._run_full_ed_round(force_crucible=True, crucible_reason_override="test_switch")
    assert res["paradigm_switched"] is True
    assert eng.crossed_specialist_cids == set()
    assert eng.gen0_crossovers_done == 0


def test_cycle0_evolutionary_lock_skips_calibration_probes_with_zero_diag_cost(tmp_path: Path):
    """When Cycle-0 picks evolutionary, Cycle 1 runs SpecEvolve immediately with 0 diagnostic probes."""
    adapter = _ToyTwoRegimeAdapter(diag_s=5.0, eval_s=10.0)
    seen: dict[str, Any] = {}
    llm = _make_mock_llm(seen=seen, cycle0_choice="evolutionary")

    cfg = EpistemicConfig(
        max_cycles=2,
        batch_size=4,
        eval_cpu_budget_s=480.0,
        parallel_diagnostics=False,
        max_llm_workers=1,
        out_dir=tmp_path / "cycle0_evo",
    )
    eng = EpistemicEvolution(adapter, llm, cfg, resume=False)
    assert eng._concise_theory_header(hide_champion=False) == ""
    r1 = eng.run_cycle()
    assert r1["backbone"] == "evolutionary"
    assert r1["mode"] == "evo_batch"
    assert r1["n_diags"] == 0
    assert eng.backbone_source == "cycle0_llm"
    assert eng.ed.total_diagnostic_cpu_s == 0.0
    assert seen.get("cycle0_calls") == 1
    assert seen.get("dedicated_diag_code_calls", 0) == 0


def test_backbone_mode_config_overrides_and_timing_only(tmp_path: Path):
    """Explicit backbone_mode overrides skip Cycle-0 LLM call; timing_only uses Cycle-1 ratio directly."""
    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=15.0)
    seen: dict[str, Any] = {}
    llm = _make_mock_llm(seen=seen, cycle0_choice="evolutionary")

    eng_cfg = EpistemicEvolution(
        adapter,
        llm,
        EpistemicConfig(
            max_cycles=1,
            backbone_mode="evolutionary",
            parallel_diagnostics=False,
            max_llm_workers=1,
            out_dir=tmp_path / "explicit_evo",
        ),
        resume=False,
    )
    assert eng_cfg.locked_backbone == "evolutionary"
    assert eng_cfg.backbone_source == "config"
    r1 = eng_cfg.run_cycle()
    assert r1["mode"] == "evo_batch"
    assert seen.get("cycle0_calls", 0) == 0

    eng_timing = EpistemicEvolution(
        adapter,
        llm,
        EpistemicConfig(
            max_cycles=1,
            backbone_mode="timing_only",
            parallel_diagnostics=False,
            max_llm_workers=1,
            out_dir=tmp_path / "timing_only",
        ),
        resume=False,
    )
    r2 = eng_timing.run_cycle()
    assert r2["backbone"] == "deductive"
    assert eng_timing.backbone_source == "cycle1_timing"
    assert seen.get("cycle0_calls", 0) == 0


def test_provider_agnostic_limits_stop_cleanly(tmp_path: Path):
    """max_llm_calls (even under concurrent workers) and timeout_s stop runs cleanly."""
    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=15.0)
    llm = _make_mock_llm(cycle0_choice="evolutionary")

    eng_calls = EpistemicEvolution(
        adapter,
        llm,
        EpistemicConfig(
            max_cycles=10,
            batch_size=4,
            max_llm_calls=3,
            max_llm_workers=4,
            backbone_mode="evolutionary",
            parallel_diagnostics=False,
            out_dir=tmp_path / "call_limit",
        ),
        resume=False,
    )
    res_calls = eng_calls.run()
    assert res_calls["stopped_reason"] == "llm_call_limit_reached"
    assert res_calls["llm_calls"] == 3

    eng_timeout = EpistemicEvolution(
        adapter,
        llm,
        EpistemicConfig(
            max_cycles=10,
            timeout_s=0.0,
            backbone_mode="evolutionary",
            parallel_diagnostics=False,
            max_llm_workers=1,
            out_dir=tmp_path / "timeout_limit",
        ),
        resume=False,
    )
    res_timeout = eng_timeout.run()
    assert res_timeout["stopped_reason"] == "timeout_reached"
    assert res_timeout["cycles_completed"] == 0


def test_cycle0_prompt_reports_total_limits_and_starter_eval_time(tmp_path: Path):
    """Cycle-0 classifier prompt labels total-run limits explicitly and reports starter eval time."""
    adapter = _ToyTwoRegimeAdapter(diag_s=1.0, eval_s=15.0)
    orig_seeds = adapter.seed_candidates

    def _timed_seeds() -> list[CandidateRecord]:
        seeds = orig_seeds()
        for s in seeds:
            s.eval_cpu_s = 7.5
        return seeds

    adapter.seed_candidates = _timed_seeds  # type: ignore[method-assign]
    captured: list[str] = []

    def _capturing_llm(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
        captured.append(user_prompt)
        return '```json\n{"backbone": "evolutionary", "confidence": "high", "reason": "tight wall timeout"}\n```'

    eng = EpistemicEvolution(
        adapter,
        _capturing_llm,
        EpistemicConfig(
            eval_cpu_budget_s=600.0,
            max_llm_calls=30,
            timeout_s=180.0,
            out_dir=tmp_path / "cycle0_prompt_check",
        ),
        resume=False,
    )
    out = eng.classify_domain_backbone()
    assert out["backbone"] == "evolutionary"
    assert len(captured) == 1
    p = captured[0]
    assert "median starter full-eval time 7.50s" in p
    assert "total_run_compute_budget=600s" in p
    assert "total_run_max_llm_calls=30" in p
    assert "total_run_wall_timeout=180s" in p
    assert "$" not in p
