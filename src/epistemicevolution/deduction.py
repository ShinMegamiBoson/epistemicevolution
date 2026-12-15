"""Empirical Deduction Mode: Hypothesis -> Diagnostic Experiment -> Working Theory -> Iteration -> Fitness Loop.

Instead of treating program/algorithm search purely as stateless black-box optimization,
this engine runs an explicit scientific loop:

  1. Propose falsifiable mechanistic hypotheses from the current Working Theory and full Experiment Log.
  2. Design and execute controlled diagnostic test cases (profiles, ablations, counterfactuals,
     schedule/behavior inspections, synthetic edge cases) against DEV data in a sandboxed subprocess.
  3. Synthesize the entire Experiment Log + new diagnostic results into an updated Working Theory
     (carried over and refined round by round with persistent law/falsification IDs and prediction audits).
  4. Design a principled candidate iteration grounded in the Working Theory, with pre-registered
     quantitative predictions (overall + per-regime).
  5. Evaluate candidate fitness on the real benchmark (optionally via SpecEval's conformal cascade),
     log predicted-vs-actual outcomes into the Experiment Log, and loop.

Domain-agnostic core: plug in any benchmark via `DomainAdapter`.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ReplyCutOff(RuntimeError):
    """Raised by a caller's LLM callback when a reply is cut off before finishing."""


class _LLMCallLimitReached(RuntimeError):
    """Another worker may consume the last call between a budget check and dispatch."""


LLMFn = Callable[[str, str, str], str]
"""Provider-agnostic LLM callback: ``(user_prompt, system_prompt, effort) -> response_text``."""

_SKILL_OUTPUT = (
    "Return a single fenced ```json SkillDeck block with modular advisory cards. "
    "Do not alter the frozen harness. Include the complete deck and no other prose."
)


def _skill_repair_prompt(error: str, previous: str) -> str:
    return f"Repair the advisory deck. {error}\n\nPrevious reply:\n{previous}\n\n{_SKILL_OUTPUT}"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CandidateRecord:
    cid: str
    round_idx: int
    code: str
    score: float | None
    regime_scores: dict[str, float] = field(default_factory=dict)
    item_scores: dict[str, float] = field(default_factory=dict)
    parent_cid: str | None = None
    hypothesis: str = ""
    laws_used: list[str] = field(default_factory=list)
    predicted_overall_delta: float | None = None
    predicted_regime_effects: dict[str, str] = field(default_factory=dict)
    actual_overall_delta: float | None = None
    actual_regime_deltas: dict[str, float] = field(default_factory=dict)
    exited_early: bool = False
    exit_stage: str | None = None
    exit_reason: str | None = None
    predicted_score: float | None = None
    invalid: bool = False
    error: str | None = None
    eval_cpu_s: float = 0.0
    eval_items_used: int = 0
    failure_traces: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_journal_dict(self, *, include_item_scores: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_item_scores:
            d["item_scores"] = {}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateRecord:
        return cls(
            cid=str(d["cid"]),
            round_idx=int(d.get("round_idx", 0)),
            code=str(d.get("code", "")),
            score=float(d["score"]) if d.get("score") is not None else None,
            regime_scores={str(k): float(v) for k, v in (d.get("regime_scores") or {}).items()},
            item_scores={str(k): float(v) for k, v in (d.get("item_scores") or {}).items()},
            parent_cid=str(d["parent_cid"]) if d.get("parent_cid") else None,
            hypothesis=str(d.get("hypothesis", "")),
            laws_used=[str(x) for x in (d.get("laws_used") or [])],
            predicted_overall_delta=(
                float(d["predicted_overall_delta"]) if d.get("predicted_overall_delta") is not None else None
            ),
            predicted_regime_effects={str(k): str(v) for k, v in (d.get("predicted_regime_effects") or {}).items()},
            actual_overall_delta=(
                float(d["actual_overall_delta"]) if d.get("actual_overall_delta") is not None else None
            ),
            actual_regime_deltas={str(k): float(v) for k, v in (d.get("actual_regime_deltas") or {}).items()},
            exited_early=bool(d.get("exited_early", False)),
            exit_stage=str(d["exit_stage"]) if d.get("exit_stage") else None,
            exit_reason=str(d["exit_reason"]) if d.get("exit_reason") else None,
            predicted_score=float(d["predicted_score"]) if d.get("predicted_score") is not None else None,
            invalid=bool(d.get("invalid", False)),
            error=str(d["error"]) if d.get("error") else None,
            eval_cpu_s=float(d.get("eval_cpu_s", 0.0)),
            eval_items_used=int(d.get("eval_items_used", 0)),
            failure_traces=[str(x) for x in (d.get("failure_traces") or [])],
            extra=dict(d.get("extra") or {}),
        )


@dataclass
class Hypothesis:
    hid: str
    round_idx: int
    target_regimes: list[str]
    claim: str
    falsifiable_prediction: str
    proposed_test_idea: str
    kind: str = "intervention"
    estimated_upside: str = ""
    exp_class: str = "incumbent_patch"
    predicted_regime_deltas: dict[str, float] = field(default_factory=dict)
    decision_fork: str = ""
    ev_score: float = 0.0
    ev_breakdown: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    verdict_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Hypothesis:
        prd_raw = d.get("predicted_regime_deltas") or {}
        prd: dict[str, float] = {}
        if isinstance(prd_raw, dict):
            for k, v in prd_raw.items():
                try:
                    prd[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        return cls(
            hid=str(d["hid"]),
            round_idx=int(d.get("round_idx", 0)),
            target_regimes=[str(x) for x in (d.get("target_regimes") or [])],
            claim=str(d.get("claim", "")),
            falsifiable_prediction=str(d.get("falsifiable_prediction", "")),
            proposed_test_idea=str(d.get("proposed_test_idea", "")),
            kind=str(d.get("kind", "intervention")),
            estimated_upside=str(d.get("estimated_upside", "")),
            exp_class=str(d.get("exp_class", "incumbent_patch")),
            predicted_regime_deltas=prd,
            decision_fork=str(d.get("decision_fork", "")),
            ev_score=float(d.get("ev_score", 0.0) or 0.0),
            ev_breakdown=dict(d.get("ev_breakdown") or {}),
            status=str(d.get("status", "pending")),
            verdict_note=str(d.get("verdict_note", "")),
        )


@dataclass
class DiagnosticRun:
    tid: str
    round_idx: int
    hid: str
    method: str
    code: str
    ok: bool
    result: Any = None
    stdout: str = ""
    error: str | None = None
    elapsed_s: float = 0.0
    repaired: bool = False
    takeaway: str = ""
    exp_class: str = ""
    paired_champ_mean: float | None = None
    paired_variant_mean: float | None = None
    paired_delta: float | None = None
    paired_regime_deltas: dict[str, float] = field(default_factory=dict)
    implied_overall_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DiagnosticRun:
        prd_raw = d.get("paired_regime_deltas") or {}
        prd: dict[str, float] = {}
        if isinstance(prd_raw, dict):
            for k, v in prd_raw.items():
                try:
                    prd[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        return cls(
            tid=str(d["tid"]),
            round_idx=int(d.get("round_idx", 0)),
            hid=str(d.get("hid", "")),
            method=str(d.get("method", "")),
            code=str(d.get("code", "")),
            ok=bool(d.get("ok", False)),
            result=d.get("result"),
            stdout=str(d.get("stdout", "")),
            error=str(d["error"]) if d.get("error") else None,
            elapsed_s=float(d.get("elapsed_s", 0.0)),
            repaired=bool(d.get("repaired", False)),
            takeaway=str(d.get("takeaway", "")),
            exp_class=str(d.get("exp_class", "")),
            paired_champ_mean=float(d["paired_champ_mean"]) if d.get("paired_champ_mean") is not None else None,
            paired_variant_mean=float(d["paired_variant_mean"]) if d.get("paired_variant_mean") is not None else None,
            paired_delta=float(d["paired_delta"]) if d.get("paired_delta") is not None else None,
            paired_regime_deltas=prd,
            implied_overall_delta=float(d["implied_overall_delta"]) if d.get("implied_overall_delta") is not None else None,
        )


@dataclass
class WorkingTheory:
    version: int
    round_idx: int
    changelog: str
    summary: str
    domain_physics: list[dict[str, Any]] = field(default_factory=list)
    active_paradigm: str = ""
    tested_paradigms: list[dict[str, Any]] = field(default_factory=list)
    confirmed_laws: list[dict[str, Any]] = field(default_factory=list)
    falsified_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    bottleneck_diagnosis: dict[str, str] = field(default_factory=dict)
    prediction_audit: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    design_principles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorkingTheory:
        return cls(
            version=int(d.get("version", 0)),
            round_idx=int(d.get("round_idx", 0)),
            changelog=str(d.get("changelog", "")),
            summary=str(d.get("summary", "")),
            domain_physics=[dict(x) for x in (d.get("domain_physics") or []) if isinstance(x, dict)],
            active_paradigm=str(d.get("active_paradigm", "")),
            tested_paradigms=[dict(x) for x in (d.get("tested_paradigms") or []) if isinstance(x, dict)],
            confirmed_laws=[dict(x) for x in (d.get("confirmed_laws") or []) if isinstance(x, dict)],
            falsified_hypotheses=[dict(x) for x in (d.get("falsified_hypotheses") or []) if isinstance(x, dict)],
            bottleneck_diagnosis={str(k): str(v) for k, v in (d.get("bottleneck_diagnosis") or {}).items()},
            prediction_audit=[str(x) for x in (d.get("prediction_audit") or [])],
            open_questions=[str(x) for x in (d.get("open_questions") or [])],
            design_principles=[str(x) for x in (d.get("design_principles") or [])],
        )

    def to_markdown(self) -> str:
        lines = [
            f"# Working Theory v{self.version} (after Round {self.round_idx})",
            "",
            f"**What changed:** {self.changelog}",
        ]
        if self.active_paradigm:
            lines.append(f"**Active paradigm:** {self.active_paradigm}")
        lines.extend(["", "## Core Mental Model", self.summary, "", "## Layer 1: Domain Physics (Algorithm-Agnostic Problem Truths)"])
        if self.domain_physics:
            for p in self.domain_physics:
                pid = p.get("id", "P?")
                claim = p.get("claim", "")
                scope = p.get("scope", "")
                ev = p.get("evidence", "")
                bits = [b for b in (f"scope={scope}" if scope else "", f"evidence={ev}" if ev else "") if b]
                suffix = f" ({'; '.join(bits)})" if bits else ""
                lines.append(f"- **{pid}:** {claim}{suffix}")
        else:
            lines.append("- _(Not yet separated from active-paradigm laws; populate invariant problem facts here.)_")

        lines.extend(["", "## Tested Paradigms Ledger (Architectures Explored So Far)"])
        if self.tested_paradigms:
            for tp in self.tested_paradigms:
                nm = tp.get("name", "unnamed")
                sc = tp.get("best_score", "N/A")
                cid = tp.get("best_cid", "")
                ceil = tp.get("apparent_ceiling", "")
                st = tp.get("strengths", "")
                lines.append(f"- **`{nm}`** (best={sc} via {cid}): strengths={st} | ceiling/limit={ceil}")
        else:
            lines.append("- _(Only incumbent lineage explored so far.)_")

        lines.extend(["", "## Layer 2: Active Paradigm Laws (Scoped to Current Architecture)"])
        if self.confirmed_laws:
            for law in self.confirmed_laws:
                lid = law.get("id", "L?")
                claim = law.get("claim", "")
                ev = law.get("evidence", "")
                scope = law.get("scope", "")
                eff = law.get("effect_size", "")
                bits = [b for b in (f"effect={eff}" if eff else "", f"scope={scope}" if scope else "", f"evidence={ev}" if ev else "") if b]
                suffix = f" ({'; '.join(bits)})" if bits else ""
                lines.append(f"- **{lid}:** {claim}{suffix}")
        else:
            lines.append("- _(None confirmed yet — awaiting first controlled experiments.)_")

        lines.extend(["", "## Layer 2: Active Paradigm Dead Ends (Scoped to Current Architecture — Revisit Freely in New Paradigms)"])
        if self.falsified_hypotheses:
            for fh in self.falsified_hypotheses:
                fid = fh.get("id", "F?")
                claim = fh.get("claim", "")
                why = fh.get("why_failed", "")
                ev = fh.get("evidence", "")
                rev = fh.get("revisit_condition", "")
                extra = f" Why: {why}." if why else ""
                ev_txt = f" Evidence: {ev}." if ev else ""
                rev_txt = f" Revisit only if: {rev}" if rev else ""
                lines.append(f"- **{fid}:** {claim}.{extra}{ev_txt}{rev_txt}")
        else:
            lines.append("- _(None falsified yet.)_")

        lines.extend(["", "## Per-Regime Bottleneck Diagnosis"])
        if self.bottleneck_diagnosis:
            for reg, diag in self.bottleneck_diagnosis.items():
                lines.append(f"- **`{reg}`:** {diag}")
        else:
            lines.append("- _(No per-regime measurements yet.)_")

        if self.prediction_audit:
            lines.extend(["", "## Prediction Audit (Recent Predicted vs. Actual)"])
            for item in self.prediction_audit:
                lines.append(f"- {item}")

        lines.extend(["", "## Open Questions for Next Experiments"])
        if self.open_questions:
            for q in self.open_questions:
                lines.append(f"- {q}")
        else:
            lines.append("- _(None listed.)_")

        lines.extend(["", "## Current Design Principles"])
        if self.design_principles:
            for p in self.design_principles:
                lines.append(f"- {p}")
        else:
            lines.append("- _(None yet.)_")

        return "\n".join(lines).strip() + "\n"

    def to_crucible_markdown(self, champ: CandidateRecord | None) -> str:
        """Render an anti-anchored view for Rival-Paradigm Crucible rounds:
        keeps Domain Physics, Per-Regime Bottlenecks, and Tested Paradigms, while INTENTIONALLY
        omitting incumbent source code and incumbent-scoped dead ends (F#)."""
        lines = [
            f"# Crucible Brief (from Working Theory v{self.version}, Round {self.round_idx})",
            "",
            "## Incumbent Paradigm to Beat (Source Code Intentionally Hidden)",
        ]
        if champ is not None:
            reg_txt = ", ".join(f"{k}={v:.2f}" for k, v in champ.regime_scores.items())
            lines.append(
                f"- **Incumbent:** `{champ.cid}` | overall={champ.score:.2f} | "
                f"paradigm={self.active_paradigm or 'unspecified'} | regimes: {{{reg_txt}}}"
            )
            lines.append(f"- **Why we are challenging it:** {self.summary[:450]}")
        lines.extend(["", "## Domain Physics (Algorithm-Agnostic Problem Facts — Carry Forward)"])
        if self.domain_physics:
            for p in self.domain_physics:
                lines.append(f"- **{p.get('id', 'P?')}:** {p.get('claim', '')} (scope={p.get('scope', '')}; evidence={p.get('evidence', '')})")
        else:
            lines.append("- _(See per-regime bottleneck measurements below; incumbent-scoped F# taboos are hidden so you can design freely from first principles.)_")

        lines.extend(["", "## Per-Regime Bottleneck & Headroom Diagnosis"])
        for reg, diag in self.bottleneck_diagnosis.items():
            lines.append(f"- **`{reg}`:** {diag}")

        lines.extend(["", "## Already-Tested Paradigms (Do NOT Repeat Identical Failed Families)"])
        if self.tested_paradigms:
            for tp in self.tested_paradigms:
                lines.append(
                    f"- **`{tp.get('name', 'unnamed')}`** (best={tp.get('best_score', 'N/A')} via {tp.get('best_cid', '')}): "
                    f"strengths={tp.get('strengths', '')} | ceiling/limit={tp.get('apparent_ceiling', '')}"
                )
        else:
            lines.append("- _(Only the incumbent architecture above has been deeply explored; clean-slate rivals are wide open.)_")
        return "\n".join(lines).strip() + "\n"


class DomainAdapter(Protocol):
    domain_name: str
    domain_system_prompt: str
    diagnostic_api_docs: str
    regime_names: tuple[str, ...]

    def seed_candidates(self) -> list[CandidateRecord]: ...

    def validate_candidate_code(self, code: str) -> str | None | tuple[bool, str]: ...

    def extract_candidate_code(self, text: str) -> str: ...

    def run_diagnostic(
        self,
        code: str,
        archive: list[CandidateRecord],
        *,
        timeout_s: float,
    ) -> tuple[bool, Any, str, str | None, float]: ...

    def evaluate_candidate(
        self,
        code: str,
        cid: str,
        archive: list[CandidateRecord],
        *,
        parent_cid: str | None,
    ) -> CandidateRecord: ...


@dataclass
class DeductionConfig:
    rounds: int = 6
    hypotheses_per_round: int = 3
    candidates_per_round: int = 1
    diagnostic_timeout_s: float = 15.0
    diagnostic_repair_retries: int = 2
    candidate_repair_retries: int = 2
    max_bugfix_retries: int = 2
    parallel_diagnostic_execution: bool = True
    crucible_cooldown: int = 2
    crucible_interval: int = 6
    crucible_rel_gain_floor: float = 0.08
    ev_prioritization: bool = False
    backlog_size: int = 7
    min_diagnostics_per_round: int = 2
    max_diagnostics_per_round: int = 4
    max_consecutive_eval_skips: int = 2
    score_upper_bound: float | None = None
    eval_cpu_budget_s: float | None = None
    max_llm_calls: int | None = None
    timeout_s: float | None = None
    max_workers: int = 3
    effort: str = "medium"
    synthesis_effort: str = "medium"
    out_dir: Path = field(default_factory=lambda: Path("deduction_run"))
    artifact_kind: str = "code"


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)```", flags=re.DOTALL)


def _iter_fenced_blocks(text: str) -> list[tuple[str, str]]:
    return [(lang.strip().lower(), body) for lang, body in _FENCE_RE.findall(text)]


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the best JSON object from an LLM response (handles fenced blocks and prose wrappers)."""
    blocks = _iter_fenced_blocks(text)
    for lang, body in reversed(blocks):
        if lang not in ("json", ""):
            continue
        s = body.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    # Fallback: scan outermost balanced braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON object from response (len={len(text)}): {text[:240]!r}")


def extract_python_block(text: str, required_symbol: str | None = None) -> str:
    blocks = [body for lang, body in _iter_fenced_blocks(text) if lang in ("python", "py", "")]
    if not blocks:
        return ""
    if required_symbol:
        for b in reversed(blocks):
            if required_symbol in b:
                return b.strip()
    return max(blocks, key=len).strip()


def _truncate_json(obj: Any, max_chars: int = 3200) -> str:
    try:
        s = json.dumps(obj, indent=2, sort_keys=True, default=str)
    except TypeError:
        s = repr(obj)
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n... [truncated]"


# ---------------------------------------------------------------------------
# Experiment Log
# ---------------------------------------------------------------------------


class ExperimentLog:
    def __init__(self, regime_names: tuple[str, ...]) -> None:
        self.regime_names = regime_names
        self.candidates: list[CandidateRecord] = []
        self.hypotheses: list[Hypothesis] = []
        self.diagnostics: list[DiagnosticRun] = []
        self.theories: list[WorkingTheory] = []

    def candidate_by_id(self, cid: str) -> CandidateRecord | None:
        for c in reversed(self.candidates):
            if c.cid == cid:
                return c
        return None

    def valid_candidates(self) -> list[CandidateRecord]:
        valid = [c for c in self.candidates if not c.invalid and not c.exited_early and c.score is not None]
        valid.sort(key=lambda c: float(c.score), reverse=True)  # type: ignore[arg-type]
        return valid

    def champion(self) -> CandidateRecord | None:
        v = self.valid_candidates()
        return v[0] if v else None

    def regime_leaders(self) -> dict[str, CandidateRecord]:
        leaders: dict[str, CandidateRecord] = {}
        valid = self.valid_candidates()
        for reg in self.regime_names:
            cands_with_reg = [c for c in valid if reg in c.regime_scores]
            if cands_with_reg:
                leaders[reg] = max(cands_with_reg, key=lambda c: c.regime_scores[reg])
        return leaders

    def current_theory(self) -> WorkingTheory:
        if not self.theories:
            raise RuntimeError("WorkingTheory has not been initialized")
        return self.theories[-1]

    def next_hid(self) -> str:
        return f"H{len(self.hypotheses) + 1:02d}"

    def next_tid(self) -> str:
        return f"T{len(self.diagnostics) + 1:02d}"

    def render_runtime_efficiency_note(
        self,
        *,
        remaining_budget_s: float | None = None,
        total_budget_s: float | None = None,
    ) -> str:
        """Surface wall-time bloat only when candidate eval runtime threatens search throughput."""
        evolved_full = [
            c
            for c in self.candidates
            if c.round_idx > 0
            and not c.invalid
            and not c.exited_early
            and c.score is not None
            and c.eval_cpu_s > 0.0
        ]
        if not evolved_full:
            return ""
        champ = self.champion()
        fastest = min(evolved_full, key=lambda c: float(c.eval_cpu_s))
        ref_cand = (
            champ
            if (champ is not None and champ.round_idx > 0 and champ.eval_cpu_s > 0.0)
            else evolved_full[-1]
        )
        ref_s = float(ref_cand.eval_cpu_s)
        fast_s = float(fastest.eval_cpu_s)
        slow_ratio = ref_s / max(fast_s, 1e-6)
        budget_share = (
            ref_s / float(total_budget_s)
            if (total_budget_s is not None and total_budget_s > 0.0)
            else 0.0
        )
        if slow_ratio < 1.8 and budget_share <= 0.075:
            return ""

        label = "Current champion" if ref_cand is champ else "Most recent solver"
        parts = [f"RUNTIME EFFICIENCY NOTE: {label} `{ref_cand.cid}` takes {ref_s:.1f}s per full evaluation"]
        if len(evolved_full) >= 2 and slow_ratio >= 1.8:
            parts.append(
                f" ({slow_ratio:.1f}x slower than fastest valid solver `{fastest.cid}` at {fast_s:.1f}s)"
            )
        elif budget_share > 0.075 and total_budget_s is not None:
            parts.append(
                f" ({100.0 * budget_share:.1f}% of the {total_budget_s:.0f}s compute budget per evaluation)"
            )
        parts.append(".")
        if remaining_budget_s is not None and remaining_budget_s > 0.0:
            est_cur = max(0, int(remaining_budget_s // max(ref_s, 0.1)))
            if len(evolved_full) >= 2 and slow_ratio >= 1.8:
                est_fast = max(0, int(remaining_budget_s // max(fast_s, 0.1)))
                parts.append(
                    f" Only ~{est_cur} full evaluations fit in the remaining {remaining_budget_s:.0f}s budget"
                    f" (vs ~{est_fast} at {fast_s:.1f}s/eval)."
                )
            else:
                parts.append(
                    f" Only ~{est_cur} full evaluations fit in the remaining {remaining_budget_s:.0f}s budget."
                )
        parts.append(
            " Keep hot inner loops O(1)/lean and eliminate redundant Python per-step overhead when upgrading or simplifying."
        )
        return "".join(parts)

    def render_scoreboard(
        self,
        *,
        remaining_budget_s: float | None = None,
        total_budget_s: float | None = None,
    ) -> str:
        valid = self.valid_candidates()
        lines = ["CURRENT FRONTIER (top 5 full-evaluated solvers):"]
        for c in valid[:5]:
            reg_txt = ", ".join(f"{r}={c.regime_scores[r]:.1f}" for r in self.regime_names if r in c.regime_scores)
            tag = "seed" if c.round_idx == 0 else f"r{c.round_idx:02d}"
            eval_txt = f" eval={c.eval_cpu_s:.1f}s" if (c.round_idx > 0 and c.eval_cpu_s > 0.0) else ""
            lines.append(f"  - {c.cid} ({tag}): overall={c.score:.2f}{eval_txt} | {reg_txt}")
        leaders = self.regime_leaders()
        if leaders:
            lines.append("PER-REGIME LEADERS (best achieved across archive):")
            champ = self.champion()
            for reg in self.regime_names:
                ldr = leaders.get(reg)
                if ldr is None:
                    continue
                champ_v = champ.regime_scores.get(reg) if champ else None
                gap_txt = f" (champ={champ_v:.1f}, gap={ldr.regime_scores[reg] - champ_v:+.1f})" if champ_v is not None else ""
                lines.append(f"  - {reg}: {ldr.regime_scores[reg]:.2f} by {ldr.cid} (overall={ldr.score:.2f}){gap_txt}")
        rt_note = self.render_runtime_efficiency_note(
            remaining_budget_s=remaining_budget_s,
            total_budget_s=total_budget_s,
        )
        if rt_note:
            lines.append(rt_note)
        return "\n".join(lines)

    def render_compact_ledger(
        self,
        *,
        max_hypotheses: int = 30,
        max_iters: int = 30,
        remaining_budget_s: float | None = None,
        total_budget_s: float | None = None,
    ) -> str:
        """Complete compact track record of hypotheses, diagnostic experiments, and ALL iterations (wins, regressions, exits)."""
        lines = [
            self.render_scoreboard(
                remaining_budget_s=remaining_budget_s,
                total_budget_s=total_budget_s,
            ),
            "",
        ]

        # Iterations track record (every evolved candidate, never dropping regressions or exits!)
        evolved = [c for c in self.candidates if c.round_idx > 0]
        lines.append(f"ITERATION TRACK RECORD ({len(evolved)} evaluated iterations):")
        if not evolved:
            lines.append("  (No evolved iterations evaluated yet.)")
        else:
            for c in evolved[-max_iters:]:
                if c.invalid:
                    outcome = f"INVALID ({c.error or 'crash'})"
                elif c.exited_early:
                    pred_txt = f"~{c.predicted_score:.2f}" if c.predicted_score is not None else "N/A"
                    outcome = f"EARLY_EXIT@{c.exit_stage} (pred={pred_txt}; {c.exit_reason or ''})"
                else:
                    delta_txt = f" (vs parent {c.parent_cid}: {c.actual_overall_delta:+.2f})" if c.actual_overall_delta is not None else ""
                    reg_d = ""
                    if c.actual_regime_deltas:
                        moved = sorted(c.actual_regime_deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
                        reg_d = " | reg_deltas: " + ", ".join(f"{k}={v:+.1f}" for k, v in moved)
                    outcome = f"overall={c.score:.2f}{delta_txt}{reg_d}"
                eval_str = f" | eval={c.eval_cpu_s:.1f}s" if c.eval_cpu_s > 0.0 else ""
                pred_str = ""
                if c.predicted_overall_delta is not None:
                    pred_str = f" | pre-reg pred={c.predicted_overall_delta:+.2f}"
                laws_str = f" | laws={','.join(c.laws_used)}" if c.laws_used else ""
                cruc_tag = " [CRUCIBLE]" if c.extra.get("crucible_rival") else ""
                lines.append(f"  - {c.cid} (r{c.round_idx:02d}{cruc_tag}, parent={c.parent_cid}): {outcome}{eval_str}{pred_str}{laws_str}")
                if c.hypothesis:
                    lines.append(f"      change: {c.hypothesis[:180]}")

        lines.append("")
        lines.append(f"HYPOTHESIS & DIAGNOSTIC EXPERIMENT LOG ({len(self.hypotheses)} hypotheses, {len(self.diagnostics)} tests):")
        if not self.hypotheses:
            lines.append("  (No hypotheses tested yet.)")
        else:
            diag_by_hid: dict[str, list[DiagnosticRun]] = {}
            for d in self.diagnostics:
                diag_by_hid.setdefault(d.hid, []).append(d)
            for h in self.hypotheses[-max_hypotheses:]:
                regs = ",".join(h.target_regimes) if h.target_regimes else "all"
                lines.append(f"  - {h.hid} (r{h.round_idx:02d}, [{h.status.upper()}], target={regs}): {h.claim[:170]}")
                if h.verdict_note:
                    lines.append(f"      verdict: {h.verdict_note[:200]}")
                for d in diag_by_hid.get(h.hid, []):
                    st = "OK" if d.ok else f"ERR:{d.error}"
                    tk = d.takeaway or (_truncate_json(d.result, 220).replace("\n", " ") if d.ok else "")
                    lines.append(f"      {d.tid} ({st}, {d.elapsed_s:.1f}s): {tk[:220]}")

        return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class EmpiricalDeductionEngine:
    """Closed-loop scientific deduction engine: Hypothesize -> Test -> Synthesize Theory -> Iterate -> Eval."""

    def __init__(
        self,
        adapter: DomainAdapter,
        config: DeductionConfig,
        *,
        llm_fn: LLMFn,
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.config.out_dir.mkdir(parents=True, exist_ok=True)
        self.llm_fn: LLMFn = llm_fn
        self.log = ExperimentLog(adapter.regime_names)
        self.journal_path = self.config.out_dir / "deduction_journal.jsonl"
        self.total_diagnostic_cpu_s: float = 0.0
        self.total_eval_cpu_s: float = 0.0
        self.llm_calls: int = 0
        self._llm_lock = threading.Lock()
        self._iter_counter: int = 0
        self._round_completed: int = 0
        self._audited_iter_cids: set[str] = set()
        self.n_bugfix_reruns: int = 0
        self._last_crucible_round: int = 0
        self.n_crucible_rounds: int = 0
        self.n_paradigm_switches: int = 0
        self._last_paradigm_switch_round: int = 0
        self._pending_paradigm_switch: str | None = None
        self.n_evals_skipped: int = 0
        self._consecutive_eval_skips: int = 0
        self._restoring: bool = False

    @property
    def total_cpu_s(self) -> float:
        return self.total_diagnostic_cpu_s + self.total_eval_cpu_s

    def _remaining_budget_s(self) -> float | None:
        if self.config.eval_cpu_budget_s is None:
            return None
        return max(0.0, float(self.config.eval_cpu_budget_s) - self.total_cpu_s)

    def _render_scoreboard(self) -> str:
        return self.log.render_scoreboard(
            remaining_budget_s=self._remaining_budget_s(),
            total_budget_s=self.config.eval_cpu_budget_s,
        )

    def _render_compact_ledger(self) -> str:
        return self.log.render_compact_ledger(
            remaining_budget_s=self._remaining_budget_s(),
            total_budget_s=self.config.eval_cpu_budget_s,
        )

    def _runtime_efficiency_note(self) -> str:
        if self.config.artifact_kind == "skill_deck":
            return ""
        return self.log.render_runtime_efficiency_note(
            remaining_budget_s=self._remaining_budget_s(),
            total_budget_s=self.config.eval_cpu_budget_s,
        )

    def _read_candidate(self, text: str) -> tuple[str, str | None]:
        """Normalize deck validation and the original error-or-None adapter contract."""
        try:
            code = self.adapter.extract_candidate_code(text)
        except (ValueError, RecursionError) as exc:
            if self.config.artifact_kind != "skill_deck":
                raise
            return "", str(exc)
        if not code or not code.strip():
            return "", "Empty SkillDeck" if self.config.artifact_kind == "skill_deck" else "Empty code block"
        result = self.adapter.validate_candidate_code(code)
        if isinstance(result, tuple):
            ok, error = result
            return code, None if ok else (error or "Invalid candidate")
        return code, result

    def _validated_iteration(self, text: str, *, bugfix: bool = False) -> str:
        """Give a malformed proposal a bounded chance to satisfy the adapter."""
        skills = self.config.artifact_kind == "skill_deck"
        code, error = self._read_candidate(text)
        for _ in range(self.config.candidate_repair_retries):
            if error is None:
                break
            if skills:
                prompt = _skill_repair_prompt(error, text)
            elif bugfix:
                prompt = (
                    f"Static validation failed on your bug-fix: {error}\n\nPrevious code:\n"
                    f"```python\n{code}\n```\n\nReturn ONLY the fixed ```python ... ``` module."
                )
            else:
                prompt = (
                    f"Your candidate solver failed static validation: {error}\n\n"
                    f"Previous code:\n```python\n{code}\n```\n\n"
                    "Fix the validation error and return ONLY the complete repaired ```python ... ``` module."
                )
            text = self._call_llm(prompt, self.adapter.domain_system_prompt, effort="low")
            repaired, new_error = self._read_candidate(text)
            if repaired or skills:
                code, error = repaired, new_error
        return "" if skills and error is not None else code

    def _call_llm(
        self, user_prompt: str, system_prompt: str, effort: str | None = None, *, llm_fn: LLMFn | None = None
    ) -> str:
        with self._llm_lock:
            if self.config.max_llm_calls is not None and self.llm_calls >= self.config.max_llm_calls:
                raise _LLMCallLimitReached(
                    f"LLM call limit reached ({self.llm_calls} >= {self.config.max_llm_calls})"
                )
            self.llm_calls += 1
        callback = self.llm_fn if llm_fn is None else llm_fn
        raw = callback(user_prompt, system_prompt, effort or self.config.effort)
        return str(raw[0] if isinstance(raw, tuple) else raw)

    def _append_journal(self, kind: str, payload: dict[str, Any]) -> None:
        if self._restoring:
            return
        row = {"kind": kind, "ts": round(time.time(), 3), **payload}
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def _save_theory_file(self, theory: WorkingTheory, filename: str | None = None) -> Path:
        fname = filename or f"theory_r{theory.round_idx:02d}_v{theory.version:02d}.md"
        p = self.config.out_dir / fname
        p.write_text(theory.to_markdown(), encoding="utf-8")
        return p

    def initialize(self, *, resume: bool = True) -> WorkingTheory:
        """Seed Gen-0 archive (or restore from crash-safe journal) and build initial WorkingTheory v0."""
        if resume and self.journal_path.exists() and self.journal_path.stat().st_size > 0:
            self._restore_from_journal()
            if self.log.theories:
                self._sync_skill_regimes()
                return self.log.current_theory()

        seeds = self.adapter.seed_candidates()
        for s in seeds:
            self.log.candidates.append(s)
            self._append_journal("seed", {"candidate": s.to_journal_dict(include_item_scores=True)})

        self._sync_skill_regimes()
        theory_v0 = self._build_bootstrap_theory()
        self.log.theories.append(theory_v0)
        self._save_theory_file(theory_v0, "theory_r00_v00.md")
        self._append_journal("theory", {"theory": theory_v0.to_dict()})
        return theory_v0

    def _sync_skill_regimes(self) -> None:
        # A frozen evaluation callback can first reveal its regimes at seed time.
        if self.config.artifact_kind == "skill_deck":
            if not self.adapter.regime_names:
                self.adapter.regime_names = tuple(
                    dict.fromkeys(k for rec in self.log.candidates for k in rec.regime_scores)
                )
            self.log.regime_names = self.adapter.regime_names

    def _restore_from_journal(self) -> None:
        self._restoring = True
        try:
            raw_lines = [ln for ln in self.journal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            parsed = [json.loads(ln) for ln in raw_lines]
            # Roll back any incomplete trailing partial round (e.g., after container stop/preemption)
            last_commit_idx = -1
            for idx, row in enumerate(parsed):
                if row.get("kind") == "round_done":
                    last_commit_idx = idx
            if last_commit_idx == -1:
                # Keep only Gen-0 seeds + theory v0
                for idx, row in enumerate(parsed):
                    if row.get("kind") == "theory" and int((row.get("theory") or {}).get("version", 0)) == 0:
                        last_commit_idx = idx
            if last_commit_idx >= 0 and last_commit_idx < len(parsed) - 1:
                parsed = parsed[: last_commit_idx + 1]
                self.journal_path.write_text(
                    "\n".join(json.dumps(r, default=str) for r in parsed) + "\n",
                    encoding="utf-8",
                )

            for row in parsed:
                kind = row.get("kind")
                if kind in ("seed", "iteration"):
                    c = CandidateRecord.from_dict(row["candidate"])
                    self.log.candidates.append(c)
                    if kind == "iteration":
                        self._iter_counter += 1
                        self.total_eval_cpu_s += c.eval_cpu_s
                        self._round_completed = max(self._round_completed, c.round_idx)
                elif kind == "hypothesis":
                    self.log.hypotheses.append(Hypothesis.from_dict(row["hypothesis"]))
                elif kind == "hypothesis_update":
                    hid = str(row["hid"])
                    for h in self.log.hypotheses:
                        if h.hid == hid:
                            h.status = str(row.get("status", h.status))
                            h.verdict_note = str(row.get("verdict_note", h.verdict_note))
                elif kind == "diagnostic":
                    d = DiagnosticRun.from_dict(row["diagnostic"])
                    self.log.diagnostics.append(d)
                    self.total_diagnostic_cpu_s += d.elapsed_s
                elif kind == "theory":
                    t = WorkingTheory.from_dict(row["theory"])
                    self.log.theories.append(t)
                    self._pending_paradigm_switch = None
                    for c in self.log.candidates:
                        if c.round_idx > 0:
                            self._audited_iter_cids.add(c.cid)
                elif kind == "round_done":
                    self._round_completed = max(self._round_completed, int(row.get("round", 0)))
                    self.llm_calls = max(self.llm_calls, int(row.get("llm_calls", 0)))
                    self.n_bugfix_reruns = max(self.n_bugfix_reruns, int(row.get("n_bugfix_reruns", 0)))
                    if row.get("crucible"):
                        self._last_crucible_round = max(self._last_crucible_round, int(row.get("round", 0)))
                        self.n_crucible_rounds += 1
                    if row.get("paradigm_switch"):
                        self.n_paradigm_switches += 1
                        self._last_paradigm_switch_round = max(self._last_paradigm_switch_round, int(row.get("round", 0)))
                    if row.get("eval_skipped"):
                        self.n_evals_skipped += 1
                        self._consecutive_eval_skips += 1
                    else:
                        self._consecutive_eval_skips = 0
                    self._pending_paradigm_switch = str(row["pending_paradigm_switch"]) if row.get("pending_paradigm_switch") else None
        finally:
            self._restoring = False

    def _should_run_crucible(self, round_idx: int) -> tuple[bool, str]:
        """Scale-invariant Rival-Paradigm Crucible trigger (works on any metric scale, zero hardcoded score thresholds)."""
        if round_idx < 3:
            return False, ""
        champ = self.log.champion()
        if champ is None or champ.score is None:
            return False, ""
        rounds_since = round_idx - self._last_crucible_round
        if rounds_since <= self.config.crucible_cooldown:
            return False, ""

        # 1. Hard stall: >= 3 consecutive evaluated rounds (or raw rounds in non-EV mode) with zero frontier gain
        valid = self.log.valid_candidates()
        if self.config.ev_prioritization:
            stagnant_rounds = len({c.round_idx for c in valid if c.round_idx > champ.round_idx})
        else:
            stagnant_rounds = max(0, (round_idx - 1) - champ.round_idx)
        if stagnant_rounds >= 3:
            return True, f"hard_stall ({stagnant_rounds} evaluated rounds with 0 frontier gain; best={champ.cid}@{champ.score:.4g})"

        # 2. Scale-invariant diminishing returns: 3-evaluated-round frontier gain < floor * active score spread
        seed_best = max((float(c.score) for c in valid if c.round_idx == 0 and c.score is not None), default=float(champ.score))
        evolved_scores = sorted(float(c.score) for c in valid if c.round_idx > 0 and c.score is not None)
        med_ev = evolved_scores[len(evolved_scores) // 2] if len(evolved_scores) >= 2 else seed_best
        spread = max(float(champ.score) - seed_best, float(champ.score) - med_ev, 1e-9)
        if self.config.ev_prioritization:
            eval_rounds = sorted({c.round_idx for c in valid if c.round_idx > 0})
            if len(eval_rounds) >= 4:
                cutoff_r = eval_rounds[-4]
                best_3_ago = max(
                    (float(c.score) for c in valid if c.round_idx <= cutoff_r and c.score is not None),
                    default=float(champ.score),
                )
                gain_3 = float(champ.score) - best_3_ago
                if gain_3 < self.config.crucible_rel_gain_floor * spread:
                    pct = 100.0 * gain_3 / spread
                    return True, f"diminishing_returns (3-eval gain {gain_3:+.4g} = {pct:.1f}% of active spread {spread:.4g})"
        elif round_idx >= 4:
            best_3_ago = max(
                (float(c.score) for c in valid if c.round_idx <= round_idx - 4 and c.score is not None),
                default=float(champ.score),
            )
            gain_3 = float(champ.score) - best_3_ago
            if gain_3 < self.config.crucible_rel_gain_floor * spread:
                pct = 100.0 * gain_3 / spread
                return True, f"diminishing_returns (3-round gain {gain_3:+.4g} = {pct:.1f}% of active spread {spread:.4g})"

        # 3. Standing periodic falsification check (Lakatosian competing research program)
        if rounds_since >= self.config.crucible_interval:
            return True, f"periodic_crucible ({rounds_since} rounds since last competing-paradigm test)"

        return False, ""

    # ------------------------------------------------------------------
    # EV-Prioritization, Grounded Headroom, Empirical Calibration & Gate
    # ------------------------------------------------------------------

    _INTERVENTION_CLASSES = ("incumbent_patch", "specialist_fusion", "rival_paradigm")
    _ALL_EXP_CLASSES = ("incumbent_patch", "specialist_fusion", "rival_paradigm", "decision_measurement")

    def _regime_weights(self) -> dict[str, float]:
        regs = list(self.adapter.regime_names)
        if not regs:
            return {}
        raw = getattr(self.adapter, "regime_weights", None)
        if isinstance(raw, dict) and raw:
            w = {r: max(0.0, float(raw.get(r, 0.0))) for r in regs}
            tot = sum(w.values())
            if tot > 0:
                return {r: v / tot for r, v in w.items()}
        u = 1.0 / len(regs)
        return {r: u for r in regs}

    def _active_score_spread(self) -> float:
        champ = self.log.champion()
        if champ is None or champ.score is None:
            return 1.0
        valid = self.log.valid_candidates()
        seed_best = max((float(c.score) for c in valid if c.round_idx == 0 and c.score is not None), default=float(champ.score))
        evolved = sorted(float(c.score) for c in valid if c.round_idx > 0 and c.score is not None)
        med_ev = evolved[len(evolved) // 2] if len(evolved) >= 2 else seed_best
        reg_vals = list(champ.regime_scores.values())
        reg_span = (max(reg_vals) - min(reg_vals)) if len(reg_vals) >= 2 else 0.0
        return max(float(champ.score) - seed_best, float(champ.score) - med_ev, 0.25 * reg_span, 1e-6)

    def _score_upper_bound(self) -> float | None:
        if self.config.score_upper_bound is not None:
            return float(self.config.score_upper_bound)
        ub = getattr(self.adapter, "score_upper_bound", None)
        return float(ub) if ub is not None else None

    def _regime_headroom_stats(self) -> list[dict[str, Any]]:
        champ = self.log.champion()
        leaders = self.log.regime_leaders()
        weights = self._regime_weights()
        ub = self._score_upper_bound()
        spread = self._active_score_spread()
        reg_vals = [float(champ.regime_scores[r]) for r in self.adapter.regime_names if champ and r in champ.regime_scores]
        max_reg = max(reg_vals) if reg_vals else (float(champ.score) if champ and champ.score is not None else 0.0)
        rows: list[dict[str, Any]] = []
        for reg in self.adapter.regime_names:
            w = weights.get(reg, 1.0 / max(1, len(self.adapter.regime_names)))
            cs = float(champ.regime_scores[reg]) if champ and reg in champ.regime_scores else (float(champ.score) if champ and champ.score is not None else 0.0)
            ldr = leaders.get(reg)
            bs = float(ldr.regime_scores[reg]) if ldr and reg in ldr.regime_scores else cs
            proven_gap_r = max(0.0, bs - cs)
            if ub is not None:
                ceiling_gap_r = max(0.0, ub - cs)
            else:
                ceiling_gap_r = max(proven_gap_r, (max_reg - cs) + 0.5 * spread, 0.25 * spread)
            rows.append(
                {
                    "regime": reg,
                    "weight": w,
                    "champ": cs,
                    "archive_best": bs,
                    "leader_cid": ldr.cid if ldr else None,
                    "proven_gap_r": proven_gap_r,
                    "proven_overall_gap": w * proven_gap_r,
                    "ceiling_gap_r": ceiling_gap_r,
                    "ceiling_overall_headroom": w * ceiling_gap_r,
                }
            )
        rows.sort(key=lambda x: (x["ceiling_overall_headroom"], x["proven_overall_gap"]), reverse=True)
        return rows

    def _render_headroom_table(self) -> str:
        rows = self._regime_headroom_stats()
        if not rows:
            return "(No per-regime scores available.)"
        ub = self._score_upper_bound()
        ub_lbl = f"ceiling={ub:.4g}" if ub is not None else "unbounded(est)"
        lines = [
            f"GROUNDED REGIME LEVERAGE & HEADROOM ({ub_lbl}; sorted by overall-score upside):",
            "| Regime | Champ | Archive Best | Weight | +10 reg pts -> Overall | Proven Overall Gap | Max Overall Headroom |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            lines.append(
                f"| `{r['regime']}` | {r['champ']:.2f} | {r['archive_best']:.2f} | {r['weight']:.3f} | "
                f"+{10.0 * r['weight']:.2f} | +{r['proven_overall_gap']:.2f} | +{r['ceiling_overall_headroom']:.2f} |"
            )
        return "\n".join(lines)

    def _compute_calibration_stats(self, round_idx: int) -> dict[str, Any]:
        """Compute empirically calibrated hit rates (p_cal, p_eff), optimism discounts (alpha_cal),
        diagnostic compute costs, surprise flag, and adaptive diagnostic count from ExperimentLog."""
        priors = {
            "incumbent_patch": (2.0, 2.0, 0.65, 0.78),
            "specialist_fusion": (2.2, 1.8, 0.70, 0.90),
            "rival_paradigm": (1.6, 2.4, 0.60, 0.90),
        }
        hyp_by_id = {h.hid: h for h in self.log.hypotheses}
        all_diag_s = [float(d.elapsed_s) for d in self.log.diagnostics if d.elapsed_s > 0]
        mean_diag_s = float(statistics.mean(all_diag_s)) if all_diag_s else 1.0
        eval_s_list = [float(c.eval_cpu_s) for c in self.log.candidates if c.round_idx > 0 and c.eval_cpu_s > 0]
        mean_eval_s = float(statistics.mean(eval_s_list)) if eval_s_list else 0.0

        # Adaptive diagnostic count M from observed C_eval / C_diag ratio
        if eval_s_list and all_diag_s:
            cost_ratio = mean_eval_s / max(mean_diag_s, 0.25)
            if cost_ratio >= 15.0:
                adaptive_m = 4
            elif cost_ratio >= 5.0:
                adaptive_m = 3
            else:
                adaptive_m = 2
            adaptive_m = max(self.config.min_diagnostics_per_round, min(self.config.max_diagnostics_per_round, adaptive_m))
        else:
            cost_ratio = 0.0
            adaptive_m = max(self.config.min_diagnostics_per_round, min(self.config.max_diagnostics_per_round, self.config.hypotheses_per_round))

        # Check recent prediction surprise (boosts Value of Information for decision_measurement)
        spread = self._active_score_spread()
        recent_surprise = False
        evolved_valid = [c for c in self.log.candidates if c.round_idx > 0 and not c.invalid and not c.exited_early]
        if evolved_valid:
            last_c = evolved_valid[-1]
            if (
                last_c.actual_overall_delta is not None
                and last_c.predicted_overall_delta is not None
                and abs(last_c.actual_overall_delta - last_c.predicted_overall_delta) > max(0.25 * spread, 1e-6)
            ):
                recent_surprise = True

        per_class: dict[str, dict[str, float]] = {}
        for cls in self._INTERVENTION_CLASSES:
            a0, b0, alpha0, decay = priors[cls]
            w_sum = 0.0
            win_sum = 0.0
            ratio_sum = 0.0
            n_obs = 0
            # Full evaluation observations (weight 1.0)
            for c in evolved_valid:
                c_cls = str(c.extra.get("exp_class") or ("rival_paradigm" if c.extra.get("crucible_rival") else "incumbent_patch"))
                if c_cls != cls or c.actual_overall_delta is None:
                    continue
                if cls == "incumbent_patch" and c.round_idx <= self._last_paradigm_switch_round:
                    continue
                age = max(0, (round_idx - 1) - c.round_idx)
                w = 1.0 * (decay ** age)
                win = 1.0 if c.actual_overall_delta > 0.0 else 0.0
                if c.predicted_overall_delta is not None and c.predicted_overall_delta > 1e-9:
                    ratio = min(1.5, max(0.05, c.actual_overall_delta / c.predicted_overall_delta))
                else:
                    ratio = 0.8 if win else 0.1
                w_sum += w
                win_sum += w * win
                ratio_sum += w * ratio
                n_obs += 1
            # Paired diagnostic screen observations (weight 0.5)
            cls_diag_s: list[float] = []
            for d in self.log.diagnostics:
                d_cls = d.exp_class or (hyp_by_id[d.hid].exp_class if d.hid in hyp_by_id else "")
                if d_cls != cls:
                    continue
                if d.elapsed_s > 0:
                    cls_diag_s.append(float(d.elapsed_s))
                if not d.ok or d.paired_delta is None:
                    continue
                if cls == "incumbent_patch" and d.round_idx <= self._last_paradigm_switch_round:
                    continue
                age = max(0, (round_idx - 1) - d.round_idx)
                w = 0.5 * (decay ** age)
                win = 1.0 if d.paired_delta > 0.0 else 0.0
                h = hyp_by_id.get(d.hid)
                pred_ref = float((h.ev_breakdown or {}).get("clamped_overall", 0.0)) if h else 0.0
                meas = float(d.implied_overall_delta) if d.implied_overall_delta is not None else float(d.paired_delta)
                if pred_ref > 1e-9:
                    ratio = min(1.5, max(0.05, meas / pred_ref))
                else:
                    ratio = 0.8 if win else 0.1
                w_sum += w
                win_sum += w * win
                ratio_sum += w * ratio
                n_obs += 1

            p_cal = (a0 + win_sum) / (a0 + b0 + w_sum)
            ucb = 0.06 * math.sqrt(math.log(2.0 + max(0, round_idx)) / (1.0 + w_sum))
            p_eff = min(0.88, p_cal + ucb)
            alpha_cal = (1.5 * alpha0 + ratio_sum) / (1.5 + w_sum)
            prior_diag_s = mean_diag_s * (1.25 if cls == "rival_paradigm" else 1.0)
            # Shrink per-class diagnostic cost smoothly toward domain mean so a single outlier compile never poisons a class
            est_cost_s = (2.0 * prior_diag_s + sum(cls_diag_s)) / (2.0 + len(cls_diag_s))
            per_class[cls] = {
                "p_cal": round(p_cal, 4),
                "p_eff": round(p_eff, 4),
                "alpha_cal": round(alpha_cal, 4),
                "est_cost_s": round(max(0.25, est_cost_s), 3),
                "n_obs": float(n_obs),
            }

        return {
            "classes": per_class,
            "mean_diag_s": round(mean_diag_s, 3),
            "mean_eval_s": round(mean_eval_s, 3),
            "cost_ratio": round(cost_ratio, 2),
            "adaptive_diag_count": adaptive_m,
            "recent_surprise": recent_surprise,
        }

    def _render_calibration_summary(self, cal: dict[str, Any]) -> str:
        lines = [
            f"EMPIRICAL CALIBRATION (computed from ExperimentLog; eval/diag cost ratio={cal['cost_ratio']:.1f}x -> running top {cal['adaptive_diag_count']} of {self.config.backlog_size} candidates):",
        ]
        for cls in self._INTERVENTION_CLASSES:
            st = cal["classes"][cls]
            lines.append(
                f"  - `{cls}`: hit_rate={st['p_cal']:.2f} (ucb={st['p_eff']:.2f}), "
                f"realization_discount={st['alpha_cal']:.2f}x, est_diag_cost={st['est_cost_s']:.2f}s (n={int(st['n_obs'])})"
            )
        lines.append(
            f"  - `decision_measurement`: VoI_mult={'0.63x (RECENT PREDICTION SURPRISE)' if cal['recent_surprise'] else '0.35x (normal)'} "
            f"(REQUIRES non-empty decision_fork or VoI=0)"
        )
        return "\n".join(lines)

    @staticmethod
    def _normalize_exp_class(raw_cls: str, raw_kind: str, *, has_specialist: bool, crucible_mode: bool) -> str:
        if crucible_mode:
            return "rival_paradigm"
        c = raw_cls.strip().lower().replace("-", "_").replace(" ", "_")
        k = raw_kind.strip().lower().replace("-", "_").replace(" ", "_")
        if c in ("incumbent_patch", "specialist_fusion", "rival_paradigm", "decision_measurement"):
            out = c
        elif "rival" in c or "rival" in k or "paradigm" in c:
            out = "rival_paradigm"
        elif "fusion" in c or "specialist" in c or "hybrid" in c:
            out = "specialist_fusion"
        elif "measure" in c or "measure" in k or "probe" in c or "diagnos" in c:
            out = "decision_measurement"
        else:
            out = "incumbent_patch"
        if out == "specialist_fusion" and not has_specialist:
            return "incumbent_patch"
        return out

    def _score_and_select_backlog(
        self,
        round_idx: int,
        raw_items: list[dict[str, Any]],
        *,
        target_k: int,
        crucible_mode: bool = False,
    ) -> tuple[list[Hypothesis], list[dict[str, Any]]]:
        """Mechanically clamp every backlog proposal by real regime headroom, score by empirically
        calibrated EV/sec (or VoI/sec), and pick the top-K diverse portfolio."""
        cal = self._compute_calibration_stats(round_idx)
        headroom_rows = self._regime_headroom_stats()
        headroom_by_reg = {r["regime"]: r for r in headroom_rows}
        weights = self._regime_weights()
        champ = self.log.champion()
        has_specialist = (champ is not None) and (self._pick_complementary_specialist(champ)[0] is not None)

        scored: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            claim = str(item.get("claim", "")).strip()
            if not claim:
                continue
            exp_class = self._normalize_exp_class(
                str(item.get("exp_class", "")),
                str(item.get("kind", "")),
                has_specialist=has_specialist,
                crucible_mode=crucible_mode,
            )
            t_regs = [str(x) for x in (item.get("target_regimes") or []) if str(x) in headroom_by_reg]
            if not t_regs:
                t_regs = [r["regime"] for r in headroom_rows[:2]]

            # Parse per-regime delta claims and mechanically clamp against physical headroom
            raw_prd = item.get("predicted_regime_deltas") or {}
            prd: dict[str, float] = {}
            if isinstance(raw_prd, dict):
                for rk, rv in raw_prd.items():
                    if str(rk) in headroom_by_reg:
                        try:
                            val = float(rv)
                            if val > 0:
                                prd[str(rk)] = val
                        except (TypeError, ValueError):
                            pass

            if prd:
                raw_overall = sum(weights.get(rk, 0.0) * dv for rk, dv in prd.items())
                clamped_overall = sum(
                    weights.get(rk, 0.0) * min(dv, headroom_by_reg[rk]["ceiling_gap_r"])
                    for rk, dv in prd.items()
                )
            else:
                # Conservative grounded fallback when per-regime numbers were omitted
                max_target_hr = sum(headroom_by_reg[rk]["ceiling_overall_headroom"] for rk in t_regs)
                raw_overall = 0.25 * max_target_hr
                clamped_overall = raw_overall

            fork = str(item.get("decision_fork", "")).strip()[:240]
            mean_eval_s = float(cal.get("mean_eval_s") or 0.0)
            med_alpha = float(statistics.median(cal["classes"][c]["alpha_cal"] for c in self._INTERVENTION_CLASSES))
            if exp_class == "decision_measurement":
                if len(fork) < 10:
                    ev = 0.0
                    voi_mult = 0.0
                else:
                    voi_mult = 0.63 if cal["recent_surprise"] else 0.35
                    # Apply empirical optimism discount to fork upside just like interventions
                    ev = voi_mult * med_alpha * clamped_overall
                est_diag_cost = max(0.25, cal["mean_diag_s"] * 0.7)
                # Acting on a decision fork still pays downstream full-eval cost
                est_cost = est_diag_cost + 0.5 * mean_eval_s
                p_cal = voi_mult
                p_eff = voi_mult
                alpha_cal = med_alpha
            else:
                st = cal["classes"][exp_class]
                p_cal = st["p_cal"]
                p_eff = st["p_eff"]
                alpha_cal = st["alpha_cal"]
                est_diag_cost = st["est_cost_s"]
                # True expected compute cost = diagnostic screen cost + P(promote) * full eval cost
                est_cost = est_diag_cost + p_eff * mean_eval_s
                ev = p_eff * alpha_cal * clamped_overall

            priority = ev / max(est_cost, 0.25)
            primary_reg = max(t_regs, key=lambda rk: prd.get(rk, headroom_by_reg[rk]["ceiling_overall_headroom"])) if t_regs else "all"
            scored.append(
                {
                    "idx": idx,
                    "item": item,
                    "claim": claim,
                    "exp_class": exp_class,
                    "target_regimes": t_regs,
                    "primary_regime": primary_reg,
                    "predicted_regime_deltas": prd,
                    "decision_fork": fork,
                    "ev_breakdown": {
                        "raw_overall": round(raw_overall, 4),
                        "clamped_overall": round(clamped_overall, 4),
                        "p_cal": round(p_cal, 4),
                        "p_eff": round(p_eff, 4),
                        "alpha_cal": round(alpha_cal, 4),
                        "est_cost_s": round(est_cost, 3),
                        "ev": round(ev, 4),
                        "priority": round(priority, 4),
                    },
                    "priority": priority,
                }
            )

        # Greedy diverse top-K selection
        chosen: list[dict[str, Any]] = []
        remaining = list(scored)
        picked_pairs: dict[tuple[str, str], int] = {}
        picked_classes: dict[str, int] = {}
        meas_picked = 0

        while remaining and len(chosen) < target_k:
            best_i = -1
            best_adj = -1.0
            for i, cand in enumerate(remaining):
                if cand["exp_class"] == "decision_measurement" and (meas_picked >= 1 or cand["priority"] <= 0.0):
                    continue
                adj = cand["priority"]
                pair = (cand["exp_class"], cand["primary_regime"])
                if picked_pairs.get(pair, 0) >= 1:
                    adj *= 0.50
                if picked_classes.get(cand["exp_class"], 0) >= 2:
                    adj *= 0.75
                if adj > best_adj:
                    best_adj = adj
                    best_i = i
            if best_i == -1:
                # Fallback if only zero-VoI items remain: pick next non-measurement if any, or first item if nothing chosen yet
                non_m = [i for i, c in enumerate(remaining) if c["exp_class"] != "decision_measurement"]
                if non_m:
                    best_i = non_m[0]
                elif not chosen and remaining:
                    best_i = 0
                else:
                    break
            pick = remaining.pop(best_i)
            pick["selected"] = True
            chosen.append(pick)
            pair = (pick["exp_class"], pick["primary_regime"])
            picked_pairs[pair] = picked_pairs.get(pair, 0) + 1
            picked_classes[pick["exp_class"]] = picked_classes.get(pick["exp_class"], 0) + 1
            if pick["exp_class"] == "decision_measurement":
                meas_picked += 1

        for rem in remaining:
            rem["selected"] = False

        # Build Hypothesis objects ONLY for the selected top-K
        hyps: list[Hypothesis] = []
        for pick in chosen:
            item = pick["item"]
            kind = "measurement" if pick["exp_class"] == "decision_measurement" else (
                "rival_paradigm" if pick["exp_class"] == "rival_paradigm" else "intervention"
            )
            h = Hypothesis(
                hid=self.log.next_hid(),
                round_idx=round_idx,
                target_regimes=pick["target_regimes"],
                claim=pick["claim"],
                falsifiable_prediction=str(item.get("falsifiable_prediction", "")).strip(),
                proposed_test_idea=str(item.get("proposed_test_idea", "")).strip(),
                kind=kind,
                estimated_upside=str(item.get("estimated_upside") or f"+{pick['ev_breakdown']['clamped_overall']:.2f} overall (clamped)").strip()[:160],
                exp_class=pick["exp_class"],
                predicted_regime_deltas=pick["predicted_regime_deltas"],
                decision_fork=pick["decision_fork"],
                ev_score=pick["ev_breakdown"]["priority"],
                ev_breakdown=pick["ev_breakdown"],
            )
            self.log.hypotheses.append(h)
            self._append_journal("hypothesis", {"hypothesis": h.to_dict()})
            hyps.append(h)

        backlog_audit = [
            {
                "selected": bool(s.get("selected")),
                "exp_class": s["exp_class"],
                "target_regimes": s["target_regimes"],
                "claim": s["claim"][:140],
                **s["ev_breakdown"],
            }
            for s in sorted(scored, key=lambda x: x["priority"], reverse=True)
        ]
        self._append_journal("ev_backlog", {"round": round_idx, "target_k": target_k, "cal": cal, "backlog": backlog_audit})
        return hyps, backlog_audit

    def _extract_paired_diagnostic_metrics(self, run: DiagnosticRun, hyp: Hypothesis) -> None:
        """Mechanically parse standardized paired head-to-head slice results from a DiagnosticRun."""
        run.exp_class = hyp.exp_class
        if not run.ok or not isinstance(run.result, dict):
            return
        res = run.result
        try:
            if res.get("paired_champ_mean") is not None:
                run.paired_champ_mean = float(res["paired_champ_mean"])
        except (TypeError, ValueError):
            pass
        try:
            if res.get("paired_variant_mean") is not None:
                run.paired_variant_mean = float(res["paired_variant_mean"])
        except (TypeError, ValueError):
            pass
        try:
            if res.get("paired_delta") is not None:
                run.paired_delta = float(res["paired_delta"])
            elif run.paired_variant_mean is not None and run.paired_champ_mean is not None:
                run.paired_delta = round(run.paired_variant_mean - run.paired_champ_mean, 4)
        except (TypeError, ValueError):
            pass

        prd_raw = res.get("paired_regime_deltas")
        weights = self._regime_weights()
        if isinstance(prd_raw, dict):
            for rk, rv in prd_raw.items():
                if str(rk) in weights:
                    try:
                        run.paired_regime_deltas[str(rk)] = round(float(rv), 4)
                    except (TypeError, ValueError):
                        pass

        # Compute implied overall-score delta from regime weights
        if run.paired_regime_deltas:
            run.implied_overall_delta = round(sum(weights[r] * dv for r, dv in run.paired_regime_deltas.items()), 4)
        elif run.paired_delta is not None:
            s_regs = [str(r) for r in (res.get("slice_regimes") or hyp.target_regimes) if str(r) in weights]
            w_cov = sum(weights[r] for r in set(s_regs)) if s_regs else 1.0
            run.implied_overall_delta = round(w_cov * run.paired_delta, 4)

    def _should_promote_to_full_eval(
        self,
        round_idx: int,
        hyps: list[Hypothesis],
        diags: list[DiagnosticRun],
        *,
        crucible_mode: bool = False,
    ) -> tuple[bool, str, DiagnosticRun | None]:
        """Evidence-gated promotion: only spend a full benchmark eval when Step-2 paired screens
        demonstrate positive overall lift, a major regime-specialist breakthrough, or safety valve."""
        hyp_by_id = {h.hid: h for h in hyps}
        interventions = [
            d
            for d in diags
            if d.ok and (d.exp_class or (hyp_by_id[d.hid].exp_class if d.hid in hyp_by_id else "")) != "decision_measurement"
        ]
        paired_interventions = [d for d in interventions if d.paired_delta is not None]
        spread = self._active_score_spread()

        best_diag: DiagnosticRun | None = None
        if paired_interventions:
            best_diag = max(
                paired_interventions,
                key=lambda d: (
                    float(d.implied_overall_delta) if d.implied_overall_delta is not None else float(d.paired_delta or -1e9),
                    float(d.paired_delta or -1e9),
                ),
            )
        elif interventions:
            best_diag = interventions[0]

        if round_idx == 1:
            return True, "round_1_calibration_anchor", best_diag

        noise_floor = max(0.01 * spread, 1e-6)
        if best_diag is not None and best_diag.paired_delta is not None and best_diag.paired_delta > 0.0:
            imp = best_diag.implied_overall_delta if best_diag.implied_overall_delta is not None else best_diag.paired_delta
            if imp > noise_floor:
                return True, f"positive_paired_screen ({best_diag.tid} [{best_diag.exp_class}] paired_delta={best_diag.paired_delta:+.3g}, implied_overall={imp:+.3g})", best_diag

        # Check for major regime-specialist breakthrough (worth capturing as Complementary Regime Specialist!)
        spec_thresh = max(0.15 * spread, 1e-6)
        best_spec_diag: DiagnosticRun | None = None
        best_spec_gain = 0.0
        best_spec_reg = ""
        for d in paired_interventions:
            for rk, dv in d.paired_regime_deltas.items():
                if dv > best_spec_gain:
                    best_spec_gain = dv
                    best_spec_diag = d
                    best_spec_reg = rk
        if best_spec_diag is not None and best_spec_gain > spec_thresh:
            return (
                True,
                f"regime_specialist_breakthrough ({best_spec_diag.tid} [{best_spec_diag.exp_class}] +{best_spec_gain:.3g} on {best_spec_reg} > {spec_thresh:.3g})",
                best_spec_diag,
            )

        # Fail-open if no intervention returned structured paired numbers (avoid deadlock on formatting slips)
        if not paired_interventions:
            return True, "fail_open_no_paired_metrics", best_diag

        # Safety valve: cap consecutive skipped full evaluations (pass best_diag=None so we do NOT force a catastrophically negative rival!)
        if self._consecutive_eval_skips >= self.config.max_consecutive_eval_skips:
            return True, f"skip_safety_valve ({self._consecutive_eval_skips} consecutive evals already skipped)", None

        worst_or_best = best_diag.paired_delta if best_diag and best_diag.paired_delta is not None else 0.0
        return (
            False,
            f"all_{len(paired_interventions)}_screens_nonpositive (best={best_diag.tid if best_diag else 'none'} paired_delta={worst_or_best:+.3g}; mode={'crucible' if crucible_mode else 'ev'})",
            None,
        )

    def _build_bootstrap_theory(self) -> WorkingTheory:
        champ = self.log.champion()
        if self.config.artifact_kind == "skill_deck":
            return WorkingTheory(
                version=0,
                round_idx=0,
                changelog="Evaluated the seed decks.",
                summary=(
                    f"Deck {champ.cid} leads with a score of {champ.score:.4g}."
                    if champ else "No valid seed deck yet."
                ),
                open_questions=["Which failures follow from missing, ambiguous or overbroad advice?"],
            )
        leaders = self.log.regime_leaders()
        b_diag: dict[str, str] = {}
        for reg in self.adapter.regime_names:
            ldr = leaders.get(reg)
            cv = champ.regime_scores.get(reg) if champ else None
            if ldr is not None and cv is not None:
                if ldr.cid != (champ.cid if champ else ""):
                    b_diag[reg] = (
                        f"Baseline champion ({champ.cid}) scores {cv:.2f}; specialist {ldr.cid} already reaches "
                        f"{ldr.regime_scores[reg]:.2f} (+{ldr.regime_scores[reg] - cv:.2f} proven headroom in Gen-0 alone)."
                    )
                else:
                    b_diag[reg] = (
                        f"Baseline champion ({champ.cid}) leads at {cv:.2f}/100 "
                        f"({100.0 - cv:.2f} pts below upper bound — mechanism of remaining loss not yet measured)."
                    )
        champ_txt = (
            f"Best Gen-0 baseline is {champ.cid} (overall={champ.score:.2f}/100 across {len(self.adapter.regime_names)} regimes)."
            if champ
            else "No valid Gen-0 baseline yet."
        )
        return WorkingTheory(
            version=0,
            round_idx=0,
            changelog="Initialized from Gen-0 baseline evaluations (no diagnostic experiments run yet).",
            summary=(
                f"{champ_txt} We have baseline scores across {len(self.log.candidates)} seed algorithms, "
                "but we do not yet know *why* the champion loses points on each regime (e.g., whether losses come from "
                "decoder structure, local search neighborhood, speed/iteration count, or setup/idle waste). "
                "First-round diagnostic tests should directly measure internal behavior and test candidate mechanisms."
            ),
            confirmed_laws=[],
            falsified_hypotheses=[],
            bottleneck_diagnosis=b_diag,
            prediction_audit=[],
            open_questions=[
                "Where does the current champion actually spend its per-instance time budget and where does makespan/score loss come from in each regime?",
                "Which parts of the best Gen-0 algorithms are genuinely load-bearing vs. easily superseded by stronger structural mechanisms?",
                "Is the current champion primarily speed-bound (needs faster inner loops) or basin-stuck (needs stronger moves/decoders)?",
            ],
            design_principles=[
                "Ground every architectural change in an explicit empirical measurement on DEV instances rather than blind guesswork."
            ],
        )

    # ------------------------------------------------------------------
    # Stage 1: Propose Hypotheses
    # ------------------------------------------------------------------

    def _skill_context(self, *, hide_champion: bool) -> str:
        champ = self.log.champion()
        if hide_champion or champ is None:
            return "Design a fresh advisory deck without copying the incumbent."
        parents = [champ]
        specialist, _ = self._pick_complementary_specialist(champ)
        if specialist is not None:
            parents.append(specialist)
        return "\n\n".join(
            f"Deck {rec.cid} (score={rec.score}, regimes={rec.regime_scores}):\n"
            f"```json\n{rec.code}\n```\nFailure traces: {rec.failure_traces}"
            for rec in parents
        )

    def propose_hypotheses(
        self,
        round_idx: int,
        *,
        crucible_mode: bool = False,
        crucible_reason: str = "",
        log_fn: Callable[[str], None] | None = None,
    ) -> list[Hypothesis]:
        theory = self.log.current_theory()
        champ = self.log.champion()

        sys_prompt = (
            "You are a rigorous empirical computer scientist investigating an algorithmic optimization problem "
            "via the scientific method (NOT blind evolutionary guessing).\n\n"
            + self.adapter.domain_system_prompt
        )

        ev_mode = self.config.ev_prioritization
        cal = self._compute_calibration_stats(round_idx) if ev_mode else None
        target_k = cal["adaptive_diag_count"] if cal is not None else self.config.hypotheses_per_round
        propose_n = max(self.config.backlog_size, target_k + 2) if ev_mode else self.config.hypotheses_per_round
        headroom_section = (
            f"{self._render_headroom_table()}\n\n{self._render_calibration_summary(cal)}\n\n"
            if ev_mode and cal is not None
            else ""
        )

        if self.config.artifact_kind == "skill_deck":
            sys_prompt = self.adapter.domain_system_prompt
            classes = "rival_paradigm" if crucible_mode else "incumbent_patch, specialist_fusion, rival_paradigm"
            theory_text = theory.to_crucible_markdown(champ) if crucible_mode else theory.to_markdown()
            user_prompt = (
                f"=== ROUND {round_idx}: PROPOSE FALSIFIABLE MECHANISTIC HYPOTHESES ===\n\n"
                f"{headroom_section}{theory_text}\n\n{self._skill_context(hide_champion=crucible_mode)}\n\n"
                f"{self.adapter.diagnostic_api_docs}\n"
                f"Propose {propose_n} distinct changes to the guidance, triggers or escalation rules. "
                "Return one JSON object with a hypotheses array. Each hypothesis needs a claim, "
                "falsifiable_prediction, proposed_test_idea, target_regimes, predicted_regime_deltas "
                f"and an exp_class chosen from {classes}."
            )
        elif crucible_mode:
            # Structurally anti-anchored Rival-Paradigm Crucible:
            # Incumbent source code and incumbent-scoped F# taboos are INTENTIONALLY OMITTED!
            ev_extra = (
                f"- EV PRIORITIZATION ACTIVE: Propose {propose_n} diverse rival paradigms spanning the highest-headroom regimes above; "
                f"Python will mechanically clamp every per-regime delta claim against real headroom and execute ONLY the top {target_k} by calibrated EV/sec.\n"
                if ev_mode
                else ""
            )
            ev_fields = (
                '      "exp_class": "rival_paradigm",\n'
                '      "predicted_regime_deltas": {"regime_a": 8.0, "regime_b": 4.0},\n'
                if ev_mode
                else ""
            )
            user_prompt = (
                f"=== ROUND {round_idx}: RIVAL-PARADIGM CRUCIBLE (PROPOSE COMPETING ARCHITECTURES) ===\n\n"
                f"TRIGGER: {crucible_reason}\n\n"
                f"{headroom_section}"
                f"{theory.to_crucible_markdown(champ)}\n\n"
                f"CURRENT SCOREBOARD (scores & regimes only; incumbent code intentionally hidden):\n"
                f"{self._render_scoreboard()}\n\n"
                f"DIAGNOSTIC CRUCIBLE HARNESS CAPABILITIES (<= {self.config.diagnostic_timeout_s:.0f}s per test):\n"
                f"{self.adapter.diagnostic_api_docs}\n\n"
                f"TASK:\n"
                f"Propose exactly {propose_n} STRUCTURALLY DISTINCT RIVAL PARADIGMS to build from scratch "
                f"as minimal working prototypes and race HEAD-TO-HEAD against `{champ.cid if champ else 'champion'}` (black-box baseline) "
                f"on a small representative DEV slice.\n"
                f"Rules:\n"
                f"{ev_extra}"
                f"- Do NOT tune parameters of the incumbent — its code is hidden on purpose. Design genuinely different algorithm families, "
                f"data layouts, memory/packing patterns, decoders, or search neighborhoods informed by Domain Physics and High-Leverage Techniques.\n"
                f"- Do NOT repeat any failed family already listed under 'Already-Tested Paradigms' unless you explicitly solve its stated failure mechanism.\n"
                f"- Each rival must be a concrete prototypeable intervention runnable head-to-head against the incumbent within {self.config.diagnostic_timeout_s:.0f}s.\n\n"
                "Return ONLY a single ```json ... ``` object with schema:\n"
                "```json\n"
                "{\n"
                '  "hypotheses": [\n'
                "    {\n"
                '      "kind": "rival_paradigm",\n'
                f"{ev_fields}"
                '      "target_regimes": ["regime_a", "regime_b"],\n'
                '      "estimated_upside": "Expected jump vs incumbent if this paradigm works (e.g. +5 to +15 pts on target regimes)",\n'
                '      "claim": "Named rival architecture family and WHY it breaks the incumbent paradigm\'s structural bottleneck.",\n'
                '      "falsifiable_prediction": "Head-to-head quantitative delta vs incumbent on the DEV slice if true vs if false.",\n'
                '      "proposed_test_idea": "Clean-slate prototype of this rival raced head-to-head against champion_cid on 4–8 DEV items."\n'
                "    }\n"
                "  ]\n"
                "}\n"
                "```"
            )
        else:
            champ_block = ""
            if champ is not None:
                champ_block = (
                    f"CURRENT CHAMPION ({champ.cid}, overall={champ.score:.2f}, regimes={champ.regime_scores}):\n"
                    f"```python\n{champ.code}\n```\n"
                )
            comp_note = ""
            if ev_mode and champ is not None:
                comp, comp_regs = self._pick_complementary_specialist(champ)
                if comp is not None:
                    comp_note = (
                        f"COMPLEMENTARY REGIME SPECIALIST AVAILABLE FOR `specialist_fusion`: `{comp.cid}` "
                        f"(overall={comp.score:.2f}, beats champion on {comp_regs}).\n\n"
                    )
            if ev_mode:
                ev_rules = (
                    f"- EV-RANKED CANDIDATE BACKLOG: Propose {propose_n} genuinely distinct candidate experiments spanning:\n"
                    f"    * `incumbent_patch`: targeted algorithmic upgrade to the current champion,\n"
                    f"    * `specialist_fusion`: fusing a winning mechanism from a non-champion regime leader (when available),\n"
                    f"    * `rival_paradigm`: clean-slate competing architecture (if selected, Step 2 builds it CHAMPION-HIDDEN!), and\n"
                    f"    * `decision_measurement` (at most 1-2): ONLY allowed if it specifies an explicit `decision_fork` "
                    f"(e.g. 'if X > 30% build A else build B'); measurements without a decision fork get VoI=0.\n"
                    f"- Python will mechanically clamp every `predicted_regime_deltas` entry against the Grounded Headroom Table above, "
                    f"multiply by each class's empirical hit rate & realization discount, divide by diagnostic cost, and execute ONLY the top {target_k} diverse experiments!\n"
                    f"- Include at least 2 `rival_paradigm` candidates in the backlog so clean-slate paradigms always compete fairly on EV/sec!\n"
                    f"- Do NOT repeat already-confirmed laws or already-falsified hypotheses unless a new prediction anomaly or new paradigm demands re-checking.\n"
                    f"- Every experiment MUST be runnable within {self.config.diagnostic_timeout_s:.0f}s.\n\n"
                )
                schema_body = (
                    '      "exp_class": "incumbent_patch|specialist_fusion|rival_paradigm|decision_measurement",\n'
                    '      "kind": "intervention|rival_paradigm|measurement",\n'
                    '      "target_regimes": ["regime_a", "regime_b"],\n'
                    '      "predicted_regime_deltas": {"regime_a": 6.0, "regime_b": 3.0},\n'
                    '      "decision_fork": "(Required ONLY for decision_measurement: if metric > X build A else build B)",\n'
                    '      "estimated_upside": "Concrete expected overall & regime gain",\n'
                    '      "claim": "Concise mechanistic claim about WHY performance is gained or lost.",\n'
                    '      "falsifiable_prediction": "Quantitative paired delta vs champion expected on the DEV slice if true vs if false.",\n'
                    '      "proposed_test_idea": "Controlled paired A/B prototype vs champion_cid on a small representative DEV slice."\n'
                )
            else:
                ev_rules = (
                    f"- PAYOFF & INTERVENTION DISCIPLINE: At least 2 of the {self.config.hypotheses_per_round} hypotheses MUST be "
                    f"`kind: \"intervention\"` — actually prototyping and A/B-testing a concrete algorithmic change against the champion on a small DEV slice. "
                    f"Reject low-upside forensic micro-questions (such as RNG draw-order artifacts or tiny single-regime quirks) whose upside is small relative to remaining headroom.\n"
                    f"- Do NOT repeat already-confirmed laws or already-falsified hypotheses unless a new prediction anomaly or new paradigm demands re-checking.\n"
                    f"- Prioritize: (1) high-upside interventions on the weakest regimes, (2) explaining large Prediction Audit surprises from the last iteration, "
                    f"and (3) resolving key architectural trade-offs.\n"
                    f"- Every hypothesis MUST have a concrete falsifiable prediction and a diagnostic test runnable within {self.config.diagnostic_timeout_s:.0f}s.\n\n"
                )
                schema_body = (
                    '      "kind": "intervention|measurement",\n'
                    '      "target_regimes": ["regime_a", "regime_b"],\n'
                    '      "estimated_upside": "Concrete expected score gain if confirmed",\n'
                    '      "claim": "Concise mechanistic claim about WHY performance is gained or lost.",\n'
                    '      "falsifiable_prediction": "Quantitative observation expected if true vs if false.",\n'
                    '      "proposed_test_idea": "Exact controlled A/B intervention or measurement on DEV instances."\n'
                )
            user_prompt = (
                f"=== ROUND {round_idx}: PROPOSE FALSIFIABLE MECHANISTIC HYPOTHESES ===\n\n"
                f"{headroom_section}"
                f"{comp_note}"
                f"CURRENT WORKING THEORY (v{theory.version}):\n"
                f"{theory.to_markdown()}\n\n"
                f"FULL EXPERIMENT LOG SO FAR:\n"
                f"{self._render_compact_ledger()}\n\n"
                f"{champ_block}\n"
                f"DIAGNOSTIC TEST HARNESS CAPABILITIES (what your tests can actually run in <= {self.config.diagnostic_timeout_s:.0f}s):\n"
                f"{self.adapter.diagnostic_api_docs}\n\n"
                f"TASK:\n"
                f"Propose exactly {propose_n} crisp, distinct, FALSIFIABLE mechanistic hypotheses "
                f"to test via targeted diagnostic experiments on DEV instances.\n"
                f"Rules:\n"
                f"{ev_rules}"
                "Return ONLY a single ```json ... ``` object with schema:\n"
                "```json\n"
                "{\n"
                '  "hypotheses": [\n'
                "    {\n"
                f"{schema_body}"
                "    }\n"
                "  ]\n"
                "}\n"
                "```"
            )

        txt = self._call_llm(user_prompt, sys_prompt, effort=self.config.effort)
        try:
            data = extract_json_object(txt)
        except ValueError as exc:
            fix_prompt = (
                f"Your previous hypothesis list failed JSON parsing ({exc}).\n"
                f"Previous complete response (preserve ALL {propose_n} hypotheses!):\n{txt[-12000:]}\n\n"
                f'Repair the JSON syntax without dropping any hypotheses and return ONLY ONE strictly valid ```json ... ``` object with key `"hypotheses"` containing {propose_n} items.'
            )
            txt2 = self._call_llm(fix_prompt, sys_prompt, effort="low")
            data = extract_json_object(txt2)
        raw_hyps = [x for x in (data.get("hypotheses") or []) if isinstance(x, dict) and str(x.get("claim", "")).strip()]
        if ev_mode and len(raw_hyps) < target_k:
            regen_prompt = (
                f"Your previous JSON returned only {len(raw_hyps)} valid hypothesis item(s), which is fewer than the required {propose_n} "
                f"(need at least {target_k} concrete interventions/rivals to execute).\n\n"
                + user_prompt
            )
            txt3 = self._call_llm(regen_prompt, sys_prompt, effort=self.config.effort)
            try:
                data3 = extract_json_object(txt3)
                cand3 = [x for x in (data3.get("hypotheses") or []) if isinstance(x, dict) and str(x.get("claim", "")).strip()]
                if len(cand3) > len(raw_hyps):
                    raw_hyps = cand3
            except ValueError:
                pass

        if ev_mode:
            hyps, backlog_audit = self._score_and_select_backlog(
                round_idx,
                raw_hyps,
                target_k=target_k,
                crucible_mode=crucible_mode,
            )
            if log_fn and backlog_audit:
                sel_n = sum(1 for x in backlog_audit if x["selected"])
                log_fn(
                    f"  [EV-Rank] Scored {len(backlog_audit)} backlog candidates -> selected top {sel_n} "
                    f"(eval/diag={cal['cost_ratio']:.1f}x):"
                )
                for row in backlog_audit:
                    mark = "PICK" if row["selected"] else "skip"
                    log_fn(
                        f"    [{mark}] {row['exp_class']:20s} prio={row['priority']:.3f}/s "
                        f"(ev={row['ev']:.3f}, clamp_d={row['clamped_overall']:+.2f}, p={row['p_eff']:.2f}, "
                        f"a={row['alpha_cal']:.2f}, c={row['est_cost_s']:.1f}s) | {row['claim'][:90]}"
                    )
            if not hyps:
                raise RuntimeError(f"EV Backlog selector produced 0 valid hypotheses from {len(raw_hyps)} items: {txt[:300]}")
            return hyps

        hyps: list[Hypothesis] = []
        for item in raw_hyps[: self.config.hypotheses_per_round]:
            if not isinstance(item, dict):
                continue
            h = Hypothesis(
                hid=self.log.next_hid(),
                round_idx=round_idx,
                target_regimes=[str(x) for x in (item.get("target_regimes") or [])],
                claim=str(item.get("claim", "")).strip(),
                falsifiable_prediction=str(item.get("falsifiable_prediction", "")).strip(),
                proposed_test_idea=str(item.get("proposed_test_idea", "")).strip(),
                kind=str(item.get("kind") or ("rival_paradigm" if crucible_mode else "intervention")).strip(),
                estimated_upside=str(item.get("estimated_upside", "")).strip()[:160],
                exp_class="rival_paradigm" if crucible_mode else ("decision_measurement" if str(item.get("kind", "")).lower() == "measurement" else "incumbent_patch"),
            )
            if h.claim:
                self.log.hypotheses.append(h)
                self._append_journal("hypothesis", {"hypothesis": h.to_dict()})
                hyps.append(h)
        if not hyps:
            raise RuntimeError(f"Hypothesizer returned 0 valid hypotheses: {txt[:300]}")
        return hyps

    # ------------------------------------------------------------------
    # Stage 2: Design & Execute Diagnostic Test Cases
    # ------------------------------------------------------------------

    def _design_one_diagnostic(
        self,
        hyp: Hypothesis,
        tid: str,
        *,
        crucible_mode: bool = False,
    ) -> tuple[Hypothesis, str, str, str, str]:
        champ = self.log.champion()
        # Structural anti-anchoring: hide incumbent code whenever running a full Crucible round
        # OR whenever an EV-selected `rival_paradigm` wins a slot on a normal round!
        hide_champ = crucible_mode or (self.config.ev_prioritization and hyp.exp_class == "rival_paradigm")
        if self.config.artifact_kind == "skill_deck":
            sys_prompt = self.adapter.domain_system_prompt
            prompt = (
                f"Design diagnostic {tid} for {hyp.hid}. Test this claim by changing the advice.\n"
                f"{hyp.claim}\n{hyp.proposed_test_idea}\n{hyp.falsifiable_prediction}\n"
                f"{self.adapter.diagnostic_api_docs}\n{self._skill_context(hide_champion=hide_champ)}\n\n"
                f"{_SKILL_OUTPUT}"
            )
            reply = self._call_llm(prompt, sys_prompt)
            return hyp, tid, hyp.proposed_test_idea, reply, sys_prompt
        if hide_champ:
            champ_block = (
                f"INCUMBENT BLACK-BOX BASELINE: `ctx['champion_cid']` = `{champ.cid}` (overall={champ.score:.2f}).\n"
                "Incumbent source code is INTENTIONALLY HIDDEN for this Rival-Paradigm Crucible (do NOT inspect or string-patch `ctx['solver_codes']`). "
                "Write your rival prototype cleanly from scratch as a Python source string, compile/evaluate it via `ctx`, "
                "and benchmark BOTH your rival prototype AND `ctx['champion_cid']` on the exact same small DEV slice!"
                if champ is not None
                else ""
            )
            title = f"=== DESIGN RIVAL-PARADIGM CRUCIBLE TEST {tid} FOR {hyp.hid} ==="
        else:
            blocks = []
            if champ is not None:
                blocks.append(
                    f"CURRENT CHAMPION ({champ.cid}, overall={champ.score:.2f}):\n```python\n{champ.code}\n```"
                )
                if self.config.ev_prioritization and hyp.exp_class == "specialist_fusion":
                    comp, comp_regs = self._pick_complementary_specialist(champ)
                    if comp is not None:
                        blocks.append(
                            f"COMPLEMENTARY REGIME SPECIALIST ({comp.cid}, overall={comp.score:.2f}, beats champion on {comp_regs}):\n"
                            f"```python\n{comp.code}\n```"
                        )
            champ_block = "\n\n".join(blocks)
            title = f"=== DESIGN DIAGNOSTIC TEST CASE {tid} FOR HYPOTHESIS {hyp.hid} ==="
        avail_cids = [c.cid for c in self.log.valid_candidates()[:8]]
        sys_prompt = (
            "You write short, exact, fast Python diagnostic experiments to test algorithmic hypotheses on DEV instances.\n\n"
            + self.adapter.domain_system_prompt
        )
        paired_contract = (
            "- PAIRED SCREENING CONTRACT (REQUIRED FOR EV PROMOTION GATE): Because this is an intervention/rival screen, "
            "run BOTH your prototype AND `ctx['champion_cid']` on the EXACT SAME small paired DEV slice (covering the target regimes), "
            "and include these exact top-level keys in your returned dict:\n"
            "  * `'paired_champ_mean'`: float (incumbent mean score on the tested slice)\n"
            "  * `'paired_variant_mean'`: float (prototype mean score on the tested slice)\n"
            "  * `'paired_delta'`: float (`paired_variant_mean - paired_champ_mean`)\n"
            "  * `'paired_regime_deltas'`: dict[str, float] (per-regime `variant - champ` delta on tested regimes)\n"
            "  * `'slice_regimes'`: list[str] (names of regimes included in the slice)\n"
            if self.config.ev_prioritization and hyp.exp_class != "decision_measurement"
            else ""
        )
        base_prompt = (
            f"{title}\n\n"
            f"HYPOTHESIS ({hyp.hid}, class={hyp.exp_class}, kind={hyp.kind}, upside={hyp.estimated_upside or 'unspecified'}):\n"
            f"  Target regimes: {hyp.target_regimes}\n"
            f"  Claim: {hyp.claim}\n"
            f"  Falsifiable prediction: {hyp.falsifiable_prediction}\n"
            f"  Proposed test idea: {hyp.proposed_test_idea}\n"
            + (f"  Decision fork: {hyp.decision_fork}\n" if hyp.decision_fork else "")
            + "\n"
            f"AVAILABLE ARCHIVE SOLVERS (top 8 valid): {avail_cids}\n\n"
            f"{champ_block}\n\n"
            f"DIAGNOSTIC HARNESS API:\n"
            f"{self.adapter.diagnostic_api_docs}\n\n"
            f"STRICT REQUIREMENTS:\n"
            f"- Define `def run_experiment(ctx) -> dict:` and return a compact JSON-serializable dict of concrete numbers/findings.\n"
            f"- Must finish WELL UNDER {self.config.diagnostic_timeout_s:.0f}s total (aim for 2–8s: use a small targeted subset of DEV items, NOT the whole DEV set!).\n"
            f"- If testing a new or modified candidate, pass its complete Python source string to the compile/eval helper in `ctx` "
            f"(NEVER use `exec`, `eval`, `open`, `os`, `sys`, or `subprocess`).\n"
            f"{paired_contract}"
            f"- Include a clear `'verdict_signal'` key summarizing the head-to-head delta / decisive measurement.\n\n"
            "Format:\n"
            "Method: <one sentence describing the controlled measurement>\n"
            "```python\n"
            "def run_experiment(ctx):\n"
            "    ...\n"
            "    return {...}\n"
            "```"
        )

        txt = self._call_llm(base_prompt, sys_prompt, effort=self.config.effort)
        m_meth = re.search(r"Method:\s*(.+)", txt)
        method = m_meth.group(1).strip()[:240] if m_meth else hyp.proposed_test_idea[:240]
        code = extract_python_block(txt, required_symbol="def run_experiment")
        return hyp, tid, method, code, sys_prompt

    def _execute_one_diagnostic(self, hyp: Hypothesis, tid: str, method: str, code: str, sys_prompt: str) -> DiagnosticRun:
        repaired = False
        ok = False
        result: Any = None
        stdout = ""
        error: str | None = None
        total_dt = 0.0
        skills = self.config.artifact_kind == "skill_deck"
        reply = code

        for attempt in range(self.config.diagnostic_repair_retries + 1):
            if skills:
                code, error = self._read_candidate(reply)
            else:
                error = None if code.strip() else "No `def run_experiment(ctx)` block found"
            if error is None:
                ok, result, stdout, error, dt = self.adapter.run_diagnostic(
                    code, self.log.candidates, timeout_s=self.config.diagnostic_timeout_s
                )
                total_dt += dt
            if ok:
                break
            if attempt >= self.config.diagnostic_repair_retries:
                break
            repaired = True
            if skills:
                reply = self._call_llm(_skill_repair_prompt(str(error), reply), sys_prompt, effort="low")
                continue
            repair_prompt = (
                f"Your diagnostic script for {hyp.hid} failed with error:\n"
                f"  {error}\n"
                f"Captured stdout:\n{stdout[:600]}\n\n"
                f"Previous code:\n```python\n{code}\n```\n\n"
                f"Fix the bug and make sure it finishes in <= {max(4.0, self.config.diagnostic_timeout_s - 2.0):.0f}s. "
                "Return ONLY the repaired ```python ... ``` block defining `run_experiment(ctx)`."
            )
            txt2 = self._call_llm(repair_prompt, sys_prompt, effort="low")
            new_code = extract_python_block(txt2, required_symbol="def run_experiment")
            if new_code.strip():
                code = new_code

        return DiagnosticRun(
            tid=tid,
            round_idx=hyp.round_idx,
            hid=hyp.hid,
            method=method,
            code=code,
            ok=ok,
            result=result,
            stdout=stdout[:1200],
            error=error,
            elapsed_s=round(total_dt, 3),
            repaired=repaired,
        )

    def run_diagnostics(self, hyps: list[Hypothesis], *, crucible_mode: bool = False) -> list[DiagnosticRun]:
        tids = [f"T{len(self.log.diagnostics) + i + 1:02d}" for i in range(len(hyps))]
        workers = max(1, min(self.config.max_workers, len(hyps)))
        # Always design diagnostic scripts in parallel (fast LLM wall time)
        if workers > 1 and len(hyps) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                designed = list(
                    ex.map(
                        lambda pair: self._design_one_diagnostic(pair[0], pair[1], crucible_mode=crucible_mode),
                        zip(hyps, tids),
                    )
                )
        else:
            designed = [self._design_one_diagnostic(h, tid, crucible_mode=crucible_mode) for h, tid in zip(hyps, tids)]

        # Execute in parallel on CPU domains, or sequentially on single-GPU domains for uncontended timing
        if self.config.parallel_diagnostic_execution and workers > 1 and len(designed) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(lambda d: self._execute_one_diagnostic(*d), designed))
        else:
            runs = [self._execute_one_diagnostic(*d) for d in designed]

        hyp_by_id = {h.hid: h for h in hyps}
        for run in runs:
            h = hyp_by_id.get(run.hid)
            if h is not None:
                self._extract_paired_diagnostic_metrics(run, h)
            self.log.diagnostics.append(run)
            self.total_diagnostic_cpu_s += run.elapsed_s
            self._append_journal("diagnostic", {"diagnostic": run.to_dict()})
        return runs

    # ------------------------------------------------------------------
    # Stage 3: Synthesize Experiment Log -> Update Working Theory
    # ------------------------------------------------------------------

    def synthesize_theory(
        self,
        round_idx: int,
        new_diagnostics: list[DiagnosticRun],
        *,
        is_final_wrapup: bool = False,
        crucible_mode: bool = False,
    ) -> WorkingTheory:
        prev = self.log.current_theory()
        diag_blocks: list[str] = []
        for d in new_diagnostics:
            if d.ok:
                diag_blocks.append(
                    f"--- {d.tid} (testing {d.hid}, elapsed={d.elapsed_s:.2f}s) ---\n"
                    f"Method: {d.method}\n"
                    f"Measured result:\n{_truncate_json(d.result, 5000)}\n"
                    + (f"Stdout:\n{d.stdout[:600]}\n" if d.stdout.strip() else "")
                )
            else:
                diag_blocks.append(
                    f"--- {d.tid} (testing {d.hid}, FAILED after {d.elapsed_s:.2f}s) ---\n"
                    f"Method: {d.method}\nError: {d.error}\n"
                )
        diag_section = "\n".join(diag_blocks) if diag_blocks else "(No new diagnostic tests — incorporating latest fitness evaluation outcome.)"

        unaudited_iters = [c for c in self.log.candidates if c.round_idx > 0 and c.cid not in self._audited_iter_cids]
        iter_blocks: list[str] = []
        for c in unaudited_iters:
            if c.invalid:
                outcome = f"INVALID ({c.error or 'crash'})"
            elif c.exited_early:
                outcome = f"EARLY_EXIT@{c.exit_stage} (pred={c.predicted_score}; {c.exit_reason or ''})"
            else:
                d_txt = f"{c.actual_overall_delta:+.2f}" if c.actual_overall_delta is not None else "N/A"
                reg_d = ", ".join(f"{k}={v:+.2f}" for k, v in c.actual_regime_deltas.items())
                outcome = f"overall={c.score:.2f} (delta={d_txt} vs {c.parent_cid}) | all_regime_deltas: {{{reg_d}}}"
            iter_blocks.append(
                f"--- {c.cid} (Round {c.round_idx}, parent={c.parent_cid}, laws={c.laws_used}) ---\n"
                f"  Change: {c.hypothesis}\n"
                f"  Pre-registered prediction: overall_delta={c.predicted_overall_delta}, regimes={c.predicted_regime_effects}\n"
                f"  Actual fitness outcome: {outcome}"
            )
        new_iter_section = (
            "\n".join(iter_blocks)
            if iter_blocks
            else "(No new fitness iterations completed since the previous theory version.)"
        )

        paradigm_switch_note = ""
        if self._pending_paradigm_switch:
            paradigm_switch_note = (
                f"PARADIGM SWITCH OCCURRED: {self._pending_paradigm_switch}\n"
                "Archive the old paradigm cleanly into `tested_paradigms`, keep ALL invariant `domain_physics` (`P#`), "
                "and reset `confirmed_laws` (`L#`) and `falsified_hypotheses` (`F#`) to ONLY mechanisms verified/falsified on the NEW active paradigm!\n\n"
            )
        crucible_note = (
            "THIS WAS A RIVAL-PARADIGM CRUCIBLE ROUND: record EVERY rival architecture tested in `tested_paradigms` "
            "(with exact head-to-head crucible deltas vs incumbent, strengths, and limits), update `domain_physics` (`P#`) "
            "with any algorithm-agnostic findings, and highlight which rival prototype (if any) beat the incumbent overall or on key lagging regimes.\n\n"
            if crucible_mode
            else ""
        )

        sys_prompt = (
            "You are the lead empirical scientist maintaining a two-layer cumulative, evidence-backed Working Theory across rounds.\n"
            "STRICTLY separate Layer 1 `domain_physics` (algorithm-agnostic truths about the problem instances/bounds, IDs `P1..P8`) "
            "from Layer 2 active-paradigm findings (`confirmed_laws` `L#` and `falsified_hypotheses` `F#` scoped to the current architecture), "
            "and maintain the `tested_paradigms` ledger across architectural families."
        )
        phase_label = (
            f"FINAL SYNTHESIS (after Round {round_idx} fitness evaluation)"
            if is_final_wrapup
            else (
                f"ROUND {round_idx} [CRUCIBLE]: SYNTHESIZE RIVAL CRUCIBLES -> WORKING THEORY v{prev.version + 1}"
                if crucible_mode
                else f"ROUND {round_idx}: SYNTHESIZE EXPERIMENT LOG -> WORKING THEORY v{prev.version + 1}"
            )
        )
        user_prompt = (
            f"=== {phase_label} ===\n\n"
            f"{paradigm_switch_note}{crucible_note}"
            f"PREVIOUS WORKING THEORY (v{prev.version}, CARRY THIS FORWARD AND BUILD ON IT):\n"
            f"```json\n{json.dumps(prev.to_dict(), indent=2)}\n```\n\n"
            f"NEW FITNESS EVALUATION(S) SINCE LAST THEORY UPDATE (MUST BE AUDITED!):\n"
            f"{new_iter_section}\n\n"
            f"FULL EXPERIMENT LOG (all prior hypotheses, tests, and ALL fitness iterations including regressions & exits):\n"
            f"{self._render_compact_ledger()}\n\n"
            f"NEW ROUND {round_idx} DIAGNOSTIC TEST RESULTS:\n"
            f"{diag_section}\n\n"
            "TASK:\n"
            "1. Assign a verdict (`confirmed`, `falsified`, `refined`, or `inconclusive`) and concise 1-sentence takeaway to each new hypothesis/test.\n"
            "2. Audit any new fitness evaluation(s) since the last theory update: compare pre-registered predictions vs. actual score & per-regime deltas.\n"
            "3. Produce the updated two-layer `working_theory` JSON by EVOLVING (not wiping!) the previous Working Theory:\n"
            "   - `domain_physics` (`P1..P8`): algorithm-agnostic facts about the instances, lower bounds, and bottlenecks (NEVER drop valid `P#`!).\n"
            "   - `active_paradigm`: crisp name for the current champion's architecture family.\n"
            "   - `tested_paradigms` (<= 10 entries): every distinct architecture family explored so far + its best score/cid + strengths + apparent ceiling.\n"
            "   - `confirmed_laws` (`L#`, <= 10) & `falsified_hypotheses` (`F#`, <= 12): scoped strictly to the ACTIVE paradigm (carry forward unless a paradigm switch archived the old paradigm!).\n"
            "   - Keep crisp and bounded (target <= 800 words total): 1 sharp entry per regime in `bottleneck_diagnosis`, "
            "<= 5 `prediction_audit` bullets (most recent 2-3 rounds only), <= 5 `open_questions`, <= 8 `design_principles`.\n\n"
            "Return ONLY ONE ```json ... ``` object with exact schema:\n"
            "```json\n"
            "{\n"
            '  "hypothesis_verdicts": [\n'
            '    {"hid": "H01", "status": "confirmed|falsified|refined|inconclusive", "verdict_note": "...", "test_takeaways": {"T01": "..."}}\n'
            "  ],\n"
            '  "working_theory": {\n'
            '    "changelog": "1-3 sentences stating what changed this round.",\n'
            '    "active_paradigm": "short_name_of_current_champion_architecture",\n'
            '    "summary": "3-5 sentence cumulative mechanistic model of the problem.",\n'
            '    "domain_physics": [{"id": "P1", "claim": "Algorithm-agnostic fact about problem/bounds", "scope": "regimes", "evidence": "T01"}],\n'
            '    "tested_paradigms": [{"name": "family_name", "best_cid": "ed_r01_i01", "best_score": 60.0, "strengths": "...", "apparent_ceiling": "..."}],\n'
            '    "confirmed_laws": [{"id": "L1", "claim": "...", "evidence": "T01, I01", "scope": "all or regimes", "effect_size": "+X pts or Yx"}],\n'
            '    "falsified_hypotheses": [{"id": "F1", "claim": "...", "evidence": "T02", "why_failed": "...", "revisit_condition": "..."}],\n'
            '    "bottleneck_diagnosis": {"regime_name": "Measured cause of remaining gap + concrete headroom"},\n'
            '    "prediction_audit": ["I01 predicted +2.0 overall -> actual +3.1"],\n'
            '    "open_questions": ["Highest-value unanswered causal question for next round"],\n'
            '    "design_principles": ["Concrete architectural rule grounded in confirmed laws"]\n'
            "  }\n"
            "}\n"
            "```"
        )

        txt = self._call_llm(user_prompt, sys_prompt, effort=self.config.synthesis_effort)
        try:
            data = extract_json_object(txt)
        except ValueError as exc:
            fix_prompt = (
                f"Your previous response failed JSON parsing ({exc}).\n"
                f"Previous complete response:\n{txt[-12000:]}\n\n"
                "Repair the JSON syntax without dropping fields and return ONLY ONE strictly valid ```json ... ``` object following the exact schema requested."
            )
            txt2 = self._call_llm(fix_prompt, sys_prompt, effort="low")
            data = extract_json_object(txt2)

        # Apply verdicts back onto ExperimentLog hypotheses & diagnostic takeaways
        for hv in data.get("hypothesis_verdicts") or []:
            if not isinstance(hv, dict):
                continue
            hid = str(hv.get("hid", "")).strip()
            status = str(hv.get("status", "inconclusive")).strip().lower()
            note = str(hv.get("verdict_note", "")).strip()
            for h in self.log.hypotheses:
                if h.hid == hid:
                    h.status = status
                    h.verdict_note = note
                    self._append_journal("hypothesis_update", {"hid": hid, "status": status, "verdict_note": note})
            for tid, tk in (hv.get("test_takeaways") or {}).items():
                for d in self.log.diagnostics:
                    if d.tid == str(tid):
                        d.takeaway = str(tk).strip()[:280]

        wt_raw = data.get("working_theory") if isinstance(data.get("working_theory"), dict) else data
        switched = bool(self._pending_paradigm_switch)
        new_phys = [dict(x) for x in (wt_raw.get("domain_physics") or prev.domain_physics) if isinstance(x, dict)]
        new_tested = [dict(x) for x in (wt_raw.get("tested_paradigms") or prev.tested_paradigms) if isinstance(x, dict)]
        new_laws = [dict(x) for x in (wt_raw.get("confirmed_laws") if wt_raw.get("confirmed_laws") is not None else ([] if switched else prev.confirmed_laws)) if isinstance(x, dict)]
        new_fals = [dict(x) for x in (wt_raw.get("falsified_hypotheses") if wt_raw.get("falsified_hypotheses") is not None else ([] if switched else prev.falsified_hypotheses)) if isinstance(x, dict)]
        changelog_txt = str(wt_raw.get("changelog", "")).strip() or f"Updated after Round {round_idx}."

        # Always protect invariant domain_physics (P#) from silent drops
        new_p_ids = {str(x.get("id", "")) for x in new_phys}
        for old_p in prev.domain_physics:
            oid = str(old_p.get("id", ""))
            if oid and oid not in new_p_ids and oid not in changelog_txt and len(new_phys) < 10:
                new_phys.append(dict(old_p))
                new_p_ids.add(oid)
        # Protect active-paradigm laws/falsifications unless a paradigm switch intentionally archived them
        if not switched:
            new_law_ids = {str(x.get("id", "")) for x in new_laws}
            for old_l in prev.confirmed_laws:
                oid = str(old_l.get("id", ""))
                if oid and oid not in new_law_ids and oid not in changelog_txt and len(new_laws) < 12:
                    new_laws.append(dict(old_l))
                    new_law_ids.add(oid)
            new_fal_ids = {str(x.get("id", "")) for x in new_fals}
            for old_f in prev.falsified_hypotheses:
                oid = str(old_f.get("id", ""))
                if oid and oid not in new_fal_ids and oid not in changelog_txt and len(new_fals) < 14:
                    new_fals.append(dict(old_f))
                    new_fal_ids.add(oid)

        raw_audit = [str(x)[:360] for x in (wt_raw.get("prediction_audit") or prev.prediction_audit)]
        new_theory = WorkingTheory(
            version=prev.version + 1,
            round_idx=round_idx,
            changelog=changelog_txt[:500],
            active_paradigm=str(wt_raw.get("active_paradigm") or prev.active_paradigm).strip()[:120],
            summary=str(wt_raw.get("summary", prev.summary)).strip()[:1200],
            domain_physics=new_phys[:10],
            tested_paradigms=new_tested[:12],
            confirmed_laws=new_laws[:12],
            falsified_hypotheses=new_fals[:14],
            bottleneck_diagnosis={
                str(k): str(v)[:320] for k, v in (wt_raw.get("bottleneck_diagnosis") or prev.bottleneck_diagnosis).items()
            },
            prediction_audit=raw_audit[:6],
            open_questions=[str(x)[:280] for x in (wt_raw.get("open_questions") or prev.open_questions)][:5],
            design_principles=[str(x)[:280] for x in (wt_raw.get("design_principles") or prev.design_principles)][:8],
        )
        self._pending_paradigm_switch = None
        self.log.theories.append(new_theory)
        for c in unaudited_iters:
            self._audited_iter_cids.add(c.cid)
        fname = "theory_final.md" if is_final_wrapup else f"theory_r{round_idx:02d}_v{new_theory.version:02d}.md"
        self._save_theory_file(new_theory, fname)
        self._append_journal("theory", {"theory": new_theory.to_dict()})
        return new_theory

    # ------------------------------------------------------------------
    # Stage 4: Design Iteration(s) from Working Theory
    # ------------------------------------------------------------------

    def _pick_complementary_specialist(self, champ: CandidateRecord) -> tuple[CandidateRecord | None, list[str]]:
        best_gain = 0.0
        best_spec: CandidateRecord | None = None
        best_regs: list[str] = []
        for c in self.log.valid_candidates():
            if c.cid == champ.cid or not c.regime_scores:
                continue
            gains = [
                (c.regime_scores[r] - champ.regime_scores.get(r, 0.0), r)
                for r in self.adapter.regime_names
                if r in c.regime_scores and c.regime_scores[r] > champ.regime_scores.get(r, 0.0) + 0.3
            ]
            tot = sum(g for g, _ in gains)
            if tot > best_gain:
                best_gain = tot
                best_spec = c
                best_regs = [r for _, r in sorted(gains, reverse=True)]
        return best_spec, best_regs

    def design_iteration(
        self,
        round_idx: int,
        slot_idx: int = 0,
        *,
        crucible_mode: bool = False,
        crucible_diagnostics: list[DiagnosticRun] | None = None,
        exp_class: str = "incumbent_patch",
    ) -> dict[str, Any]:
        theory = self.log.current_theory()
        champ = self.log.champion()
        assert champ is not None, "Need at least one valid seed candidate"
        sys_prompt = self.adapter.domain_system_prompt

        skills = self.config.artifact_kind == "skill_deck"
        if skills:
            theory_text = theory.to_crucible_markdown(champ) if crucible_mode else theory.to_markdown()
            evidence = "\n\n".join(
                f"{d.tid}: {d.method}\n{_truncate_json(d.result, 3200)}\n{d.code}"
                for d in crucible_diagnostics or [] if d.ok
            )
            user_prompt = (
                f"=== ROUND {round_idx}: DESIGN THEORY-DRIVEN ITERATION ===\n\n"
                f"{theory_text}\n\n{self._skill_context(hide_champion=crucible_mode)}\n\n"
                f"Diagnostic decks and results:\n{evidence}\n"
                "Use the measured failures and gains to improve the advice. Explain the expected "
                f"effect briefly in the deck's notes field.\n{_SKILL_OUTPUT}"
            )
        elif crucible_mode:
            # Structurally anti-anchored Rival-Paradigm Crucible design:
            # Physically OMIT incumbent & specialist source code and incumbent-scoped F# taboos!
            proto_blocks: list[str] = []
            for d in crucible_diagnostics or []:
                status_s = f"OK ({d.elapsed_s:.2f}s)" if d.ok else f"FAILED ({d.error})"
                res_s = _truncate_json(d.result, 3200) if d.ok else "(failed)"
                code_s = d.code[:6000] + ("\n# ... [truncated]" if len(d.code) > 6000 else "")
                proto_blocks.append(
                    f"### Crucible Prototype {d.tid} (for {d.hid}) — {status_s}\n"
                    f"Method: {d.method}\n"
                    f"Measured Head-to-Head Result:\n```json\n{res_s}\n```\n"
                    f"Prototype Diagnostic Script:\n```python\n{code_s}\n```"
                )
            proto_section = (
                "\n\n".join(proto_blocks)
                if proto_blocks
                else "(No Step-2 crucible prototypes recorded; design cleanly from Domain Physics and High-Leverage Techniques.)"
            )
            slot_directive = (
                "CLEAN-SLATE RIVAL PARADIGM IMPLEMENTATION: Build a complete, production-grade solver implementing the "
                "STRONGEST rival architecture from this round's Crucible experiments (or the cleanest synthesis of winning rival "
                "mechanisms). Incumbent source code is intentionally hidden so you do NOT anchor on incumbent patches. "
                "Fix any timing, overhead, edge-case, or weak-regime gap revealed by the Crucible measurements."
                if slot_idx == 0
                else (
                    f"ALTERNATIVE RIVAL PARADIGM (slot {slot_idx + 1}): Build a distinct clean-slate rival architecture "
                    "from a DIFFERENT Crucible prototype (do NOT duplicate slot 1)."
                )
            )
            user_prompt = (
                f"=== ROUND {round_idx} [CRUCIBLE]: DESIGN CLEAN-SLATE RIVAL ITERATION (slot {slot_idx + 1}/{self.config.candidates_per_round}) ===\n\n"
                f"DIRECTIVE: {slot_directive}\n\n"
                f"{theory.to_crucible_markdown(champ)}\n\n"
                f"CURRENT SCOREBOARD (scores & regimes only; incumbent code intentionally hidden):\n"
                f"{self._render_scoreboard()}\n\n"
                f"THIS ROUND'S RIVAL CRUCIBLE PROTOTYPES & HEAD-TO-HEAD RESULTS:\n"
                f"{proto_section}\n\n"
                "REQUIREMENTS:\n"
                "- Build a COMPLETE, clean-slate, self-contained solver grounded in Domain Physics (`P#`) and the winning Crucible prototype(s) above.\n"
                "- Do NOT rely on any external state or incumbent code; ensure every edge case and time/accuracy/round-trip requirement is strictly satisfied.\n"
                f"- Pre-register falsifiable quantitative predictions for how this clean-slate rival will score vs. incumbent `{champ.cid}` (overall delta and per-regime effects).\n\n"
                "Return TWO blocks in order:\n"
                "1. A ```json ... ``` metadata block:\n"
                "```json\n"
                "{\n"
                f'  "parent_cid": "{champ.cid}",\n'
                '  "paradigm_name": "short_name_of_this_rival_architecture",\n'
                '  "laws_used": ["P1", "T01"],\n'
                '  "hypothesis": "One concise sentence naming the rival architecture and why it beats the incumbent on target regimes.",\n'
                '  "predicted_overall_delta": 2.5,\n'
                '  "predicted_regime_effects": {"regime_name": "+5.0 (reason)", "other_regime": "~0.0"}\n'
                "}\n"
                "```\n"
                "2. ONE complete self-contained ```python ... ``` module implementing the rival solver."
            )
        else:
            comp, comp_regs = self._pick_complementary_specialist(champ)
            parent_blocks = [
                (
                    f"CURRENT CHAMPION ({champ.cid}, overall={champ.score:.2f}, regimes={champ.regime_scores}):\n"
                    f"```python\n{champ.code}\n```"
                )
            ]
            if comp is not None:
                parent_blocks.append(
                    f"COMPLEMENTARY REGIME SPECIALIST ({comp.cid}, overall={comp.score:.2f}, beats champion on {comp_regs}, "
                    f"regimes={comp.regime_scores}):\n```python\n{comp.code}\n```"
                )
            if crucible_diagnostics:
                win_blocks = []
                for d in crucible_diagnostics:
                    if not d.ok:
                        continue
                    res_s = _truncate_json(d.result, 2400)
                    code_s = d.code[:4500] + ("\n# ... [truncated]" if len(d.code) > 4500 else "")
                    pd_s = f"paired_delta={d.paired_delta:+.3g}" if d.paired_delta is not None else "OK"
                    win_blocks.append(
                        f"VERIFIED STEP-2 WINNING PROTOTYPE ({d.tid} for {d.hid}, class={d.exp_class or exp_class}, {pd_s}):\n"
                        f"Measured result:\n```json\n{res_s}\n```\n"
                        f"Prototype script:\n```python\n{code_s}\n```"
                    )
                if win_blocks:
                    parent_blocks.append("\n\n".join(win_blocks))
            slot_directive = (
                "Design the SINGLE highest-conviction next algorithm iteration directly derived from the Working Theory"
                + (" and the verified winning Step-2 prototype above." if crucible_diagnostics else ".")
                if slot_idx == 0
                else (
                    f"Design an ALTERNATIVE candidate (slot {slot_idx + 1}) testing a distinct mechanism or bolder architectural "
                    "re-synthesis from the Working Theory's design principles (do NOT duplicate slot 1)."
                )
            )
            user_prompt = (
                f"=== ROUND {round_idx}: DESIGN THEORY-DRIVEN ITERATION (slot {slot_idx + 1}/{self.config.candidates_per_round}) ===\n\n"
                f"DIRECTIVE: {slot_directive}\n\n"
                f"DEVELOPING WORKING THEORY (v{theory.version}):\n"
                f"{theory.to_markdown()}\n\n"
                f"COMPACT EXPERIMENT LOG (avoid repeating failed tweaks and dead ends!):\n"
                f"{self._render_compact_ledger()}\n\n"
                + "\n\n".join(parent_blocks)
                + "\n\n"
                "REQUIREMENTS:\n"
                "- Ground your changes explicitly in Domain Physics (`P#`), Confirmed Laws (`L#`), and Bottleneck Diagnosis above.\n"
                "- Preserve load-bearing mechanisms that the Working Theory confirmed; do NOT reintroduce falsified approaches (`F#`) unless changing paradigm.\n"
                "- If a Complementary Regime Specialist beats the champion on lagging regimes, fuse its winning mechanism cleanly.\n"
                "- Pre-register falsifiable quantitative predictions for how this iteration will move overall score and each regime vs. its parent.\n\n"
                "Return TWO blocks in order:\n"
                "1. A ```json ... ``` metadata block:\n"
                "```json\n"
                "{\n"
                f'  "parent_cid": "{champ.cid}",\n'
                '  "laws_used": ["L1", "L2"],\n'
                '  "hypothesis": "One concise sentence describing the causal mechanism change and why it should lift the target regimes.",\n'
                '  "predicted_overall_delta": 1.5,\n'
                '  "predicted_regime_effects": {"regime_name": "+2.5 (reason)", "other_regime": "~0.0"}\n'
                "}\n"
                "```\n"
                "2. ONE complete self-contained ```python ... ``` module implementing the solver."
            )

        t0 = time.perf_counter()
        txt = self._call_llm(user_prompt, sys_prompt, effort=self.config.effort)
        code = self._validated_iteration(txt)
        meta: dict[str, Any] = {}
        if skills:
            if code:
                meta["hypothesis"] = json.loads(code).get("notes", "")
        else:
            try:
                meta = extract_json_object(txt)
            except ValueError:
                meta = {"parent_cid": champ.cid, "hypothesis": "", "laws_used": [], "predicted_overall_delta": None}

        pred_delta = meta.get("predicted_overall_delta")
        try:
            pred_delta_f = float(pred_delta) if pred_delta is not None else None
        except (TypeError, ValueError):
            pred_delta_f = None

        return {
            "parent_cid": str(meta.get("parent_cid") or champ.cid),
            "paradigm_name": str(meta.get("paradigm_name") or "").strip()[:100],
            "crucible_rival": bool(crucible_mode),
            "exp_class": "rival_paradigm" if crucible_mode else exp_class,
            "laws_used": [str(x) for x in (meta.get("laws_used") or [])],
            "hypothesis": str(meta.get("hypothesis") or "").strip()[:280],
            "predicted_overall_delta": pred_delta_f,
            "predicted_regime_effects": {
                str(k): str(v) for k, v in (meta.get("predicted_regime_effects") or {}).items()
            },
            "code": code,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------
    # Stage 5: Evaluate Fitness & Compute Predicted-vs-Actual Deltas
    # ------------------------------------------------------------------

    @staticmethod
    def _runtime_bug_summary(rec: CandidateRecord) -> str | None:
        """Return a concrete bug description if an evaluated iteration crashed or had runtime/correctness/timeout errors."""
        errs = [str(e) for e in (rec.extra.get("errors") or []) if str(e).strip()]
        if rec.invalid:
            detail = rec.error or ("; ".join(errs[:5]) if errs else "invalid candidate")
            return f"Candidate INVALID: {detail}"
        if errs:
            return f"{len(errs)} runtime/verification/timeout error(s): " + "; ".join(errs[:6])
        return None

    def _repair_iteration_code(self, code: str, bug_summary: str, rec: CandidateRecord) -> str:
        sys_prompt = self.adapter.domain_system_prompt
        reg_txt = json.dumps(rec.regime_scores, sort_keys=True) if rec.regime_scores else "{}"
        skills = self.config.artifact_kind == "skill_deck"
        prompt = _skill_repair_prompt(bug_summary, code) if skills else (
            f"=== POST-EVALUATION BUG FIX FOR {rec.cid} ===\n\n"
            f"Your iteration failed or hit runtime/correctness/timeout bugs during DEV evaluation:\n"
            f"  {bug_summary}\n"
            f"Partial regime scores observed: {reg_txt}\n\n"
            f"Buggy code:\n```python\n{code}\n```\n\n"
            "TASK:\n"
            "Fix the exact root-cause bug(s) (correctness, edge cases, feasibility, round-trip, numerical accuracy, or per-item time budget) "
            "while preserving the core algorithmic design. Do NOT strip out the mechanism unless the mechanism itself violates the contract.\n"
            "Return ONLY ONE complete, self-contained repaired ```python ... ``` module."
        )
        txt = self._call_llm(prompt, sys_prompt, effort=self.config.effort)
        return self._validated_iteration(txt, bugfix=True)

    def evaluate_iteration(
        self,
        round_idx: int,
        spec: dict[str, Any],
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> CandidateRecord:
        self._iter_counter += 1
        base_cid = f"ed_r{round_idx:02d}_i{self._iter_counter:02d}"
        parent_cid = spec["parent_cid"]
        parent = self.log.candidate_by_id(parent_cid) or self.log.champion()

        def _eval_once(code_str: str, cid: str) -> CandidateRecord:
            rec = self.adapter.evaluate_candidate(
                code_str,
                cid,
                self.log.candidates,
                parent_cid=parent.cid if parent else None,
            )
            rec.round_idx = round_idx
            rec.parent_cid = parent.cid if parent else parent_cid
            rec.hypothesis = spec["hypothesis"]
            rec.laws_used = spec["laws_used"]
            rec.predicted_overall_delta = spec["predicted_overall_delta"]
            rec.predicted_regime_effects = spec["predicted_regime_effects"]
            if spec.get("crucible_rival"):
                rec.extra["crucible_rival"] = True
            if spec.get("paradigm_name"):
                rec.extra["paradigm_name"] = str(spec["paradigm_name"])
            if spec.get("exp_class"):
                rec.extra["exp_class"] = str(spec["exp_class"])

            if parent is not None and not rec.invalid and not rec.exited_early and rec.score is not None and parent.score is not None:
                rec.actual_overall_delta = round(rec.score - parent.score, 4)
                rec.actual_regime_deltas = {
                    r: round(rec.regime_scores[r] - parent.regime_scores[r], 4)
                    for r in self.adapter.regime_names
                    if r in rec.regime_scores and r in parent.regime_scores
                }
            self.log.candidates.append(rec)
            self.total_eval_cpu_s += rec.eval_cpu_s
            self._append_journal("iteration", {"candidate": rec.to_journal_dict(include_item_scores=True)})
            return rec

        best_rec = _eval_once(spec["code"], base_cid)
        cur_code = spec["code"]

        for fix_attempt in range(1, self.config.max_bugfix_retries + 1):
            bug = self._runtime_bug_summary(best_rec)
            if bug is None:
                break
            if self.config.eval_cpu_budget_s is not None and self.total_cpu_s >= self.config.eval_cpu_budget_s:
                break
            if self.config.max_llm_calls is not None and self.llm_calls >= self.config.max_llm_calls:
                break
            self.n_bugfix_reruns += 1
            if log_fn:
                log_fn(f"  ! Bug detected in {best_rec.cid}: {bug[:180]} -> running bugfix rerun {fix_attempt}/{self.config.max_bugfix_retries}...")
            fixed_code = self._repair_iteration_code(cur_code, bug, best_rec)
            if not fixed_code.strip() or fixed_code.strip() == cur_code.strip():
                if log_fn:
                    log_fn(f"  ! Bugfix {fix_attempt} produced identical/empty code; stopping bugfix retries.")
                break
            cur_code = fixed_code
            fixed_rec = _eval_once(fixed_code, f"{base_cid}_fix{fix_attempt}")
            # Keep whichever attempt is cleaner / higher scoring
            old_errs = len(best_rec.extra.get("errors") or [])
            new_errs = len(fixed_rec.extra.get("errors") or [])
            improved = (
                (best_rec.invalid and not fixed_rec.invalid)
                or (
                    not fixed_rec.invalid
                    and (new_errs < old_errs or (new_errs == old_errs and (fixed_rec.score or -1e9) > (best_rec.score or -1e9)))
                )
            )
            if improved:
                best_rec = fixed_rec
            if self._runtime_bug_summary(fixed_rec) is None:
                if log_fn:
                    log_fn(f"  + Bugfix {fixed_rec.cid} CLEAN (0 errors, DEV={fixed_rec.score:.2f})!")
                break

        return best_rec

    # ------------------------------------------------------------------
    # Full Closed Loop
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        resume: bool = True,
        progress_fn: Callable[[str], None] | None = None,
        vol_commit_fn: Callable[[], None] | None = None,
        run_final_wrapup: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        live_log = self.config.out_dir / "live_progress.log"
        audit_log = self.config.out_dir / "round_audit.log"

        def log_msg(s: str) -> None:
            if progress_fn:
                progress_fn(s)
            else:
                print(s, flush=True)
            with live_log.open("a", encoding="utf-8") as fh:
                fh.write(s + "\n")

        self.initialize(resume=resume)
        start_round = self._round_completed + 1
        stopped_reason = "completed_rounds"

        for r in range(start_round, self.config.rounds + 1):
            if self.config.eval_cpu_budget_s is not None and self.total_cpu_s >= self.config.eval_cpu_budget_s:
                stopped_reason = "cpu_budget_reached"
                break
            if self.config.max_llm_calls is not None and self.llm_calls >= self.config.max_llm_calls:
                stopped_reason = "llm_call_limit_reached"
                break
            if self.config.timeout_s is not None and (time.perf_counter() - t0) >= self.config.timeout_s:
                stopped_reason = "timeout_reached"
                break

            crucible_mode, crucible_reason = self._should_run_crucible(r)
            prev_champ = self.log.champion()
            prev_best_score = float(prev_champ.score) if prev_champ and prev_champ.score is not None else -1e18
            prev_champ_cid = prev_champ.cid if prev_champ else None
            mode_tag = " [CRUCIBLE]" if crucible_mode else ""
            if crucible_mode:
                log_msg(f"\n=== [Round {r}/{self.config.rounds}] RIVAL-PARADIGM CRUCIBLE TRIGGERED: {crucible_reason} ===")

            log_msg(
                f"\n[Round {r}/{self.config.rounds}]{mode_tag} Step 1/5: "
                f"Proposing {'rival paradigms (incumbent code hidden)' if crucible_mode else ('EV-ranked candidate backlog' if self.config.ev_prioritization else 'hypotheses')} "
                f"(from Theory v{self.log.current_theory().version})..."
            )
            hyps = self.propose_hypotheses(
                r,
                crucible_mode=crucible_mode,
                crucible_reason=crucible_reason,
                log_fn=log_msg,
            )
            for h in hyps:
                ev_tag = f", ev_prio={h.ev_score:.3f}/s" if self.config.ev_prioritization else ""
                log_msg(f"  + {h.hid} [{h.exp_class}{ev_tag}] ({','.join(h.target_regimes) or 'all'}): {h.claim[:120]}")

            log_msg(f"[Round {r}/{self.config.rounds}]{mode_tag} Step 2/5: Designing & running {len(hyps)} diagnostic test cases...")
            diags = self.run_diagnostics(hyps, crucible_mode=crucible_mode)
            for d in diags:
                st = "OK" if d.ok else f"FAIL ({d.error})"
                pd_tag = (
                    f", paired={d.paired_delta:+.3g}"
                    + (f" (impl={d.implied_overall_delta:+.3g})" if d.implied_overall_delta is not None else "")
                    if d.paired_delta is not None
                    else ""
                )
                log_msg(f"  * {d.tid} -> {d.hid} [{st}, {d.elapsed_s:.2f}s{pd_tag}{', repaired' if d.repaired else ''}]")

            log_msg(
                f"[Round {r}/{self.config.rounds}]{mode_tag} Step 3/5: Synthesizing Experiment Log -> "
                f"Working Theory v{self.log.current_theory().version + 1}..."
            )
            theory = self.synthesize_theory(r, diags, crucible_mode=crucible_mode)
            log_msg(
                f"  = Theory v{theory.version}: P={len(theory.domain_physics)} physics, "
                f"L={len(theory.confirmed_laws)} laws, F={len(theory.falsified_hypotheses)} falsified, "
                f"paradigms={len(theory.tested_paradigms)} | {theory.changelog[:140]}"
            )
            if vol_commit_fn:
                vol_commit_fn()

            # Evidence-gated promotion to Step 4-5 full benchmark evaluation (EV mode)
            promote_eval = True
            gate_reason = "standard"
            best_diag: DiagnosticRun | None = None
            if self.config.ev_prioritization:
                promote_eval, gate_reason, best_diag = self._should_promote_to_full_eval(
                    r, hyps, diags, crucible_mode=crucible_mode
                )

            round_recs: list[CandidateRecord] = []
            paradigm_switched = False
            eval_skipped = False

            if not promote_eval:
                eval_skipped = True
                self.n_evals_skipped += 1
                self._consecutive_eval_skips += 1
                log_msg(
                    f"[Round {r}/{self.config.rounds}]{mode_tag} [EV-Gate] SKIPPED Step 4-5 full eval ({gate_reason}) | "
                    f"saved full eval compute! cpu={self.total_cpu_s:.1f}s | llm_calls={self.llm_calls}"
                )
            else:
                self._consecutive_eval_skips = 0
                design_crucible = crucible_mode or (
                    self.config.ev_prioritization and best_diag is not None and best_diag.exp_class == "rival_paradigm"
                )
                design_exp_class = (
                    "rival_paradigm"
                    if design_crucible
                    else (best_diag.exp_class if best_diag and best_diag.exp_class else "incumbent_patch")
                )
                design_diags: list[DiagnosticRun] | None = None
                if design_crucible:
                    design_diags = [d for d in diags if d.exp_class == "rival_paradigm"] or diags
                elif self.config.ev_prioritization and best_diag is not None:
                    design_diags = [best_diag]

                gate_note = f" [EV-Gate: {gate_reason}]" if self.config.ev_prioritization else ""
                log_msg(
                    f"[Round {r}/{self.config.rounds}]{mode_tag} Step 4-5/5: Designing & evaluating "
                    f"{self.config.candidates_per_round} {'clean-slate rival' if design_crucible else 'theory-driven'} iteration(s){gate_note}..."
                )
                for slot_idx in range(self.config.candidates_per_round):
                    if self.config.eval_cpu_budget_s is not None and self.total_cpu_s >= self.config.eval_cpu_budget_s:
                        stopped_reason = "cpu_budget_reached"
                        break
                    spec = self.design_iteration(
                        r,
                        slot_idx=slot_idx,
                        crucible_mode=design_crucible,
                        crucible_diagnostics=design_diags,
                        exp_class=design_exp_class,
                    )
                    rec = self.evaluate_iteration(r, spec, log_fn=log_msg)
                    round_recs.append(rec)
                    champ = self.log.champion()
                    champ_sc = champ.score if champ and champ.score is not None else 0.0
                    if (
                        design_crucible
                        and not rec.invalid
                        and not rec.exited_early
                        and rec.score is not None
                        and float(rec.score) > prev_best_score
                    ):
                        paradigm_switched = True
                        pname = str(rec.extra.get("paradigm_name") or "rival_paradigm")
                        self._pending_paradigm_switch = (
                            f"Round {r} Crucible rival `{rec.cid}` (paradigm=`{pname}`, DEV={rec.score:.4g}) "
                            f"dethroned incumbent `{prev_champ_cid}` (DEV={prev_best_score:.4g})!"
                        )
                        log_msg(f"  *** PARADIGM SWITCH: {self._pending_paradigm_switch}")
                    if rec.invalid:
                        outcome = f"INVALID ({rec.error})"
                    elif rec.exited_early:
                        outcome = f"EARLY_EXIT@{rec.exit_stage} (pred={rec.predicted_score})"
                    else:
                        d_txt = f"{rec.actual_overall_delta:+.2f}" if rec.actual_overall_delta is not None else "N/A"
                        p_txt = f"{rec.predicted_overall_delta:+.2f}" if rec.predicted_overall_delta is not None else "N/A"
                        err_cnt = len(rec.extra.get("errors") or [])
                        err_tag = f", errs={err_cnt}" if err_cnt else ""
                        outcome = f"DEV={rec.score:.2f} (delta={d_txt} vs {rec.parent_cid}, pred={p_txt}{err_tag})"
                    log_msg(
                        f"  > {rec.cid}: {outcome} | best_dev={champ_sc:.2f} | "
                        f"cpu={self.total_cpu_s:.1f}s (diag={self.total_diagnostic_cpu_s:.1f}s, eval={self.total_eval_cpu_s:.1f}s) | "
                        f"llm_calls={self.llm_calls}"
                    )

            if crucible_mode:
                self._last_crucible_round = r
                self.n_crucible_rounds += 1
            if paradigm_switched:
                self.n_paradigm_switches += 1
                self._last_paradigm_switch_round = r

            # Per-round audit summary
            n_d_ok = sum(1 for d in diags if d.ok)
            n_bugs = sum(1 for c in round_recs if self._runtime_bug_summary(c) is not None)
            champ = self.log.champion()
            c_tag = (" | CRUCIBLE" if crucible_mode else "") + ("+SWITCH" if paradigm_switched else "") + (" | SKIP_EVAL" if eval_skipped else "")
            audit_line = (
                f"ROUND {r:02d}{c_tag} | diag={n_d_ok}/{len(diags)} | "
                f"theory=v{theory.version}(P={len(theory.domain_physics)},L={len(theory.confirmed_laws)},F={len(theory.falsified_hypotheses)}) | "
                f"iters={[c.cid for c in round_recs]} | unresolved_bugs={n_bugs} | bugfix_reruns={self.n_bugfix_reruns} | "
                f"best={champ.cid if champ else None}({champ.score:.2f}) | cpu={self.total_cpu_s:.1f}s | llm_calls={self.llm_calls}"
                if champ and champ.score is not None
                else f"ROUND {r:02d}{c_tag} | diag={n_d_ok}/{len(diags)} | unresolved_bugs={n_bugs}"
            )
            with audit_log.open("a", encoding="utf-8") as fh:
                fh.write(audit_line + "\n")
            log_msg(f"  [Audit] {audit_line}")
            self._round_completed = r
            self._append_journal(
                "round_done",
                {
                    "round": r,
                    "llm_calls": self.llm_calls,
                    "n_bugfix_reruns": self.n_bugfix_reruns,
                    "crucible": crucible_mode,
                    "paradigm_switch": paradigm_switched,
                    "eval_skipped": eval_skipped,
                    "pending_paradigm_switch": self._pending_paradigm_switch,
                },
            )
            if vol_commit_fn:
                vol_commit_fn()

        # Final wrap-up synthesis so theory_final.md audits the final iteration's fitness result too!
        within_calls = self.config.max_llm_calls is None or self.llm_calls < self.config.max_llm_calls
        within_time = self.config.timeout_s is None or (time.perf_counter() - t0) < self.config.timeout_s
        if run_final_wrapup and self._round_completed >= start_round and within_calls and within_time:
            try:
                log_msg(f"\n[Wrap-up] Running final Working Theory synthesis incorporating Round {self._round_completed} fitness results...")
                final_theory = self.synthesize_theory(self._round_completed, [], is_final_wrapup=True)
                log_msg(f"  = Final Theory v{final_theory.version} saved to {self.config.out_dir / 'theory_final.md'}")
            except Exception as exc:  # noqa: BLE001
                log_msg(f"  ! Skipping final wrap-up synthesis: {exc}")

        champ = self.log.champion()
        evolved = [c for c in self.log.candidates if c.round_idx > 0]
        summary = {
            "domain": self.adapter.domain_name,
            "ev_prioritization": self.config.ev_prioritization,
            "stopped_reason": stopped_reason,
            "rounds_completed": self._round_completed,
            "n_hypotheses": len(self.log.hypotheses),
            "n_diagnostics": len(self.log.diagnostics),
            "n_diagnostics_ok": sum(1 for d in self.log.diagnostics if d.ok),
            "n_iterations": len(evolved),
            "n_valid_iterations": sum(1 for c in evolved if not c.invalid),
            "n_evals_skipped": self.n_evals_skipped,
            "n_bugfix_reruns": self.n_bugfix_reruns,
            "n_crucible_rounds": self.n_crucible_rounds,
            "n_paradigm_switches": self.n_paradigm_switches,
            "n_early_exits": sum(1 for c in evolved if c.exited_early),
            "n_invalid": sum(1 for c in evolved if c.invalid),
            "theory_versions": len(self.log.theories),
            "best_cid": champ.cid if champ else None,
            "best_dev": round(float(champ.score), 4) if champ and champ.score is not None else None,
            "best_dev_regimes": champ.regime_scores if champ else {},
            "total_diagnostic_cpu_s": round(self.total_diagnostic_cpu_s, 3),
            "total_eval_cpu_s": round(self.total_eval_cpu_s, 3),
            "total_cpu_s": round(self.total_cpu_s, 3),
            "llm_calls": self.llm_calls,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        (self.config.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if vol_commit_fn:
            vol_commit_fn()
        return summary
