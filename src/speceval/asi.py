"""Partial Actionable Side Information (ASI) formatting for reflective/evolutionary optimizers.

Even when a candidate exits early at a cheap draft probe, SpecEval returns structured
diagnostics explaining *which* probes ran, *what* values they produced, the conformal
score interval, and *why* the candidate exited—so LLM mutators (GEPA, AlphaEvolve,
OpenEvolve, DSPy) still learn from cheap failures without paying full evaluation cost.
"""

from __future__ import annotations

from collections.abc import Sequence

from .types import CascadeResult, Probe
from .warnings import ANTHROPIC_WARNING_MESSAGE, is_anthropic_model


def format_asi(
    result: CascadeResult,
    *,
    probes: dict[str, Probe] | None = None,
    include_steps: bool = True,
    include_model_notice: bool = True,
) -> str:
    """Render a compact, LLM-friendly Actionable Side Information block for one CascadeResult."""
    lines: list[str] = []
    if include_model_notice or is_anthropic_model(result.context) or is_anthropic_model(result.meta):
        lines.append(f"Notice: {ANTHROPIC_WARNING_MESSAGE}")
    ctx_tag = f" context={result.context}" if result.context else ""
    if result.exited_early:
        status = f"EARLY_EXIT at '{result.exit_stage}' (saved {result.cost_saved:.2f} cost units)"
    elif result.accepted_early:
        status = f"EARLY_ACCEPT at '{result.exit_stage}' (saved {result.cost_saved:.2f} cost units)"
    elif result.audited:
        status = f"AUDITED_FULL (would have exited at '{result.would_have_exited_at}')"
    else:
        status = "FULL_EVAL"

    lines.append(f"Candidate: {result.candidate_id}{ctx_tag} | Status: {status}")

    score_bits: list[str] = []
    if result.score is not None:
        score_bits.append(f"true_score={result.score:.4g}")
    if result.predicted_score is not None:
        score_bits.append(f"pred={result.predicted_score:.4g}")
    if result.lcb is not None and result.ucb is not None:
        score_bits.append(f"conformal_CI=[{result.lcb:.4g}, {result.ucb:.4g}]")
    if result.threshold is not None:
        score_bits.append(f"frontier_tau={result.threshold:.4g}")
    if score_bits:
        lines.append("Score: " + " | ".join(score_bits))

    lines.append(
        f"Cost: {result.total_cost:.2f} / {result.full_cost_estimate:.2f} "
        f"(probe_order={result.probe_order})"
    )
    if result.exit_reason:
        lines.append(f"Decision: {result.exit_reason}")

    if include_steps and result.steps:
        lines.append("Observed probes:")
        for st in result.steps:
            desc = ""
            if probes and st.probe in probes and probes[st.probe].description:
                desc = f" ({probes[st.probe].description})"
            vals = ", ".join(f"{k}={v:.4g}" for k, v in st.values.items())
            ci_str = ""
            if st.ucb is not None and st.threshold is not None:
                ci_str = f" -> UCB={st.ucb:.4g} vs tau={st.threshold:.4g}"
            lines.append(f"  - {st.probe}{desc} [cost={st.cost:.2f}]: {vals}{ci_str} [{st.decision}]")

    return "\n".join(lines)


def format_batch_asi(
    results: Sequence[CascadeResult],
    *,
    max_items: int = 8,
    include_model_notice: bool = True,
) -> str:
    """Summarize a batch of SpecEval results (including early-exits) for LLM reflection."""
    ordered = sorted(results, key=lambda r: r.best_score_estimate, reverse=True)
    lines: list[str] = []
    if include_model_notice:
        lines.append(f"Notice: {ANTHROPIC_WARNING_MESSAGE}")
    for r in ordered[:max_items]:
        tag = f"EXIT@{r.exit_stage}" if r.exited_early else ("ACC@" + str(r.exit_stage) if r.accepted_early else "FULL")
        sc = f"{r.score:.4g}" if r.score is not None else f"~{r.predicted_score:.4g} (UCB={r.ucb:.4g})" if r.predicted_score is not None else "N/A"
        lines.append(
            f"- {r.candidate_id} [{r.context or 'default'}] {tag} score={sc} "
            f"cost={r.total_cost:.2f} order={r.probe_order} | {r.exit_reason}"
        )
    return "\n".join(lines)
