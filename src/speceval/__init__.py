"""Backward-compatible alias package for ``specevolve`` (standalone ``SpecEval`` API)."""

from __future__ import annotations

import importlib
import sys

from specevolve import (
    AdaptiveShardSplitter,
    AdaptiveVOIPolicy,
    AlwaysFullPolicy,
    Candidate,
    CascadePolicy,
    CascadeResult,
    ConformalSurrogate,
    EliteEntry,
    EvalSession,
    EvaluationRecord,
    EvolutionResult,
    FixedCascadePolicy,
    ItemStat,
    PredictionInterval,
    Probe,
    ProbeOutput,
    ProbeState,
    ProposalContext,
    ReplayItem,
    ReplayReport,
    SpecEval,
    SpecEvolve,
    StepAction,
    StepTrace,
    ThresholdSpec,
    __version__,
    compare_policies,
    format_asi,
    format_batch_asi,
    replay_archive,
)

for _sub in ("asi", "conformal", "engine", "evolve", "linalg", "policy", "replay", "sharding", "types"):
    _mod = importlib.import_module(f"specevolve.{_sub}")
    sys.modules.setdefault(f"speceval.{_sub}", _mod)
    globals()[_sub] = _mod

del importlib, sys, _sub, _mod

__all__ = [
    "AdaptiveShardSplitter",
    "AdaptiveVOIPolicy",
    "AlwaysFullPolicy",
    "Candidate",
    "CascadePolicy",
    "CascadeResult",
    "ConformalSurrogate",
    "EliteEntry",
    "EvalSession",
    "EvaluationRecord",
    "EvolutionResult",
    "FixedCascadePolicy",
    "ItemStat",
    "PredictionInterval",
    "Probe",
    "ProbeOutput",
    "ProbeState",
    "ProposalContext",
    "ReplayItem",
    "ReplayReport",
    "SpecEval",
    "SpecEvolve",
    "StepAction",
    "StepTrace",
    "ThresholdSpec",
    "__version__",
    "compare_policies",
    "format_asi",
    "format_batch_asi",
    "replay_archive",
]
