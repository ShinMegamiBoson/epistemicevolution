"""Backward-compatible alias package for ``specevolve`` (standalone ``SpecEval`` API)."""

from __future__ import annotations

import importlib
import sys

from specevolve import (
    AST_FEATURE_NAMES,
    AdaptiveShardSplitter,
    AdaptiveVOIPolicy,
    AlwaysFullPolicy,
    AstClusterArchive,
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
    ast_structural_features,
    compare_policies,
    error_signature,
    format_asi,
    format_batch_asi,
    format_trajectory_digest,
    replay_archive,
)

for _sub in (
    "asi",
    "conformal",
    "engine",
    "evolve",
    "features",
    "linalg",
    "policy",
    "replay",
    "sharding",
    "types",
):
    _mod = importlib.import_module(f"specevolve.{_sub}")
    sys.modules.setdefault(f"speceval.{_sub}", _mod)
    globals()[_sub] = _mod

del importlib, sys, _sub, _mod

__all__ = [
    "AST_FEATURE_NAMES",
    "AdaptiveShardSplitter",
    "AdaptiveVOIPolicy",
    "AlwaysFullPolicy",
    "AstClusterArchive",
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
    "ast_structural_features",
    "compare_policies",
    "error_signature",
    "format_asi",
    "format_batch_asi",
    "format_trajectory_digest",
    "replay_archive",
]
