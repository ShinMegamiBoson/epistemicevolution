"""SpecEvolve: Evolutionary optimization powered by speculative conformal evaluation cascades (SpecEval)."""

from .asi import format_asi, format_batch_asi
from .conformal import ConformalSurrogate, PredictionInterval
from .engine import EvalSession, SpecEval
from .evolve import Candidate, EliteEntry, EvolutionResult, ProposalContext, SpecEvolve
from .features import (
    AST_FEATURE_NAMES,
    AstClusterArchive,
    ast_structural_features,
    error_signature,
    format_trajectory_digest,
)
from .policy import AdaptiveVOIPolicy, AlwaysFullPolicy, CascadePolicy, FixedCascadePolicy, ThresholdSpec
from .replay import ReplayItem, ReplayReport, compare_policies, replay_archive
from .sharding import AdaptiveShardSplitter, ItemStat
from .types import CascadeResult, EvaluationRecord, Probe, ProbeOutput, ProbeState, StepAction, StepTrace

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
    "ast_structural_features",
    "compare_policies",
    "error_signature",
    "format_asi",
    "format_batch_asi",
    "format_trajectory_digest",
    "replay_archive",
]

__version__ = "0.10.0"
