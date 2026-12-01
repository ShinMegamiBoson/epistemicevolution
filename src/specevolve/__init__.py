"""SpecEvolve: Evolutionary optimization powered by speculative conformal evaluation cascades (SpecEval)."""

from .asi import format_asi, format_batch_asi
from .conformal import ConformalSurrogate, PredictionInterval
from .deduction import (
    CandidateRecord,
    DeductionConfig,
    DiagnosticRun,
    DomainAdapter,
    EmpiricalDeductionEngine,
    ExperimentLog,
    Hypothesis,
    ReplyCutOff,
    SpendGuard,
    WorkingTheory,
    make_anthropic_llm_fn,
)
from .engine import EvalSession, SpecEval
from .epistemic import (
    EpistemicConfig,
    EpistemicEvolution,
    build_fallback_speceval,
    evaluate_via_speceval,
)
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
    "CandidateRecord",
    "CascadePolicy",
    "CascadeResult",
    "ConformalSurrogate",
    "DeductionConfig",
    "DiagnosticRun",
    "DomainAdapter",
    "EliteEntry",
    "EmpiricalDeductionEngine",
    "EpistemicConfig",
    "EpistemicEvolution",
    "EvalSession",
    "EvaluationRecord",
    "EvolutionResult",
    "ExperimentLog",
    "FixedCascadePolicy",
    "Hypothesis",
    "ItemStat",
    "PredictionInterval",
    "Probe",
    "ProbeOutput",
    "ProbeState",
    "ProposalContext",
    "ReplayItem",
    "ReplayReport",
    "ReplyCutOff",
    "SpecEval",
    "SpecEvolve",
    "SpendGuard",
    "StepAction",
    "StepTrace",
    "ThresholdSpec",
    "WorkingTheory",
    "ast_structural_features",
    "build_fallback_speceval",
    "compare_policies",
    "error_signature",
    "evaluate_via_speceval",
    "format_asi",
    "format_batch_asi",
    "format_trajectory_digest",
    "make_anthropic_llm_fn",
    "replay_archive",
]

__version__ = "0.11.0"
