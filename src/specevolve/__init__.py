"""SpecEvolve: Evolutionary optimization powered by speculative conformal evaluation cascades (SpecEval)."""

from .asi import format_asi, format_batch_asi
from .conformal import ConformalSurrogate, PredictionInterval
from .engine import EvalSession, SpecEval
from .evolve import Candidate, EliteEntry, EvolutionResult, ProposalContext, SpecEvolve
from .policy import AdaptiveVOIPolicy, AlwaysFullPolicy, CascadePolicy, FixedCascadePolicy, ThresholdSpec
from .replay import ReplayItem, ReplayReport, compare_policies, replay_archive
from .sharding import AdaptiveShardSplitter, ItemStat
from .types import CascadeResult, EvaluationRecord, Probe, ProbeOutput, ProbeState, StepAction, StepTrace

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
    "compare_policies",
    "format_asi",
    "format_batch_asi",
    "replay_archive",
]

__version__ = "0.10.0"
