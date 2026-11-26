"""SpecEval: Speculative evaluation cascades with adaptive test ordering and conformal early exit."""

from .asi import format_asi, format_batch_asi
from .conformal import ConformalSurrogate, PredictionInterval
from .engine import EvalSession, SpecEval
from .policy import AdaptiveVOIPolicy, AlwaysFullPolicy, CascadePolicy, FixedCascadePolicy, ThresholdSpec
from .replay import ReplayItem, ReplayReport, compare_policies, replay_archive
from .sharding import AdaptiveShardSplitter, ItemStat
from .types import CascadeResult, EvaluationRecord, Probe, ProbeOutput, ProbeState, StepAction, StepTrace

__all__ = [
    "AdaptiveShardSplitter",
    "AdaptiveVOIPolicy",
    "AlwaysFullPolicy",
    "CascadePolicy",
    "CascadeResult",
    "ConformalSurrogate",
    "EvalSession",
    "EvaluationRecord",
    "FixedCascadePolicy",
    "ItemStat",
    "PredictionInterval",
    "Probe",
    "ProbeOutput",
    "ProbeState",
    "ReplayItem",
    "ReplayReport",
    "SpecEval",
    "StepAction",
    "StepTrace",
    "ThresholdSpec",
    "compare_policies",
    "format_asi",
    "format_batch_asi",
    "replay_archive",
]

__version__ = "0.1.0"
