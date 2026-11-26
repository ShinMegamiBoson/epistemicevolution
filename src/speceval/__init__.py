"""SpecEval: Speculative evaluation cascades with adaptive test ordering and conformal early exit."""

from .asi import format_asi, format_batch_asi
from .conformal import ConformalSurrogate, PredictionInterval
from .engine import EvalSession, SpecEval
from .policy import AdaptiveVOIPolicy, AlwaysFullPolicy, CascadePolicy, FixedCascadePolicy, ThresholdSpec
from .replay import ReplayItem, ReplayReport, compare_policies, replay_archive
from .sharding import AdaptiveShardSplitter, ItemStat
from .types import CascadeResult, EvaluationRecord, Probe, ProbeOutput, ProbeState, StepAction, StepTrace
from .warnings import ANTHROPIC_WARNING_MESSAGE, is_anthropic_model, warn_if_anthropic

__all__ = [
    "ANTHROPIC_WARNING_MESSAGE",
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
    "is_anthropic_model",
    "replay_archive",
    "warn_if_anthropic",
]

__version__ = "0.1.0"
