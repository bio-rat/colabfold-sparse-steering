"""Unified `autosteer` engine for blind and AI-agent closed-loop AF3 attention steering."""
from .diagnostics import build_diagnostic_packet, diagnose_branch, load_thermostat_trace
from .policies import auto_peel, guided_peel
from .priors import (
    BioPriorCompiler,
    CompiledBranch,
    CompiledSpec,
    OverMaskError,
    SpecValidationError,
    load_spec,
)
from .ranker import UniversalRanker, is_clash_free, score_model_record
from .session import SteerSession

__all__ = [
    "BioPriorCompiler",
    "CompiledBranch",
    "CompiledSpec",
    "OverMaskError",
    "SpecValidationError",
    "SteerSession",
    "UniversalRanker",
    "auto_peel",
    "build_diagnostic_packet",
    "diagnose_branch",
    "guided_peel",
    "is_clash_free",
    "load_spec",
    "load_thermostat_trace",
    "score_model_record",
]
