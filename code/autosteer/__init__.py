"""Unified `autosteer` engine for blind and AI-agent closed-loop AF3 attention steering."""
from .bio_tools import classify_regime, probe_biology
from .cross_model import (
    MODEL_REGISTRY,
    cross_model_consensus,
    import_external_predictions,
    probe_models,
)
from .diagnostics import build_diagnostic_packet, diagnose_branch, load_thermostat_trace
from .lit_search import search_literature
from .physics_metrics import (
    check_pose_geometry,
    compute_ipsae_and_lis,
    score_interface_physics,
)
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
from .session import SUPPORTED_MODELS, SteerSession

__all__ = [
    "BioPriorCompiler",
    "CompiledBranch",
    "CompiledSpec",
    "MODEL_REGISTRY",
    "OverMaskError",
    "SUPPORTED_MODELS",
    "SpecValidationError",
    "SteerSession",
    "UniversalRanker",
    "auto_peel",
    "build_diagnostic_packet",
    "check_pose_geometry",
    "classify_regime",
    "compute_ipsae_and_lis",
    "cross_model_consensus",
    "diagnose_branch",
    "guided_peel",
    "import_external_predictions",
    "is_clash_free",
    "load_spec",
    "load_thermostat_trace",
    "probe_biology",
    "probe_models",
    "score_interface_physics",
    "score_model_record",
    "search_literature",
]
