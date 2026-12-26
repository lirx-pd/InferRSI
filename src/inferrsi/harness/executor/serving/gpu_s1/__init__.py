"""CPU-only GPU S1 performance estimates for service campaigns."""

from .adaptive import AdaptivePrediction, AdaptiveS1Engine, OnlineMicroCostRLS
from .anchor_calibrator import extract_kineto_hotspots, fit_calibration, reanchor_calibration
from .base_model import (
    DEFAULT_BACKEND,
    OP_FAMILIES,
    BackendUnavailableError,
    StepPhysicsBackend,
    backend_available,
    create_backend,
)
from .contracts import (
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    HardwareSpec,
    ModelSpec,
    OpDeltaOverlay,
    S1Report,
    StepCostRow,
    StepSpec,
)
from .graph_diff import GraphDiffReport, diff_graph_sources
from .pipeline import S1Estimator
from .specs import HARDWARE_SPECS, MODEL_PRESETS, get_hardware_spec, get_model_spec
from .step_oracle import StepCostOracle, compare_deployments
from .worker import parse_deployment, predict_job

__all__ = [
    "DEFAULT_BACKEND",
    "HARDWARE_SPECS",
    "MODEL_PRESETS",
    "OP_FAMILIES",
    "AdaptivePrediction",
    "AdaptiveS1Engine",
    "AnchorSample",
    "BackendUnavailableError",
    "CalibrationProfile",
    "DeploymentSpec",
    "GraphDiffReport",
    "HardwareSpec",
    "ModelSpec",
    "OnlineMicroCostRLS",
    "OpDeltaOverlay",
    "S1Estimator",
    "S1Report",
    "StepCostOracle",
    "StepCostRow",
    "StepPhysicsBackend",
    "StepSpec",
    "backend_available",
    "compare_deployments",
    "create_backend",
    "diff_graph_sources",
    "extract_kineto_hotspots",
    "fit_calibration",
    "get_hardware_spec",
    "get_model_spec",
    "parse_deployment",
    "predict_job",
    "reanchor_calibration",
]
