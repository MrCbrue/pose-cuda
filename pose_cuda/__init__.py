"""Pose-CUDA: Multi-person pose estimation on NVIDIA GPUs via ONNX Runtime CUDA / TensorRT."""

from .backend import (
    GpuDevice,
    SessionInfo,
    create_inference_session,
    diagnose_environment,
    is_cuda_available,
    is_directml_available,
    is_tensorrt_available,
    list_cuda_devices,
    list_directml_devices,
    list_gpu_devices,
    preload_cuda_libraries,
    select_best_device,
)
from .models import AVAILABLE_MODELS, list_models, resolve_model_path
from .pipeline import PipelineConfig, PipelineStats, PosePipeline
from .pose import (
    COCO_KEYPOINT_NAMES,
    COCO_SKELETON_EDGES,
    BoundingBox,
    FramePoseResult,
    Keypoint,
    PersonPose,
    PersonPosition,
    PoseEstimator,
)
from .tracker import PersonTracker

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AVAILABLE_MODELS",
    "BoundingBox",
    "COCO_KEYPOINT_NAMES",
    "COCO_SKELETON_EDGES",
    "FramePoseResult",
    "GpuDevice",
    "Keypoint",
    "PersonPose",
    "PersonPosition",
    "PersonTracker",
    "PipelineConfig",
    "PipelineStats",
    "PoseEstimator",
    "PosePipeline",
    "SessionInfo",
    "create_inference_session",
    "diagnose_environment",
    "is_cuda_available",
    "is_directml_available",
    "is_tensorrt_available",
    "list_cuda_devices",
    "list_directml_devices",
    "list_gpu_devices",
    "list_models",
    "preload_cuda_libraries",
    "resolve_model_path",
    "select_best_device",
]
