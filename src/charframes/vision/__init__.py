"""Local vision models: YOLO Pose and MediaPipe Face Landmarker (Stage 3)."""

from .analyzer import analyze_extracted_frames, evaluate_subject_validity
from .face_detector import MediaPipeFaceDetector
from .model_manager import (
    MEDIAPIPE_FACE_SPEC,
    REQUIRED_MODELS,
    YOLO_POSE_SPEC,
    ModelSpec,
    ensure_models_downloaded,
    get_missing_models,
    get_model_path,
)
from .models import (
    FaceDetection,
    FrameAnalysis,
    PersonDetection,
    VisionTimingStats,
)
from .pose_detector import YoloPoseDetector

__all__ = [
    "FaceDetection",
    "FrameAnalysis",
    "MEDIAPIPE_FACE_SPEC",
    "MediaPipeFaceDetector",
    "ModelSpec",
    "PersonDetection",
    "REQUIRED_MODELS",
    "VisionTimingStats",
    "YOLO_POSE_SPEC",
    "YoloPoseDetector",
    "analyze_extracted_frames",
    "ensure_models_downloaded",
    "evaluate_subject_validity",
    "get_missing_models",
    "get_model_path",
]
