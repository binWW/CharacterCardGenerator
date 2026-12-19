"""Tagging, quality scoring, face occlusion detection, dedup, and diversity selection."""

from .models import (
    FaceAngle,
    QualityBreakdown,
    ScoredCandidate,
    SelectionResult,
    ShotType,
)
from .occlusion import FaceOcclusionMetrics, evaluate_face_occlusion
from .quality import compute_color_histogram, compute_dhash, score_all_frames, score_frame
from .selector import compute_pair_similarity, deduplicate_candidates, select_keyframes
from .tagger import classify_face_angle, classify_shot_type

__all__ = [
    "FaceAngle",
    "FaceOcclusionMetrics",
    "QualityBreakdown",
    "ScoredCandidate",
    "SelectionResult",
    "ShotType",
    "classify_face_angle",
    "classify_shot_type",
    "compute_color_histogram",
    "compute_dhash",
    "compute_pair_similarity",
    "deduplicate_candidates",
    "evaluate_face_occlusion",
    "score_all_frames",
    "score_frame",
    "select_keyframes",
]
