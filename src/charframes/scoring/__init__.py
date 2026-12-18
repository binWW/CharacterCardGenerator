"""Tagging, quality scoring, deduplication, and diversity selection (Stage 4-5)."""

from .models import (
    FaceAngle,
    QualityBreakdown,
    ScoredCandidate,
    SelectionResult,
    ShotType,
)
from .quality import compute_color_histogram, compute_dhash, score_all_frames, score_frame
from .selector import compute_pair_similarity, deduplicate_candidates, select_keyframes
from .tagger import classify_face_angle, classify_shot_type

__all__ = [
    "FaceAngle",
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
    "score_all_frames",
    "score_frame",
    "select_keyframes",
]
