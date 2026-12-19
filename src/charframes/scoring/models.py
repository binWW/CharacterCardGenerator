"""Data models for Stage 4 tagging/scoring and Stage 5 deduplication/selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from charframes.vision.models import FrameAnalysis


class FaceAngle(str, Enum):
    FRONT = "front"
    LEFT_45 = "left_45"
    RIGHT_45 = "right_45"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"
    UNKNOWN = "unknown"

    @property
    def label_zh(self) -> str:
        return {
            FaceAngle.FRONT: "正脸",
            FaceAngle.LEFT_45: "左 45 度",
            FaceAngle.RIGHT_45: "右 45 度",
            FaceAngle.LEFT_PROFILE: "左侧脸",
            FaceAngle.RIGHT_PROFILE: "右侧脸",
            FaceAngle.UNKNOWN: "未知朝向",
        }[self]


class ShotType(str, Enum):
    CLOSE = "close"
    MEDIUM = "medium"
    FULL = "full"
    UNKNOWN = "unknown"

    @property
    def label_zh(self) -> str:
        return {
            ShotType.CLOSE: "近景",
            ShotType.MEDIUM: "半身",
            ShotType.FULL: "全身",
            ShotType.UNKNOWN: "未分类",
        }[self]


@dataclass(frozen=True)
class QualityBreakdown:
    """Normalized [0, 1] quality sub-scores and total score for a candidate frame."""

    face_sharpness: float
    frame_sharpness: float
    face_visibility_size: float
    exposure_contrast: float
    composition_completeness: float
    penalty: float
    total_score: float
    penalty_reasons: tuple[str, ...] = ()
    face_unoccluded: float = 1.0


@dataclass
class ScoredCandidate:
    """A sampled frame enriched with Stage 4 tags, quality breakdown, and dedup features."""

    frame_index: int
    timestamp_seconds: float
    analysis: FrameAnalysis
    face_angle: FaceAngle
    shot_type: ShotType
    quality: QualityBreakdown
    is_qualified: bool
    eliminate_reasons: list[str] = field(default_factory=list)
    # In-memory similarity descriptors for Stage 5 dedup (never persisted)
    dhash: np.ndarray | None = None
    color_hist: np.ndarray | None = None


@dataclass
class SelectionResult:
    """Stage 5 final selection output passed to Page 3 confirmation."""

    success: bool
    selected: list[ScoredCandidate]
    backups: list[ScoredCandidate]
    all_candidates: list[ScoredCandidate]
    target_count: int
    failure_message: str = ""
    notices: list[str] = field(default_factory=list)
    total_frames_analyzed: int = 0
    qualified_count: int = 0
    unique_cluster_count: int = 0
