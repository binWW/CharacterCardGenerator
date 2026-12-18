"""Structured data models for Stage 3 person pose and face landmark analysis."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# COCO-17 keypoint indices used by Ultralytics YOLO Pose
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16


@dataclass
class PersonDetection:
    """Primary person bounding box and COCO-17 keypoints in analysis-frame coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    area_ratio: float
    keypoints: np.ndarray  # shape (17, 3) -> (x, y, conf)
    edge_clipped_sides: tuple[str, ...] = ()

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])


@dataclass
class FaceDetection:
    """Face bounding box, 2D landmarks, and 3D head pose in analysis-frame coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    width_px: float
    height_px: float
    landmarks_2d: np.ndarray  # shape (N, 2) in analysis-frame pixel coordinates
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    confidence: float = 1.0
    face_descriptor: np.ndarray | None = None  # In-memory only for dedup; never persisted

    @property
    def min_side_px(self) -> float:
        return min(self.width_px, self.height_px)

    @property
    def area_px(self) -> float:
        return max(0.0, self.width_px * self.height_px)


@dataclass
class FrameAnalysis:
    """Combined Stage 3 vision analysis result for one sampled frame."""

    frame_index: int
    timestamp_seconds: float
    image_width: int
    image_height: int
    person_count: int
    person: PersonDetection | None
    face: FaceDetection | None
    is_valid_subject: bool
    reject_reasons: list[str] = field(default_factory=list)


@dataclass
class VisionTimingStats:
    """Measured inference timings for performance verification."""

    frame_count: int
    pose_seconds: float
    face_seconds: float
    total_seconds: float
    valid_subject_count: int
