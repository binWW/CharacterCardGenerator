"""Unit tests for Stage 4 face occlusion detection and scoring impact."""

from __future__ import annotations

import cv2
import numpy as np

from charframes.config import AppSettings
from charframes.scoring import evaluate_face_occlusion, score_frame
from charframes.video import ExtractedFrame
from charframes.vision import FaceDetection, FrameAnalysis, PersonDetection
from charframes.vision.models import (
    KP_LEFT_ELBOW,
    KP_LEFT_EYE,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_ELBOW,
    KP_RIGHT_EYE,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
)


def _make_clean_skin_image() -> np.ndarray:
    """Create a synthetic portrait with crisp warm skin texture inside the face box."""
    img = np.full((480, 360, 3), (40, 60, 80), dtype=np.uint8)
    # Face box: (100, 60, 260, 240) -> warm skin tones with high-frequency natural contrast
    cv2.rectangle(img, (100, 60), (260, 240), (225, 180, 155), -1)
    for y in range(66, 234, 8):
        cv2.line(img, (106, y), (254, y), (170, 128, 105), 2)
    for x in range(106, 254, 14):
        cv2.line(img, (x, 66), (x, 234), (242, 200, 175), 1)
    # Torso area below face
    cv2.rectangle(img, (60, 240), (300, 460), (50, 70, 95), -1)
    return img


def _make_person(
    left_wrist: tuple[float, float, float] = (70.0, 390.0, 0.9),
    right_wrist: tuple[float, float, float] = (290.0, 390.0, 0.9),
    nose_conf: float = 0.95,
    eye_conf: float = 0.95,
) -> PersonDetection:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[KP_NOSE] = [180.0, 150.0, nose_conf]
    kps[KP_LEFT_EYE] = [150.0, 125.0, eye_conf]
    kps[KP_RIGHT_EYE] = [210.0, 125.0, eye_conf]
    kps[KP_LEFT_SHOULDER] = [110.0, 260.0, 0.9]
    kps[KP_RIGHT_SHOULDER] = [250.0, 260.0, 0.9]
    kps[KP_LEFT_ELBOW] = [80.0, 330.0, 0.9]
    kps[KP_RIGHT_ELBOW] = [280.0, 330.0, 0.9]
    kps[KP_LEFT_WRIST] = list(left_wrist)
    kps[KP_RIGHT_WRIST] = list(right_wrist)
    return PersonDetection(
        bbox_xyxy=(50.0, 40.0, 310.0, 460.0),
        confidence=0.95,
        area_ratio=0.55,
        keypoints=kps,
    )


def _make_face(yaw: float = 0.0) -> FaceDetection:
    return FaceDetection(
        bbox_xyxy=(100.0, 60.0, 260.0, 240.0),
        width_px=160.0,
        height_px=180.0,
        landmarks_2d=np.zeros((468, 2), dtype=np.float32),
        yaw_deg=yaw,
        pitch_deg=0.0,
        roll_deg=0.0,
        confidence=1.0,
    )


def test_clean_frontal_face_scores_unoccluded() -> None:
    img = _make_clean_skin_image()
    metrics = evaluate_face_occlusion(img, _make_person(), _make_face(0.0))
    assert not metrics.is_occluded
    assert metrics.unoccluded_score >= 0.90
    assert metrics.hand_intrusion == 0.0
    assert metrics.skin_coverage >= 0.90


def test_hand_over_face_triggers_occlusion_and_lowers_score() -> None:
    settings = AppSettings()
    img = _make_clean_skin_image()
    face = _make_face(0.0)

    clean_person = _make_person()
    hand_person = _make_person(left_wrist=(175.0, 165.0, 0.92))

    clean_a = FrameAnalysis(0, 1.0, 360, 480, 1, clean_person, face, True)
    hand_a = FrameAnalysis(1, 2.0, 360, 480, 1, hand_person, face, True)

    clean_cand = score_frame(ExtractedFrame(0, 1.0, 0, img, 360, 480), clean_a, settings)
    hand_cand = score_frame(ExtractedFrame(1, 2.0, 1, img, 360, 480), hand_a, settings)

    assert "face_occluded" not in clean_cand.quality.penalty_reasons
    assert "face_occluded" in hand_cand.quality.penalty_reasons
    assert "hand_near_face" in hand_cand.quality.penalty_reasons
    assert hand_cand.quality.face_unoccluded < 0.40
    assert clean_cand.quality.total_score > hand_cand.quality.total_score + 0.30


def test_book_covering_lower_or_side_face_detected_even_with_sharp_text() -> None:
    settings = AppSettings()
    clean_img = _make_clean_skin_image()

    # Simulate a bright blue book with sharp printed lines covering the lower half of the face
    book_img = clean_img.copy()
    cv2.rectangle(book_img, (95, 145), (265, 250), (35, 95, 195), -1)
    for y in range(155, 240, 6):
        cv2.line(book_img, (105, y), (255, y), (245, 245, 245), 2)

    person = _make_person()
    face = _make_face(0.0)
    analysis = FrameAnalysis(0, 1.0, 360, 480, 1, person, face, True)

    clean_cand = score_frame(ExtractedFrame(0, 1.0, 0, clean_img, 360, 480), analysis, settings)
    book_cand = score_frame(ExtractedFrame(1, 2.0, 1, book_img, 360, 480), analysis, settings)

    assert "face_occluded" in book_cand.quality.penalty_reasons
    assert book_cand.quality.face_unoccluded < 0.55
    # Even though the book has razor-sharp text lines, clean unoccluded face still wins decisively
    assert clean_cand.quality.total_score > book_cand.quality.total_score + 0.20


def test_frontal_missing_facial_keypoints_flagged() -> None:
    img = _make_clean_skin_image()
    person_blocked = _make_person(nose_conf=0.10, eye_conf=0.15)
    metrics = evaluate_face_occlusion(img, person_blocked, _make_face(0.0))
    assert metrics.pose_kp_risk >= 0.70
    assert metrics.is_occluded

    # Turned 45-degree profile should NOT trigger frontal dual-eye keypoint false positive
    profile_metrics = evaluate_face_occlusion(img, person_blocked, _make_face(35.0))
    assert profile_metrics.pose_kp_risk == 0.0
