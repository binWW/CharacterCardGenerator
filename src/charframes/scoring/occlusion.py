"""Stage 4 face occlusion estimation combining pose wrists, skin consistency, and symmetry.

Detects hands, books, phones, or other foreground objects blocking a face (especially on
frontal frames where MediaPipe Face Landmarker still interpolates landmarks behind objects
and sharp object edges can otherwise artificially inflate sharpness scores).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from charframes.vision.models import (
    KP_LEFT_ELBOW,
    KP_LEFT_EYE,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_ELBOW,
    KP_RIGHT_EYE,
    KP_RIGHT_WRIST,
    FaceDetection,
    PersonDetection,
)

# MediaPipe 468/478 face oval contour landmark indices (clockwise)
_FACE_OVAL_INDICES = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# MediaPipe eye & lip contours to exclude from skin-consistency sampling
_LEFT_EYE_OVAL = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
_RIGHT_EYE_OVAL = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
_LIPS_OVAL = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
)


@dataclass(frozen=True)
class FaceOcclusionMetrics:
    """Decomposed occlusion indicators and final unoccluded score in [0, 1]."""

    unoccluded_score: float  # 1.0 = completely clean, 0.0 = heavily occluded
    hand_intrusion: float  # 0.0 = far from face, 1.0 = hand directly over face center
    skin_coverage: float  # fraction of inner face matching skin chromaticity
    asymmetry_risk: float  # 0.0 = symmetric frontal face, 1.0 = one side/lower half blocked
    pose_kp_risk: float  # 0.0 = all frontal facial keypoints clear, 1.0 = occluded
    is_occluded: bool
    occlusion_reasons: tuple[str, ...] = ()


def _point_box_intrusion(
    pt: tuple[float, float],
    face_bbox: tuple[float, float, float, float],
) -> float:
    """Measure how deeply a point (wrist/hand) penetrates a face bounding box in [0, 1]."""
    x, y = pt
    fx1, fy1, fx2, fy2 = face_bbox
    fw = max(1.0, fx2 - fx1)
    fh = max(1.0, fy2 - fy1)

    # Expand box slightly to catch hands/objects held right against cheek/chin
    ex1 = fx1 - 0.12 * fw
    ey1 = fy1 - 0.08 * fh
    ex2 = fx2 + 0.12 * fw
    ey2 = fy2 + 0.12 * fh

    if not (ex1 <= x <= ex2 and ey1 <= y <= ey2):
        return 0.0

    # Deeper toward face interior -> stronger intrusion score
    cx = 0.5 * (fx1 + fx2)
    cy = 0.5 * (fy1 + fy2)
    nx = abs(x - cx) / max(1.0, 0.5 * (ex2 - ex1))
    ny = abs(y - cy) / max(1.0, 0.5 * (ey2 - ey1))
    dist_norm = math.hypot(nx, ny)
    # Inside core box -> 0.65..1.0; on outer margin -> 0.25..0.65
    return float(np.clip(1.15 - 0.65 * dist_norm, 0.25, 1.0))


def _estimate_hand_intrusion(
    person: PersonDetection | None,
    face: FaceDetection,
    kp_conf: float,
) -> float:
    """Check whether YOLO Pose wrists or projected hand centers overlap the face box."""
    if person is None:
        return 0.0

    kps = person.keypoints
    max_intrusion = 0.0

    for elbow_idx, wrist_idx in (
        (KP_LEFT_ELBOW, KP_LEFT_WRIST),
        (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    ):
        wx, wy, wc = float(kps[wrist_idx, 0]), float(kps[wrist_idx, 1]), float(kps[wrist_idx, 2])
        if wc < max(0.25, kp_conf - 0.05):
            continue

        intr = _point_box_intrusion((wx, wy), face.bbox_xyxy)
        max_intrusion = max(max_intrusion, intr)

        # Estimate palm/finger center ~0.35 forearm lengths past the wrist
        ex, ey, ec = float(kps[elbow_idx, 0]), float(kps[elbow_idx, 1]), float(kps[elbow_idx, 2])
        if ec >= max(0.25, kp_conf - 0.05):
            hx = wx + 0.35 * (wx - ex)
            hy = wy + 0.35 * (wy - ey)
            hand_intr = _point_box_intrusion((hx, hy), face.bbox_xyxy)
            max_intrusion = max(max_intrusion, hand_intr)

    return float(np.clip(max_intrusion, 0.0, 1.0))


def _build_skin_mask_in_face(
    image_rgb: np.ndarray,
    face: FaceDetection,
) -> tuple[float, float]:
    """Compute (skin_coverage, frontal_asymmetry_risk) inside the MediaPipe face oval.

    Uses broad YCrCb skin bounds (calibrated to tolerate studio lighting, fair/tan skin,
    and warm/cool color grading) plus left-right & upper-lower Lab color consistency to
    detect books, phones, sleeves, or hands blocking parts of the face.
    """
    h, w = image_rgb.shape[:2]
    fx1 = max(0, int(math.floor(face.bbox_xyxy[0])))
    fy1 = max(0, int(math.floor(face.bbox_xyxy[1])))
    fx2 = min(w, int(math.ceil(face.bbox_xyxy[2])))
    fy2 = min(h, int(math.ceil(face.bbox_xyxy[3])))
    cw, ch = fx2 - fx1, fy2 - fy1
    if cw < 24 or ch < 24:
        return 1.0, 0.0

    crop_rgb = image_rgb[fy1:fy2, fx1:fx2]

    # Build inner-face polygon mask (shrunk slightly inward to avoid background/hair border)
    oval_mask = np.zeros((ch, cw), dtype=np.uint8)
    has_landmarks = face.landmarks_2d.shape[0] >= 468 and float(face.landmarks_2d.max()) > 1.0
    if has_landmarks:
        offset = np.array([fx1, fy1], dtype=np.float32)
        oval_pts = face.landmarks_2d[list(_FACE_OVAL_INDICES)] - offset
        center = oval_pts.mean(axis=0)
        shrunk = center + 0.90 * (oval_pts - center)
        cv2.fillPoly(oval_mask, [np.round(shrunk).astype(np.int32)], 255)

        # Exclude eyes & lips so dark lashes/lipstick do not count as foreign objects
        for region_idx in (_LEFT_EYE_OVAL, _RIGHT_EYE_OVAL, _LIPS_OVAL):
            rpts = face.landmarks_2d[list(region_idx)] - np.array([fx1, fy1], dtype=np.float32)
            rc = rpts.mean(axis=0)
            expanded = rc + 1.20 * (rpts - rc)
            cv2.fillPoly(oval_mask, [np.round(expanded).astype(np.int32)], 0)
    else:
        cv2.ellipse(
            oval_mask,
            (cw // 2, ch // 2),
            (max(4, int(cw * 0.38)), max(4, int(ch * 0.42))),
            0,
            0,
            360,
            255,
            -1,
        )

    valid_pixels = oval_mask > 0
    total_valid = int(valid_pixels.sum())
    if total_valid < 50:
        return 1.0, 0.0

    # Broad YCrCb skin chromaticity check (works across diverse skin tones & bright/warm lighting)
    ycrcb = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_ch = ycrcb[:, :, 1]
    cb_ch = ycrcb[:, :, 2]

    # Standard skin chromaticity + bright highlight-skin allowance for pale/studio-lit faces
    skin_bool = (
        (y_ch >= 35)
        & (cr_ch >= 126)
        & (cr_ch <= 185)
        & (cb_ch >= 72)
        & (cb_ch <= 135)
    ) | (
        (y_ch >= 195)
        & (cr_ch >= 124)
        & (cr_ch <= 165)
        & (cb_ch >= 100)
        & (cb_ch <= 136)
    )

    skin_coverage = float(np.mean(skin_bool[valid_pixels]))

    # Check regional consistency (left vs right cheek, upper vs lower face) in CIE-Lab
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mid_x = cw // 2
    mid_y = ch // 2

    left_mask = valid_pixels.copy()
    left_mask[:, mid_x:] = False
    right_mask = valid_pixels.copy()
    right_mask[:, :mid_x] = False

    upper_mask = valid_pixels.copy()
    upper_mask[mid_y:, :] = False
    lower_mask = valid_pixels.copy()
    lower_mask[:mid_y, :] = False

    asymmetry_risk = 0.0
    is_frontal = face.yaw_deg is not None and abs(face.yaw_deg) <= 20.0

    if is_frontal and left_mask.sum() >= 30 and right_mask.sum() >= 30:
        left_skin = float(np.mean(skin_bool[left_mask]))
        right_skin = float(np.mean(skin_bool[right_mask]))
        skin_side_gap = abs(left_skin - right_skin)

        # Lab chromaticity + lightness divergence between left and right halves
        left_med = np.median(lab[left_mask], axis=0)
        right_med = np.median(lab[right_mask], axis=0)
        chroma_diff = float(np.linalg.norm(left_med[1:] - right_med[1:]))
        luma_diff = float(abs(left_med[0] - right_med[0]))

        # Large one-sided skin drop or strong color mismatch indicates half-face occlusion
        side_risk = max(
            np.clip((skin_side_gap - 0.18) / 0.35, 0.0, 1.0),
            np.clip((chroma_diff - 10.0) / 18.0, 0.0, 1.0)
            * np.clip((luma_diff - 12.0) / 30.0 + 0.4, 0.4, 1.0),
        )
        asymmetry_risk = max(asymmetry_risk, float(side_risk))

    # Lower-face occlusion (e.g. holding a book/cup/hand across mouth & chin)
    if upper_mask.sum() >= 30 and lower_mask.sum() >= 30:
        upper_skin = float(np.mean(skin_bool[upper_mask]))
        lower_skin = float(np.mean(skin_bool[lower_mask]))
        if upper_skin >= 0.55 and (upper_skin - lower_skin) >= 0.22:
            lower_drop_risk = float(np.clip((upper_skin - lower_skin - 0.18) / 0.38, 0.0, 1.0))
            asymmetry_risk = max(asymmetry_risk, lower_drop_risk)
        if lower_skin >= 0.55 and (lower_skin - upper_skin) >= 0.28:
            upper_drop_risk = float(np.clip((lower_skin - upper_skin - 0.24) / 0.38, 0.0, 1.0))
            asymmetry_risk = max(asymmetry_risk, upper_drop_risk)

    return float(np.clip(skin_coverage, 0.0, 1.0)), float(np.clip(asymmetry_risk, 0.0, 1.0))


def _estimate_frontal_kp_occlusion(
    person: PersonDetection | None,
    face: FaceDetection,
    kp_conf: float,
) -> float:
    """On frontal faces, missing/low-conf YOLO nose or eye keypoints suggest occlusion."""
    if person is None or face.yaw_deg is None or abs(face.yaw_deg) > 18.0:
        return 0.0

    kps = person.keypoints
    confs = [
        float(kps[KP_NOSE, 2]),
        float(kps[KP_LEFT_EYE, 2]),
        float(kps[KP_RIGHT_EYE, 2]),
    ]
    # If all 3 are high confidence (>= 0.65), risk is 0
    low_count = sum(1 for c in confs if c < max(0.45, kp_conf + 0.10))
    min_conf = min(confs)
    if low_count == 0:
        return 0.0
    if low_count >= 2 or min_conf < 0.20:
        return float(np.clip(0.55 + 0.20 * low_count, 0.0, 1.0))
    return float(np.clip((0.50 - min_conf) * 1.2, 0.0, 0.55))


def evaluate_face_occlusion(
    image_rgb: np.ndarray,
    person: PersonDetection | None,
    face: FaceDetection | None,
    kp_conf: float = 0.35,
) -> FaceOcclusionMetrics:
    """Evaluate whether a detected face is clean & unoccluded (1.0) or blocked (0.0)."""
    if face is None:
        return FaceOcclusionMetrics(
            unoccluded_score=0.0,
            hand_intrusion=0.0,
            skin_coverage=0.0,
            asymmetry_risk=0.0,
            pose_kp_risk=1.0,
            is_occluded=True,
            occlusion_reasons=("no_face",),
        )

    hand_intrusion = _estimate_hand_intrusion(person, face, kp_conf=kp_conf)
    skin_coverage, asymmetry_risk = _build_skin_mask_in_face(image_rgb, face)
    pose_kp_risk = _estimate_frontal_kp_occlusion(person, face, kp_conf=kp_conf)

    # Normal unoccluded skin coverage inside inner face oval is typically 0.68..0.98
    skin_loss_risk = float(np.clip((0.68 - skin_coverage) / 0.43, 0.0, 1.0))

    # Combine strongest occlusion signal with secondary signals
    combined_risk = max(
        hand_intrusion * 0.90,
        skin_loss_risk * 0.95,
        asymmetry_risk * 0.85,
        pose_kp_risk * 0.75,
        0.45 * hand_intrusion + 0.35 * skin_loss_risk + 0.20 * asymmetry_risk,
    )
    unoccluded_score = float(np.clip(1.0 - combined_risk, 0.0, 1.0))

    reasons: list[str] = []
    if hand_intrusion >= 0.40:
        reasons.append("hand_near_face")
    if skin_loss_risk >= 0.40:
        reasons.append("foreign_object_on_face")
    if asymmetry_risk >= 0.45:
        reasons.append("frontal_face_asymmetry")
    if pose_kp_risk >= 0.45:
        reasons.append("facial_keypoint_occluded")

    is_occluded = unoccluded_score < 0.58 or len(reasons) >= 2

    return FaceOcclusionMetrics(
        unoccluded_score=round(unoccluded_score, 4),
        hand_intrusion=round(hand_intrusion, 4),
        skin_coverage=round(skin_coverage, 4),
        asymmetry_risk=round(asymmetry_risk, 4),
        pose_kp_risk=round(pose_kp_risk, 4),
        is_occluded=is_occluded,
        occlusion_reasons=tuple(reasons),
    )
