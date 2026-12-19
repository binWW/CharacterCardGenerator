"""Stage 4 image quality scoring using OpenCV and configurable weights."""

from __future__ import annotations

import math

import cv2
import numpy as np

from charframes.config.settings import AppSettings
from charframes.scoring.models import FaceAngle, QualityBreakdown, ScoredCandidate
from charframes.scoring.occlusion import evaluate_face_occlusion
from charframes.scoring.tagger import classify_face_angle, classify_shot_type
from charframes.video.extractor import ExtractedFrame
from charframes.vision.models import FaceDetection, FrameAnalysis, PersonDetection


def _crop_clamped(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> np.ndarray | None:
    h, w = image_rgb.shape[:2]
    x1 = max(0, int(math.floor(bbox_xyxy[0])))
    y1 = max(0, int(math.floor(bbox_xyxy[1])))
    x2 = min(w, int(math.ceil(bbox_xyxy[2])))
    y2 = min(h, int(math.ceil(bbox_xyxy[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image_rgb[y1:y2, x1:x2]


def _compute_sharpness_score(
    crop_rgb: np.ndarray,
    target_width: int,
    ref_lap: float,
    ref_sob: float,
) -> float:
    """Resolution-normalized sharpness combining Laplacian variance and Sobel edge energy."""
    h, w = crop_rgb.shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    scale = target_width / float(max(w, h))
    resized = cv2.resize(
        crop_rgb,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sob_mean = float(np.mean(gx * gx + gy * gy))

    # Smooth saturating mapping x / (x + ref) in [0, 1)
    lap_norm = lap_var / (lap_var + ref_lap)
    sob_norm = sob_mean / (sob_mean + ref_sob)
    return float(np.clip(0.60 * lap_norm + 0.40 * sob_norm, 0.0, 1.0))


def _compute_exposure_contrast_score(crop_rgb: np.ndarray) -> tuple[float, list[str]]:
    """Evaluate exposure balance, dynamic contrast, and highlight/shadow clipping."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean_luma = float(gray.mean())
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_span = float(p95 - p5)
    over_ratio = float(np.mean(gray >= 248.0))
    under_ratio = float(np.mean(gray <= 12.0))

    # Ideal mean brightness around 80..180
    if 75.0 <= mean_luma <= 185.0:
        luma_score = 1.0
    elif mean_luma < 75.0:
        luma_score = max(0.0, mean_luma / 75.0)
    else:
        luma_score = max(0.0, (255.0 - mean_luma) / 70.0)

    contrast_score = float(np.clip((contrast_span - 25.0) / 115.0, 0.0, 1.0))
    clip_penalty = float(np.clip((over_ratio + under_ratio) * 1.5, 0.0, 0.6))

    issues: list[str] = []
    if mean_luma < 42.0 or under_ratio > 0.35:
        issues.append("underexposed")
    if mean_luma > 220.0 or over_ratio > 0.25:
        issues.append("overexposed")
    if contrast_span < 35.0:
        issues.append("low_contrast")

    score = float(np.clip(0.55 * luma_score + 0.45 * contrast_score - clip_penalty, 0.0, 1.0))
    return score, issues


def _compute_eye_openness_ear(face: FaceDetection | None) -> float | None:
    """Compute max(left_EAR, right_EAR) from MediaPipe 468/478 face landmarks."""
    if face is None or face.landmarks_2d.shape[0] < 388:
        return None
    pts = face.landmarks_2d

    def _ear(c1: int, c2: int, t1: int, b1: int, t2: int, b2: int) -> float | None:
        horiz = float(np.linalg.norm(pts[c1] - pts[c2]))
        if horiz < 1e-3:
            return None
        v1 = float(np.linalg.norm(pts[t1] - pts[b1]))
        v2 = float(np.linalg.norm(pts[t2] - pts[b2]))
        return (v1 + v2) / (2.0 * horiz)

    ears = [
        val
        for val in (
            _ear(33, 133, 160, 144, 158, 153),
            _ear(362, 263, 385, 380, 387, 373),
        )
        if val is not None
    ]
    return max(ears) if ears else None


def _compute_face_visibility_score(
    face: FaceDetection | None,
    img_w: int,
    img_h: int,
) -> float:
    if face is None:
        return 0.0
    # Size score: reaches ~1.0 when face min_side >= 120px or >= 22% of frame short side
    short_side = float(max(1, min(img_w, img_h)))
    rel_size = face.min_side_px / short_side
    size_score = float(np.clip(max(face.min_side_px / 120.0, rel_size / 0.22), 0.0, 1.0))

    # Moderate pitch/roll keeps facial features clear
    pose_factor = 1.0
    if face.pitch_deg is not None and abs(face.pitch_deg) > 25.0:
        pose_factor *= max(0.4, 1.0 - (abs(face.pitch_deg) - 25.0) / 60.0)
    if face.roll_deg is not None and abs(face.roll_deg) > 25.0:
        pose_factor *= max(0.5, 1.0 - (abs(face.roll_deg) - 25.0) / 70.0)

    return float(np.clip(size_score * pose_factor * face.confidence, 0.0, 1.0))


def _compute_composition_score(
    person: PersonDetection | None,
    face: FaceDetection | None,
    img_w: int,
    img_h: int,
    kp_conf: float,
) -> float:
    if person is None:
        return 0.0

    # Keypoint completeness
    kp_ratio = float(np.mean(person.keypoints[:, 2] >= kp_conf))

    # Margin breathing room (bottom edge contact is normal for close/medium shots)
    margin_score = 1.0
    if "top" in person.edge_clipped_sides:
        margin_score -= 0.35
    if "left" in person.edge_clipped_sides:
        margin_score -= 0.20
    if "right" in person.edge_clipped_sides:
        margin_score -= 0.20

    # Face nicely inside frame horizontally
    if face is not None:
        fcx = 0.5 * (face.bbox_xyxy[0] + face.bbox_xyxy[2]) / max(1, img_w)
        center_bonus = 1.0 - min(1.0, abs(fcx - 0.5) * 1.4)
    else:
        center_bonus = 0.3

    raw_comp = 0.45 * max(0.0, margin_score) + 0.35 * kp_ratio + 0.20 * center_bonus
    return float(np.clip(raw_comp, 0.0, 1.0))


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit difference perceptual hash (boolean array) for deduplication."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten()


def compute_color_histogram(image_rgb: np.ndarray) -> np.ndarray:
    """Compute normalized HSV histogram for visual similarity clustering."""
    small = cv2.resize(image_rgb, (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    total = float(hist.sum())
    return (hist / total) if total > 1e-6 else hist


def score_frame(
    frame: ExtractedFrame,
    analysis: FrameAnalysis,
    settings: AppSettings,
) -> ScoredCandidate:
    """Compute Stage 4 tags, sub-scores, penalties, and qualification status for one frame."""
    w_face, w_frame, w_vis, w_unocc, w_exp, w_comp = settings.scoring_weights.normalized()
    penalties = settings.penalty_weights
    thresholds = settings.quality_thresholds
    h, w = frame.image_rgb.shape[:2]

    face_angle = classify_face_angle(analysis.face, settings.yaw_thresholds)
    shot_type = classify_shot_type(
        analysis.person,
        img_w=w,
        img_h=h,
        min_kp_conf=thresholds.min_keypoint_confidence,
    )

    # Crops for sharpness & exposure
    face_crop = _crop_clamped(frame.image_rgb, analysis.face.bbox_xyxy) if analysis.face else None
    person_crop = (
        _crop_clamped(frame.image_rgb, analysis.person.bbox_xyxy) if analysis.person else None
    )

    face_sharpness = (
        _compute_sharpness_score(face_crop, target_width=160, ref_lap=140.0, ref_sob=1200.0)
        if face_crop is not None
        else 0.0
    )
    subject_region = person_crop if person_crop is not None else frame.image_rgb
    frame_sharpness = _compute_sharpness_score(
        subject_region, target_width=320, ref_lap=160.0, ref_sob=1400.0
    )
    face_vis = _compute_face_visibility_score(analysis.face, w, h)
    exposure_region = face_crop if face_crop is not None else subject_region
    exposure_contrast, exp_issues = _compute_exposure_contrast_score(exposure_region)
    composition = _compute_composition_score(
        analysis.person,
        analysis.face,
        w,
        h,
        kp_conf=thresholds.min_keypoint_confidence,
    )
    occlusion = evaluate_face_occlusion(
        frame.image_rgb,
        analysis.person,
        analysis.face,
        kp_conf=thresholds.min_keypoint_confidence,
    )

    penalty = 0.0
    penalty_reasons: list[str] = []

    if face_sharpness < 0.22:
        penalty += penalties.face_blurry
        penalty_reasons.append("face_blurry")
    if frame_sharpness < 0.18:
        penalty += penalties.frame_blurry
        penalty_reasons.append("frame_blurry")
    for issue in exp_issues:
        penalty += penalties.exposure_issue
        penalty_reasons.append(issue)
    if analysis.person is not None and "top" in analysis.person.edge_clipped_sides:
        penalty += penalties.head_near_top_edge
        penalty_reasons.append("head_near_top_edge")
    max_ear = _compute_eye_openness_ear(analysis.face)
    if max_ear is not None and max_ear < 0.17:
        penalty += penalties.eyes_closed
        penalty_reasons.append("eyes_closed")
    if occlusion.is_occluded:
        # Apply full occlusion penalty on frontal faces, gentler on turned profiles
        occ_scale = 1.0 if face_angle == FaceAngle.FRONT else 0.75
        penalty += penalties.face_occluded * occ_scale
        penalty_reasons.append("face_occluded")
        for r in occlusion.occlusion_reasons:
            if r not in penalty_reasons:
                penalty_reasons.append(r)

    raw_total = (
        w_face * face_sharpness
        + w_frame * frame_sharpness
        + w_vis * face_vis
        + w_unocc * occlusion.unoccluded_score
        + w_exp * exposure_contrast
        + w_comp * composition
        - penalty
    )
    total_score = float(np.clip(raw_total, 0.0, 1.0))

    eliminate_reasons = list(analysis.reject_reasons)
    if total_score < thresholds.min_quality_score:
        eliminate_reasons.append("low_quality_score")
    if "face_blurry" in penalty_reasons and face_sharpness < 0.12:
        eliminate_reasons.append("severe_blur")
    if occlusion.unoccluded_score < 0.30 and (
        occlusion.hand_intrusion >= 0.65 or occlusion.skin_coverage < 0.30
    ):
        eliminate_reasons.append("severe_face_occlusion")

    is_qualified = analysis.is_valid_subject and len(eliminate_reasons) == 0

    quality = QualityBreakdown(
        face_sharpness=round(face_sharpness, 4),
        frame_sharpness=round(frame_sharpness, 4),
        face_visibility_size=round(face_vis, 4),
        exposure_contrast=round(exposure_contrast, 4),
        composition_completeness=round(composition, 4),
        penalty=round(penalty, 4),
        total_score=round(total_score, 4),
        penalty_reasons=tuple(penalty_reasons),
        face_unoccluded=round(occlusion.unoccluded_score, 4),
    )

    dhash = compute_dhash(frame.image_rgb) if is_qualified else None
    color_hist = compute_color_histogram(subject_region) if is_qualified else None

    return ScoredCandidate(
        frame_index=frame.index,
        timestamp_seconds=frame.timestamp_seconds,
        analysis=analysis,
        face_angle=face_angle,
        shot_type=shot_type,
        quality=quality,
        is_qualified=is_qualified,
        eliminate_reasons=eliminate_reasons,
        dhash=dhash,
        color_hist=color_hist,
    )


def score_all_frames(
    frames: list[ExtractedFrame],
    analyses: list[FrameAnalysis],
    settings: AppSettings,
) -> list[ScoredCandidate]:
    """Score every analyzed frame."""
    return [
        score_frame(frame, analysis, settings)
        for frame, analysis in zip(frames, analyses)
    ]
