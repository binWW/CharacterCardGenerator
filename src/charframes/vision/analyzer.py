"""Stage 3 visual analysis orchestrator: YOLO Pose CUDA + MediaPipe Face Landmarker."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from charframes.config.paths import AppPaths
from charframes.config.settings import AppSettings
from charframes.core.cancellation import CancellationToken
from charframes.video.extractor import ExtractedFrame
from charframes.vision.face_detector import get_cached_face_detector
from charframes.vision.model_manager import ensure_models_downloaded
from charframes.vision.models import (
    KP_LEFT_EYE,
    KP_LEFT_SHOULDER,
    KP_NOSE,
    KP_RIGHT_EYE,
    KP_RIGHT_SHOULDER,
    FaceDetection,
    FrameAnalysis,
    PersonDetection,
    VisionTimingStats,
)
from charframes.vision.pose_detector import get_cached_pose_detector

logger = logging.getLogger("charframes.vision.analyzer")


def evaluate_subject_validity(
    person_count: int,
    person: PersonDetection | None,
    face: FaceDetection | None,
    img_w: int,
    img_h: int,
    settings: AppSettings,
) -> tuple[bool, list[str]]:
    """Apply Stage 3 single-subject filtering rules to one frame."""
    thresholds = settings.quality_thresholds
    reasons: list[str] = []

    if person is None or person_count == 0:
        reasons.append("no_person")
        return False, reasons

    if person.confidence < thresholds.min_person_confidence:
        reasons.append("low_person_confidence")

    if person.area_ratio < thresholds.min_person_box_area_ratio:
        reasons.append("person_too_small")

    # Check keypoint visibility: at least 3 upper-body/head keypoints reliable
    kps = person.keypoints
    upper_kps = (KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE, KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)
    visible_upper = sum(1 for i in upper_kps if kps[i, 2] >= thresholds.min_keypoint_confidence)
    total_visible = int((kps[:, 2] >= thresholds.min_keypoint_confidence).sum())
    if visible_upper < 2 or total_visible < 4:
        reasons.append("insufficient_keypoints")

    # Face check: adapt pixel threshold gently on compact videos (e.g. 448px wide)
    effective_min_face_px = min(
        float(thresholds.min_face_pixel_size),
        max(28.0, min(img_w, img_h) * 0.085),
    )
    if face is None:
        reasons.append("face_not_detected")
    else:
        if face.min_side_px < effective_min_face_px:
            reasons.append("face_too_small")
        # Reject if the face itself is severely sliced by frame boundaries
        fx1, fy1, fx2, fy2 = face.bbox_xyxy
        if fx1 <= 1.0 or fy1 <= 1.0 or fx2 >= img_w - 1.0 or fy2 >= img_h - 1.0:
            reasons.append("face_edge_clipped")

    # Reject if person is severely truncated on top + both horizontal sides
    if "top" in person.edge_clipped_sides and (
        "left" in person.edge_clipped_sides or "right" in person.edge_clipped_sides
    ):
        if face is None or face.bbox_xyxy[1] <= img_h * 0.02:
            reasons.append("person_edge_truncated")

    return len(reasons) == 0, reasons


def analyze_extracted_frames(
    frames: list[ExtractedFrame],
    paths: AppPaths,
    settings: AppSettings,
    cancel_token: CancellationToken | None = None,
    model_status_cb: Callable[[str, float], None] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[list[FrameAnalysis], VisionTimingStats]:
    """Run YOLO Pose (CUDA) and MediaPipe Face Landmarker on all sampled frames."""
    t_total_start = time.perf_counter()

    model_paths: dict[str, Path] = ensure_models_downloaded(
        paths.models_dir,
        cancel_token=cancel_token,
        status_cb=model_status_cb,
    )

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    total_frames = len(frames)
    if total_frames == 0:
        return [], VisionTimingStats(0, 0.0, 0.0, 0.0, 0)

    # 1. Batched YOLO Pose inference on CUDA
    t_pose_start = time.perf_counter()
    if progress_cb is not None:
        progress_cb(0, total_frames, "正在加载 YOLO Pose 模型并分析人体姿态...")

    pose_detector = get_cached_pose_detector(
        model_path=model_paths["yolo_pose"],
        config_dir=paths.config_dir,
        conf_threshold=max(0.25, settings.quality_thresholds.min_person_confidence - 0.15),
    )

    pose_results: list[tuple[int, PersonDetection | None]] = []
    batch_size = pose_detector.batch_size
    for start in range(0, total_frames, batch_size):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        chunk = [f.image_rgb for f in frames[start : start + batch_size]]
        pose_results.extend(pose_detector.detect_batch(chunk))
        if progress_cb is not None:
            done = min(total_frames, start + len(chunk))
            progress_cb(done, total_frames, f"正在分析人体姿态（{done}/{total_frames} 帧）...")

    t_pose_end = time.perf_counter()

    # 2. MediaPipe Face Landmarker on detected persons (reused singleton in IMAGE mode)
    t_face_start = time.perf_counter()
    analyses: list[FrameAnalysis] = []
    face_detector = get_cached_face_detector(model_path=model_paths["mediapipe_face"])
    for idx, (frame, (person_count, person)) in enumerate(zip(frames, pose_results)):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        h, w = frame.image_rgb.shape[:2]
        face: FaceDetection | None = None
        if person is not None:
            face = face_detector.detect(frame.image_rgb, person=person)

        is_valid, reject_reasons = evaluate_subject_validity(
            person_count=person_count,
            person=person,
            face=face,
            img_w=w,
            img_h=h,
            settings=settings,
        )

        analyses.append(
            FrameAnalysis(
                frame_index=frame.index,
                timestamp_seconds=frame.timestamp_seconds,
                image_width=w,
                image_height=h,
                person_count=person_count,
                person=person,
                face=face,
                is_valid_subject=is_valid,
                reject_reasons=reject_reasons,
            )
        )

        if progress_cb is not None:
            progress_cb(
                idx + 1,
                total_frames,
                f"正在分析人脸关键点（{idx + 1}/{total_frames} 帧）...",
            )

    t_face_end = time.perf_counter()
    timing = VisionTimingStats(
        frame_count=total_frames,
        pose_seconds=round(t_pose_end - t_pose_start, 3),
        face_seconds=round(t_face_end - t_face_start, 3),
        total_seconds=round(t_face_end - t_total_start, 3),
        valid_subject_count=sum(1 for a in analyses if a.is_valid_subject),
    )
    logger.info(
        "Vision analysis finished: %d frames (%d valid) | pose=%.2fs face=%.2fs total=%.2fs",
        timing.frame_count,
        timing.valid_subject_count,
        timing.pose_seconds,
        timing.face_seconds,
        timing.total_seconds,
    )
    return analyses, timing
