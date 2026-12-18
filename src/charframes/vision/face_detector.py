"""MediaPipe Face Landmarker wrapper with pose-guided head ROI cropping and yaw estimation."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from charframes.vision.models import (
    KP_LEFT_EAR,
    KP_LEFT_EYE,
    KP_LEFT_SHOULDER,
    KP_NOSE,
    KP_RIGHT_EAR,
    KP_RIGHT_EYE,
    KP_RIGHT_SHOULDER,
    FaceDetection,
    PersonDetection,
)

logger = logging.getLogger("charframes.vision.face_detector")


def _extract_euler_from_matrix(mat4x4: np.ndarray) -> tuple[float, float, float]:
    """Extract head (yaw_deg, pitch_deg, roll_deg) from MediaPipe 4x4 facial transform matrix.

    Convention returned:
    - yaw_deg: near 0 for frontal face; negative when turned to image-left, positive to image-right
    - pitch_deg: head nod up/down
    - roll_deg: head tilt clockwise/counter-clockwise
    """
    rot = mat4x4[:3, :3].astype(np.float64)
    # Decompose standard rotation matrix R = Rz * Ry * Rx
    sy = math.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[1, 0], rot[0, 0])
    else:
        pitch = math.atan2(-rot[1, 2], rot[1, 1])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _estimate_yaw_from_2d_landmarks(landmarks_2d: np.ndarray) -> float | None:
    """Fallback yaw estimate from 2D nose tip vs left/right face contour landmarks."""
    if landmarks_2d.shape[0] < 455:
        return None
    nose_x = float(landmarks_2d[1, 0])
    left_cheek_x = float(landmarks_2d[234, 0])
    right_cheek_x = float(landmarks_2d[454, 0])
    span = abs(right_cheek_x - left_cheek_x)
    if span < 1e-3:
        return None
    mid_x = 0.5 * (left_cheek_x + right_cheek_x)
    # Normalized offset in [-1, 1] roughly maps to [-65, +65] degrees
    ratio = np.clip((nose_x - mid_x) / (0.5 * span), -1.0, 1.0)
    return float(ratio * 65.0)


def _compute_face_descriptor(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Compute a lightweight in-memory HSV+structure descriptor for deduplication only."""
    h, w = image_rgb.shape[:2]
    x1 = max(0, int(math.floor(bbox_xyxy[0])))
    y1 = max(0, int(math.floor(bbox_xyxy[1])))
    x2 = min(w, int(math.ceil(bbox_xyxy[2])))
    y2 = min(h, int(math.ceil(bbox_xyxy[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = image_rgb[y1:y2, x1:x2]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    vec = np.concatenate([gray.flatten()[::4], hist_h, hist_s]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-6 else None


def _build_head_roi(
    person: PersonDetection,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Build a generous upper-body/head ROI from YOLO Pose keypoints or upper person box."""
    kps = person.keypoints
    head_indices = (KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE, KP_LEFT_EAR, KP_RIGHT_EAR)
    valid_head = [kps[i, :2] for i in head_indices if kps[i, 2] >= 0.25]

    px1, py1, px2, py2 = person.bbox_xyxy
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)

    if len(valid_head) >= 2:
        pts = np.array(valid_head, dtype=np.float32)
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
        span = max(
            float(pts[:, 0].max() - pts[:, 0].min()),
            float(pts[:, 1].max() - pts[:, 1].min()),
        )
        # Use shoulder distance if available to size the head ROI reliably
        if kps[KP_LEFT_SHOULDER, 2] >= 0.25 and kps[KP_RIGHT_SHOULDER, 2] >= 0.25:
            shoulder_vec = kps[KP_LEFT_SHOULDER, :2] - kps[KP_RIGHT_SHOULDER, :2]
            shoulder_dist = float(np.linalg.norm(shoulder_vec))
            half_size = max(span * 1.8, shoulder_dist * 0.95, pw * 0.35, 64.0)
        else:
            half_size = max(span * 2.2, pw * 0.45, 72.0)

        x1 = int(max(0, math.floor(cx - half_size)))
        y1 = int(max(0, math.floor(cy - half_size)))
        x2 = int(min(img_w, math.ceil(cx + half_size)))
        y2 = int(min(img_h, math.ceil(cy + half_size)))
    else:
        # Fallback: upper 50% of the person box with horizontal margin
        pad_x = pw * 0.15
        pad_y = ph * 0.08
        x1 = int(max(0, math.floor(px1 - pad_x)))
        y1 = int(max(0, math.floor(py1 - pad_y)))
        x2 = int(min(img_w, math.ceil(px2 + pad_x)))
        y2 = int(min(img_h, math.ceil(py1 + ph * 0.50)))

    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


class MediaPipeFaceDetector:
    """Local MediaPipe Face Landmarker wrapper."""

    def __init__(self, model_path: Path, min_confidence: float = 0.4) -> None:
        self.model_path = Path(model_path)
        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "MediaPipeFaceDetector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _run_on_crop(
        self,
        image_rgb: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> FaceDetection | None:
        x1, y1, x2, y2 = roi
        crop = image_rgb[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        if ch < 20 or cw < 20:
            return None

        # Upscale small head ROIs to improve MediaPipe detection on full-body / compact videos
        min_dim = min(ch, cw)
        if min_dim < 180:
            scale = 240.0 / float(min_dim)
            work = cv2.resize(
                crop,
                (int(round(cw * scale)), int(round(ch * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            work = np.ascontiguousarray(crop)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=work)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        pts = np.array([[lm.x * cw + x1, lm.y * ch + y1] for lm in lms], dtype=np.float32)

        fx1 = float(np.clip(pts[:, 0].min(), 0, image_rgb.shape[1]))
        fy1 = float(np.clip(pts[:, 1].min(), 0, image_rgb.shape[0]))
        fx2 = float(np.clip(pts[:, 0].max(), 0, image_rgb.shape[1]))
        fy2 = float(np.clip(pts[:, 1].max(), 0, image_rgb.shape[0]))
        fw = max(0.0, fx2 - fx1)
        fh = max(0.0, fy2 - fy1)

        yaw_deg: float | None = None
        pitch_deg: float | None = None
        roll_deg: float | None = None

        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if mat.shape == (4, 4):
                yaw_deg, pitch_deg, roll_deg = _extract_euler_from_matrix(mat)

        if yaw_deg is None:
            yaw_deg = _estimate_yaw_from_2d_landmarks(pts)

        descriptor = _compute_face_descriptor(image_rgb, (fx1, fy1, fx2, fy2))

        return FaceDetection(
            bbox_xyxy=(fx1, fy1, fx2, fy2),
            width_px=fw,
            height_px=fh,
            landmarks_2d=pts,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            confidence=1.0,
            face_descriptor=descriptor,
        )

    def detect(
        self,
        image_rgb: np.ndarray,
        person: PersonDetection | None = None,
    ) -> FaceDetection | None:
        """Detect face landmarks using pose-guided head ROI first, falling back to full frame."""
        h, w = image_rgb.shape[:2]
        if person is not None:
            roi = _build_head_roi(person, w, h)
            det = self._run_on_crop(image_rgb, roi)
            if det is not None:
                return det

        return self._run_on_crop(image_rgb, (0, 0, w, h))


_FACE_DETECTOR_CACHE: dict[tuple[Path, float], MediaPipeFaceDetector] = {}
_FACE_DETECTOR_LOCK = threading.Lock()


def get_cached_face_detector(
    model_path: Path,
    min_confidence: float = 0.4,
) -> MediaPipeFaceDetector:
    """Return a process-wide cached MediaPipeFaceDetector (IMAGE mode is stateless).

    Avoids MediaPipe 1.4 LiteRT Windows native handle crash (0xc0000008) on repeated
    destroy/recreate cycles and eliminates redundant model initialization across videos.
    """
    key = (Path(model_path).resolve(), round(float(min_confidence), 3))
    with _FACE_DETECTOR_LOCK:
        detector = _FACE_DETECTOR_CACHE.get(key)
        if detector is None:
            detector = MediaPipeFaceDetector(model_path=key[0], min_confidence=key[1])
            _FACE_DETECTOR_CACHE[key] = detector
        return detector

