"""Stage 4 face angle and shot-type (framing) taggers."""

from __future__ import annotations

from charframes.config.settings import FaceYawThresholds
from charframes.scoring.models import FaceAngle, ShotType
from charframes.vision.models import (
    KP_LEFT_ANKLE,
    KP_LEFT_EAR,
    KP_LEFT_EYE,
    KP_LEFT_HIP,
    KP_LEFT_KNEE,
    KP_LEFT_SHOULDER,
    KP_NOSE,
    KP_RIGHT_ANKLE,
    KP_RIGHT_EAR,
    KP_RIGHT_EYE,
    KP_RIGHT_HIP,
    KP_RIGHT_KNEE,
    KP_RIGHT_SHOULDER,
    FaceDetection,
    PersonDetection,
)


def classify_face_angle(
    face: FaceDetection | None,
    thresholds: FaceYawThresholds,
) -> FaceAngle:
    """Classify head yaw into front / left_45 / right_45 / left_profile / right_profile."""
    if face is None or face.yaw_deg is None or face.confidence < 0.3:
        return FaceAngle.UNKNOWN

    # If head is pitched drastically (>55 deg), yaw classification becomes unreliable
    if face.pitch_deg is not None and abs(face.pitch_deg) > 55.0:
        return FaceAngle.UNKNOWN

    yaw = face.yaw_deg
    if abs(yaw) <= thresholds.front_max_abs:
        return FaceAngle.FRONT
    if -thresholds.angle_45_max_abs <= yaw < -thresholds.front_max_abs:
        return FaceAngle.LEFT_45
    if thresholds.front_max_abs < yaw <= thresholds.angle_45_max_abs:
        return FaceAngle.RIGHT_45
    if yaw < -thresholds.angle_45_max_abs:
        return FaceAngle.LEFT_PROFILE
    return FaceAngle.RIGHT_PROFILE


def _kp_visible(person: PersonDetection, idx: int, min_conf: float, img_w: int, img_h: int) -> bool:
    x, y, c = person.keypoints[idx]
    return bool(c >= min_conf and -5.0 <= x <= img_w + 5.0 and -5.0 <= y <= img_h + 5.0)


def classify_shot_type(
    person: PersonDetection | None,
    img_w: int,
    img_h: int,
    min_kp_conf: float = 0.35,
) -> ShotType:
    """Classify framing into close / medium / full / unknown per Section 2.3 & 6.3 rules.

    - Head to hips visible -> medium ("半身")
    - Head to below hips (knees/ankles reliable and box extends below hips) -> full ("全身")
    - Head/shoulders dominant without reliable lower body -> close ("近景")
    """
    if person is None:
        return ShotType.UNKNOWN

    head_ok = any(
        _kp_visible(person, i, min_kp_conf, img_w, img_h)
        for i in (KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE, KP_LEFT_EAR, KP_RIGHT_EAR)
    )
    if not head_ok:
        return ShotType.UNKNOWN

    shoulders_vis = [
        i
        for i in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)
        if _kp_visible(person, i, min_kp_conf, img_w, img_h)
    ]
    hips_vis = [
        i
        for i in (KP_LEFT_HIP, KP_RIGHT_HIP)
        if _kp_visible(person, i, min_kp_conf, img_w, img_h)
    ]
    lower_vis = [
        i
        for i in (KP_LEFT_KNEE, KP_RIGHT_KNEE, KP_LEFT_ANKLE, KP_RIGHT_ANKLE)
        if _kp_visible(person, i, min_kp_conf, img_w, img_h)
    ]

    if shoulders_vis and hips_vis:
        hip_y = float(max(person.keypoints[i, 1] for i in hips_vis))
        box_bottom = person.bbox_xyxy[3]
        person_h = max(1.0, person.height)
        extends_below_hip = (box_bottom - hip_y) >= 0.12 * person_h

        if lower_vis and extends_below_hip:
            return ShotType.FULL
        return ShotType.MEDIUM

    if shoulders_vis or person.area_ratio >= 0.18:
        return ShotType.CLOSE

    return ShotType.UNKNOWN
