"""Configurable settings, thresholds, and scoring/angle weights (MVP: balanced preset)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class VideoLimits:
    """Confirmed MVP video input constraints."""

    max_duration_seconds: float = 30.0
    max_file_size_mb: float = 600.0
    supported_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    analysis_fps: float = 4.0
    analysis_max_side: int = 1280


@dataclass
class OutputRules:
    """Confirmed MVP output constraints."""

    min_count: int = 3
    max_count: int = 10
    default_count: int = 6
    default_subdir_name: str = "CharacterFrames"
    export_metadata_json: bool = True


@dataclass
class GoogleDriveSyncSettings:
    """Optional local-mount copy to Google Drive after export (best-effort, no retry)."""

    enabled: bool = True
    drive_path: str = r"G:\我的云端硬盘"
    subdir_name: str = "CharacterFrames"


@dataclass
class FaceYawThresholds:
    """Configurable head yaw boundaries (degrees) for face angle classification."""

    front_max_abs: float = 15.0
    angle_45_max_abs: float = 45.0


@dataclass
class ScoringWeights:
    """Quality scoring weights (automatically normalized when computing total score)."""

    face_sharpness: float = 0.25
    frame_sharpness: float = 0.20
    face_visibility_size: float = 0.15
    face_unoccluded: float = 0.20
    exposure_contrast: float = 0.12
    composition_completeness: float = 0.08

    def normalized(self) -> tuple[float, float, float, float, float, float]:
        vals = (
            max(0.0, float(self.face_sharpness)),
            max(0.0, float(self.frame_sharpness)),
            max(0.0, float(self.face_visibility_size)),
            max(0.0, float(self.face_unoccluded)),
            max(0.0, float(self.exposure_contrast)),
            max(0.0, float(self.composition_completeness)),
        )
        total = sum(vals)
        if total <= 1e-6:
            return (0.25, 0.20, 0.15, 0.20, 0.12, 0.08)
        return tuple(v / total for v in vals)  # type: ignore[return-value]


@dataclass
class AngleWeights:
    """Preference weights for each face orientation (0.0 skips that angle slot)."""

    front: float = 1.20
    left_45: float = 1.00
    right_45: float = 1.00
    left_profile: float = 0.90
    right_profile: float = 0.90
    unknown: float = 0.40

    def for_angle(self, angle_value: str) -> float:
        return max(0.0, float(getattr(self, angle_value, 0.40)))


@dataclass
class ShotWeights:
    """Preference weights for each framing/shot type (0.0 deprioritizes that shot slot)."""

    full: float = 1.05
    medium: float = 1.00
    close: float = 0.95
    unknown: float = 0.50

    def for_shot(self, shot_value: str) -> float:
        return max(0.0, float(getattr(self, shot_value, 0.50)))


@dataclass
class PenaltyWeights:
    """Configurable score deductions for common visual defects."""

    face_blurry: float = 0.25
    frame_blurry: float = 0.15
    exposure_issue: float = 0.12
    head_near_top_edge: float = 0.10
    eyes_closed: float = 0.14
    face_occluded: float = 0.28


@dataclass
class SelectionTuning:
    """Controls trade-off between raw quality score and visual diversity."""

    diversity_weight: float = 0.45
    dedup_similarity_threshold: float = 0.88


@dataclass
class QualityThresholds:
    """Thresholds for filtering invalid or low-quality frames (balanced preset)."""

    min_person_box_area_ratio: float = 0.03
    min_face_pixel_size: int = 48
    min_person_confidence: float = 0.50
    min_keypoint_confidence: float = 0.35
    min_quality_score: float = 0.40


def _filter_dataclass_kwargs(cls: type, raw: dict | None) -> dict:
    if not isinstance(raw, dict):
        return {}
    valid = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in raw.items() if k in valid}


@dataclass
class AppSettings:
    """Root application configuration persisted locally."""

    quality_preset: str = "balanced"
    video_limits: VideoLimits = field(default_factory=VideoLimits)
    output_rules: OutputRules = field(default_factory=OutputRules)
    gdrive_sync: GoogleDriveSyncSettings = field(default_factory=GoogleDriveSyncSettings)
    yaw_thresholds: FaceYawThresholds = field(default_factory=FaceYawThresholds)
    scoring_weights: ScoringWeights = field(default_factory=ScoringWeights)
    angle_weights: AngleWeights = field(default_factory=AngleWeights)
    shot_weights: ShotWeights = field(default_factory=ShotWeights)
    penalty_weights: PenaltyWeights = field(default_factory=PenaltyWeights)
    selection_tuning: SelectionTuning = field(default_factory=SelectionTuning)
    quality_thresholds: QualityThresholds = field(default_factory=QualityThresholds)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["video_limits"]["supported_extensions"] = list(
            self.video_limits.supported_extensions
        )
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AppSettings":
        video_data = _filter_dataclass_kwargs(VideoLimits, data.get("video_limits"))
        if "supported_extensions" in video_data:
            video_data["supported_extensions"] = tuple(video_data["supported_extensions"])
        return cls(
            quality_preset=data.get("quality_preset", "balanced"),
            video_limits=VideoLimits(**video_data),
            output_rules=OutputRules(
                **_filter_dataclass_kwargs(OutputRules, data.get("output_rules"))
            ),
            gdrive_sync=GoogleDriveSyncSettings(
                **_filter_dataclass_kwargs(GoogleDriveSyncSettings, data.get("gdrive_sync"))
            ),
            yaw_thresholds=FaceYawThresholds(
                **_filter_dataclass_kwargs(FaceYawThresholds, data.get("yaw_thresholds"))
            ),
            scoring_weights=ScoringWeights(
                **_filter_dataclass_kwargs(ScoringWeights, data.get("scoring_weights"))
            ),
            angle_weights=AngleWeights(
                **_filter_dataclass_kwargs(AngleWeights, data.get("angle_weights"))
            ),
            shot_weights=ShotWeights(
                **_filter_dataclass_kwargs(ShotWeights, data.get("shot_weights"))
            ),
            penalty_weights=PenaltyWeights(
                **_filter_dataclass_kwargs(PenaltyWeights, data.get("penalty_weights"))
            ),
            selection_tuning=SelectionTuning(
                **_filter_dataclass_kwargs(SelectionTuning, data.get("selection_tuning"))
            ),
            quality_thresholds=QualityThresholds(
                **_filter_dataclass_kwargs(QualityThresholds, data.get("quality_thresholds"))
            ),
        )


def load_settings(settings_file: Path) -> AppSettings:
    """Load settings from JSON file, creating or upgrading defaults seamlessly."""
    if not settings_file.exists():
        settings = AppSettings()
        save_settings(settings, settings_file)
        return settings
    with settings_file.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return AppSettings.from_dict(raw)


def save_settings(settings: AppSettings, settings_file: Path) -> None:
    """Persist settings to JSON file."""
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    with settings_file.open("w", encoding="utf-8") as fh:
        json.dump(settings.to_dict(), fh, indent=2, ensure_ascii=False)
