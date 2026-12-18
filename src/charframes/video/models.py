"""Data models for Stage 1 video metadata and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class VideoOrientation(str, Enum):
    LANDSCAPE = "landscape"
    PORTRAIT = "portrait"
    SQUARE = "square"

    @property
    def label_zh(self) -> str:
        if self == VideoOrientation.LANDSCAPE:
            return "横屏"
        if self == VideoOrientation.PORTRAIT:
            return "竖屏"
        return "方形"


@dataclass(frozen=True)
class VideoMetadata:
    """Probed metadata for a local video file."""

    path: Path
    file_name: str
    file_size_bytes: int
    duration_seconds: float
    coded_width: int
    coded_height: int
    rotation: int
    display_width: int
    display_height: int
    fps: float
    codec_name: str
    orientation: VideoOrientation
    bitrate: int | None = None

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024 * 1024)

    @property
    def resolution_label(self) -> str:
        return f"{self.display_width} × {self.display_height}"

    @property
    def orientation_label(self) -> str:
        if self.rotation:
            return f"{self.orientation.label_zh}（含 {self.rotation}° 旋转元数据）"
        return self.orientation.label_zh


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation failure reason."""

    code: str
    message: str


@dataclass
class VideoValidationResult:
    """Result of validating an imported video file against MVP rules."""

    is_valid: bool
    default_output_dir: Path
    metadata: VideoMetadata | None = None
    errors: list[ValidationIssue] = field(default_factory=list)
