"""Serializable task state models for the CharacterFrames LAN server."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class TaskPhase(str, Enum):
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    DOWNLOAD_FAILED = "download_failed"
    ANALYZING_QUEUED = "analyzing_queued"
    ANALYZING = "analyzing"
    COMPLETED = "completed"
    ANALYSIS_FAILED = "analysis_failed"
    CANCELLED = "cancelled"


@dataclass
class VideoInfoSummary:
    file_name: str
    file_size_mb: float
    duration_seconds: float
    display_width: int
    display_height: int
    fps: float
    codec_name: str
    orientation: str
    orientation_zh: str
    can_analyze: bool = True
    analyze_block_reason: str = ""


@dataclass
class FrameItemSummary:
    file_name: str
    timestamp_seconds: float
    face_angle: str
    face_angle_zh: str
    shot_type: str
    shot_type_zh: str
    quality_score: float
    face_unoccluded: float
    face_sharpness: float
    penalty: float


@dataclass
class GDriveSyncSummary:
    status: str = "pending"  # pending | disabled | success | failed
    target_dir: str | None = None
    copied_files: int = 0
    message: str = ""
    source_synced: bool = False
    analysis_synced: bool = False


@dataclass
class LanTaskRecord:
    task_id: str
    platform: str  # douyin | xiaohongshu | direct
    source_input: str
    source_url: str
    title: str = ""
    phase: str = TaskPhase.DOWNLOADING.value
    stage_text: str = "正在准备下载..."
    progress: float = 0.0
    error_message: str = ""
    notices: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    task_dir: str = ""
    source_video_path: str = ""
    export_dir: str = ""
    zip_path: str = ""
    target_count: int = 6
    video_info: VideoInfoSummary | None = None
    frames: list[FrameItemSummary] = field(default_factory=list)
    gdrive_sync: GDriveSyncSummary = field(default_factory=GDriveSyncSummary)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_public_dict(self) -> dict:
        """Return safe JSON dict for mobile clients (omitting raw internal paths where unneeded)."""
        data = self.to_dict()
        # Keep task_id and human-friendly fields; expose URLs via REST endpoints
        data["has_source_video"] = bool(self.source_video_path)
        data["has_analysis_results"] = bool(self.frames)
        data.pop("task_dir", None)
        data.pop("source_video_path", None)
        data.pop("export_dir", None)
        data.pop("zip_path", None)
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> "LanTaskRecord":
        vi_raw = raw.get("video_info")
        vi = VideoInfoSummary(**vi_raw) if isinstance(vi_raw, dict) else None
        frames_raw = raw.get("frames") or []
        frames = [FrameItemSummary(**f) for f in frames_raw if isinstance(f, dict)]
        gd_raw = raw.get("gdrive_sync")
        gd = GDriveSyncSummary(**gd_raw) if isinstance(gd_raw, dict) else GDriveSyncSummary()
        return cls(
            task_id=str(raw.get("task_id", "")),
            platform=str(raw.get("platform", "unknown")),
            source_input=str(raw.get("source_input", "")),
            source_url=str(raw.get("source_url", "")),
            title=str(raw.get("title", "")),
            phase=str(raw.get("phase", TaskPhase.DOWNLOAD_FAILED.value)),
            stage_text=str(raw.get("stage_text", "")),
            progress=float(raw.get("progress", 0.0)),
            error_message=str(raw.get("error_message", "")),
            notices=list(raw.get("notices") or []),
            created_at=str(raw.get("created_at", "")),
            updated_at=str(raw.get("updated_at", "")),
            task_dir=str(raw.get("task_dir", "")),
            source_video_path=str(raw.get("source_video_path", "")),
            export_dir=str(raw.get("export_dir", "")),
            zip_path=str(raw.get("zip_path", "")),
            target_count=int(raw.get("target_count", 6)),
            video_info=vi,
            frames=frames,
            gdrive_sync=gd,
        )
