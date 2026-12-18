"""Video probing, validation, URL download, frame extraction, and decoding (Stage 1-2)."""

from .downloader import (
    DownloadError,
    DownloadProgress,
    DownloadResult,
    download_video_from_url,
    extract_http_url,
    is_direct_video_url,
)
from .extractor import (
    ExtractedFrame,
    decode_original_frame_at,
    decode_original_frames_batch,
    extract_analysis_frames,
    scale_for_analysis,
)
from .models import (
    ValidationIssue,
    VideoMetadata,
    VideoOrientation,
    VideoValidationResult,
)
from .probe import normalize_rotation, probe_video, validate_video
from .rotation import apply_rotation_rgb

__all__ = [
    "DownloadError",
    "DownloadProgress",
    "DownloadResult",
    "ExtractedFrame",
    "ValidationIssue",
    "VideoMetadata",
    "VideoOrientation",
    "VideoValidationResult",
    "apply_rotation_rgb",
    "decode_original_frame_at",
    "decode_original_frames_batch",
    "download_video_from_url",
    "extract_analysis_frames",
    "extract_http_url",
    "is_direct_video_url",
    "normalize_rotation",
    "probe_video",
    "scale_for_analysis",
    "validate_video",
]
