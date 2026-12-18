"""Video metadata probing and input validation using PyAV (bundled FFmpeg)."""

from __future__ import annotations

import logging
from pathlib import Path

import av

from charframes.config.settings import AppSettings
from charframes.video.models import (
    ValidationIssue,
    VideoMetadata,
    VideoOrientation,
    VideoValidationResult,
)

logger = logging.getLogger("charframes.video.probe")


def normalize_rotation(raw_angle: int | float | str | None) -> int:
    """Normalize rotation metadata angle to one of {0, 90, 180, 270}."""
    if raw_angle is None:
        return 0
    try:
        angle = int(round(float(raw_angle)))
    except (TypeError, ValueError):
        return 0
    normalized = angle % 360
    # Snap to nearest 90-degree multiple
    snapped = int(round(normalized / 90.0) * 90) % 360
    return snapped


def _extract_rotation(video_stream: av.video.stream.VideoStream, first_frame: av.VideoFrame) -> int:
    """Extract display rotation from decoded frame displaymatrix or stream metadata."""
    frame_rot = getattr(first_frame, "rotation", 0)
    if frame_rot:
        return normalize_rotation(frame_rot)

    meta_rot = video_stream.metadata.get("rotate") if video_stream.metadata else None
    if meta_rot is not None:
        return normalize_rotation(meta_rot)

    return 0


def _extract_duration_seconds(
    container: av.container.InputContainer,
    video_stream: av.video.stream.VideoStream,
) -> float:
    """Compute video duration in seconds from stream or container metadata."""
    if video_stream.duration is not None and video_stream.time_base is not None:
        dur = float(video_stream.duration * video_stream.time_base)
        if dur > 0:
            return dur

    if container.duration is not None and container.duration > 0:
        return float(container.duration / av.time_base)

    # Fallback: scan packet timestamps if container omits duration header (e.g. some WebM/MKV)
    max_pts_sec = 0.0
    if video_stream.time_base is not None:
        for packet in container.demux(video_stream):
            if packet.pts is not None:
                pts_end = packet.pts + (packet.duration or 0)
                sec = float(pts_end * video_stream.time_base)
                if sec > max_pts_sec:
                    max_pts_sec = sec
    return max_pts_sec


def _compute_orientation(width: int, height: int) -> VideoOrientation:
    if width > height:
        return VideoOrientation.LANDSCAPE
    if height > width:
        return VideoOrientation.PORTRAIT
    return VideoOrientation.SQUARE


def probe_video(video_path: Path) -> VideoMetadata:
    """Open a video with PyAV, verify at least one frame decodes, and extract metadata."""
    path = Path(video_path).resolve()
    file_size_bytes = path.stat().st_size

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("视频文件中未找到有效的视频轨道。")

        video_stream = container.streams.video[0]
        video_stream.cctx.thread_type = "AUTO"

        # Decode one frame to guarantee decodability and read frame-level rotation metadata
        first_frame: av.VideoFrame | None = None
        for frame in container.decode(video_stream):
            first_frame = frame
            break

        if first_frame is None:
            raise ValueError("无法从该文件中解码出任何视频画面。")

        coded_width = first_frame.width or video_stream.codec_context.width
        coded_height = first_frame.height or video_stream.codec_context.height
        if coded_width <= 0 or coded_height <= 0:
            raise ValueError("视频分辨率无效。")

        rotation = _extract_rotation(video_stream, first_frame)
        if rotation in (90, 270):
            display_width, display_height = coded_height, coded_width
        else:
            display_width, display_height = coded_width, coded_height

        duration_seconds = _extract_duration_seconds(container, video_stream)

        rate = (
            video_stream.average_rate
            or video_stream.guessed_rate
            or video_stream.base_rate
        )
        fps = float(rate) if rate else 0.0
        codec_name = video_stream.codec_context.name or "unknown"
        bitrate = container.bit_rate or video_stream.bit_rate

    return VideoMetadata(
        path=path,
        file_name=path.name,
        file_size_bytes=file_size_bytes,
        duration_seconds=duration_seconds,
        coded_width=coded_width,
        coded_height=coded_height,
        rotation=rotation,
        display_width=display_width,
        display_height=display_height,
        fps=fps,
        codec_name=codec_name,
        orientation=_compute_orientation(display_width, display_height),
        bitrate=bitrate,
    )


def validate_video(video_path: Path | str, settings: AppSettings) -> VideoValidationResult:
    """Validate a video file against Stage 1 MVP rules (format, size, decodability, duration)."""
    path = Path(str(video_path).strip().strip('"').strip("'"))
    default_output_dir = (
        path.parent / settings.output_rules.default_subdir_name
        if path.parent
        else Path.cwd() / settings.output_rules.default_subdir_name
    )

    if not path.exists() or not path.is_file():
        return VideoValidationResult(
            is_valid=False,
            default_output_dir=default_output_dir,
            errors=[
                ValidationIssue(
                    code="FILE_NOT_FOUND",
                    message="未找到指定的视频文件，请检查路径是否正确。",
                )
            ],
        )

    limits = settings.video_limits
    supported_exts = tuple(ext.lower() for ext in limits.supported_extensions)
    supported_label = " / ".join(ext.lstrip(".").upper() for ext in supported_exts)

    errors: list[ValidationIssue] = []

    if path.suffix.lower() not in supported_exts:
        errors.append(
            ValidationIssue(
                code="UNSUPPORTED_FORMAT",
                message=(
                    f"不支持的文件格式（{path.suffix or '无扩展名'}）。"
                    f"支持格式：{supported_label}。"
                ),
            )
        )

    file_size_bytes = path.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    if file_size_bytes == 0:
        errors.append(
            ValidationIssue(
                code="EMPTY_FILE",
                message="视频文件为空（0 字节），无法解析。",
            )
        )
    elif file_size_mb > limits.max_file_size_mb:
        errors.append(
            ValidationIssue(
                code="FILE_TOO_LARGE",
                message=(
                    f"文件大小为 {file_size_mb:.1f} MB，超过上限 "
                    f"{int(limits.max_file_size_mb)} MB，请先压缩或选择其他视频。"
                ),
            )
        )

    # If format or size already failed fatally, still avoid decoding huge/non-video files
    if any(e.code in ("UNSUPPORTED_FORMAT", "EMPTY_FILE", "FILE_TOO_LARGE") for e in errors):
        return VideoValidationResult(
            is_valid=False,
            default_output_dir=default_output_dir,
            errors=errors,
        )

    try:
        metadata = probe_video(path)
    except Exception as exc:
        logger.warning("Failed to probe video %s: %s", path, exc)
        errors.append(
            ValidationIssue(
                code="UNDECODABLE",
                message=(
                    f"无法解码该视频文件，可能文件已损坏或编码不受支持。"
                    f"支持格式：{supported_label}。"
                ),
            )
        )
        return VideoValidationResult(
            is_valid=False,
            default_output_dir=default_output_dir,
            errors=errors,
        )

    if metadata.duration_seconds <= 0:
        errors.append(
            ValidationIssue(
                code="ZERO_DURATION",
                message="无法读取有效的视频时长，该文件可能已损坏。",
            )
        )
    elif metadata.duration_seconds > limits.max_duration_seconds:
        errors.append(
            ValidationIssue(
                code="DURATION_TOO_LONG",
                message=(
                    f"视频时长为 {metadata.duration_seconds:.1f} 秒，超过 "
                    f"{int(limits.max_duration_seconds)} 秒限制，请先裁切为 30 秒以内的片段。"
                ),
            )
        )

    return VideoValidationResult(
        is_valid=len(errors) == 0,
        default_output_dir=metadata.path.parent / settings.output_rules.default_subdir_name,
        metadata=metadata,
        errors=errors,
    )
