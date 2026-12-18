"""Stage 2 frame sampling (scaled for analysis) and exact-timestamp original-res decoding."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import av
import cv2
import numpy as np

from charframes.core.cancellation import CancellationToken
from charframes.video.models import VideoMetadata
from charframes.video.rotation import apply_rotation_rgb

logger = logging.getLogger("charframes.video.extractor")


@dataclass
class ExtractedFrame:
    """A sampled upright frame resized for fast visual analysis."""

    index: int
    timestamp_seconds: float
    pts: int | None
    image_rgb: np.ndarray
    orig_width: int
    orig_height: int


def scale_for_analysis(image_rgb: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """Proportionally downscale frame so max(width, height) <= max_side without upscaling."""
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side or max_side <= 0:
        return image_rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _frame_timestamp_seconds(
    frame: av.VideoFrame,
    time_base,
    fallback_index: int,
    fallback_fps: float,
) -> float:
    if frame.pts is not None and time_base is not None:
        return float(frame.pts * time_base)
    if frame.time is not None:
        return float(frame.time)
    if fallback_fps > 0:
        return fallback_index / fallback_fps
    return 0.0


def extract_analysis_frames(
    video_meta: VideoMetadata,
    fps: float = 4.0,
    max_side: int = 1280,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[ExtractedFrame]:
    """Sample frames at target fps in a single sequential decode pass and downscale for analysis."""
    if fps <= 0:
        raise ValueError("fps must be positive")

    interval = 1.0 / fps
    estimated_total = max(1, int(round(video_meta.duration_seconds * fps)))
    extracted: list[ExtractedFrame] = []
    next_target_ts = 0.0

    with av.open(str(video_meta.path)) as container:
        video_stream = container.streams.video[0]
        video_stream.cctx.thread_type = "AUTO"
        time_base = video_stream.time_base

        for raw_idx, frame in enumerate(container.decode(video_stream)):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

            ts = _frame_timestamp_seconds(frame, time_base, raw_idx, video_meta.fps)
            if ts + 1e-4 < next_target_ts:
                continue

            rgb = frame.to_ndarray(format="rgb24")
            frame_rot = getattr(frame, "rotation", 0) or video_meta.rotation
            upright = apply_rotation_rgb(rgb, frame_rot)
            orig_h, orig_w = upright.shape[:2]
            scaled = scale_for_analysis(upright, max_side=max_side)

            extracted.append(
                ExtractedFrame(
                    index=len(extracted),
                    timestamp_seconds=ts,
                    pts=frame.pts,
                    image_rgb=scaled,
                    orig_width=orig_w,
                    orig_height=orig_h,
                )
            )
            # Advance next target timestamp smoothly past current frame
            while next_target_ts <= ts + 1e-4:
                next_target_ts += interval

            if progress_cb is not None:
                progress_cb(len(extracted), max(estimated_total, len(extracted)))

    logger.info(
        "Extracted %d analysis frames from %s (target %.1f fps, max_side=%d)",
        len(extracted),
        video_meta.file_name,
        fps,
        max_side,
    )
    return extracted


def decode_original_frames_batch(
    video_meta: VideoMetadata,
    timestamps: list[float],
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[float, np.ndarray]:
    """Re-decode original-resolution upright RGB frames matching requested timestamps.

    Opens the source video once and performs a single exact forward decode pass so every
    exported frame matches the nearest true source frame at native resolution with zero
    seek drift.
    """
    if not timestamps:
        return {}

    unique_targets = sorted(set(timestamps))
    best_frames: dict[float, tuple[float, np.ndarray]] = {}
    remaining_idx = 0
    total_targets = len(unique_targets)

    with av.open(str(video_meta.path)) as container:
        video_stream = container.streams.video[0]
        video_stream.cctx.thread_type = "AUTO"
        time_base = video_stream.time_base

        # If the earliest requested timestamp is well past 0, seek safely before it
        if unique_targets[0] > 2.0 and time_base is not None:
            seek_ts = max(0.0, unique_targets[0] - 1.5)
            try:
                container.seek(int(seek_ts / float(time_base)), stream=video_stream, backward=True)
            except Exception:
                logger.debug("Seek before %.3fs failed; falling back to sequential decode", seek_ts)

        for raw_idx, frame in enumerate(container.decode(video_stream)):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

            ts = _frame_timestamp_seconds(frame, time_base, raw_idx, video_meta.fps)

            # Advance completed targets that are definitely behind current ts
            while (
                remaining_idx < total_targets
                and unique_targets[remaining_idx] in best_frames
                and ts > unique_targets[remaining_idx] + 0.15
            ):
                remaining_idx += 1
                if progress_cb is not None:
                    progress_cb(remaining_idx, total_targets)

            if remaining_idx >= total_targets:
                break

            # Evaluate current frame against active nearby targets
            converted_rgb: np.ndarray | None = None
            for idx in range(remaining_idx, total_targets):
                target = unique_targets[idx]
                diff = abs(ts - target)
                existing = best_frames.get(target)
                if existing is None or diff < existing[0]:
                    if converted_rgb is None:
                        raw_rgb = frame.to_ndarray(format="rgb24")
                        frame_rot = getattr(frame, "rotation", 0) or video_meta.rotation
                        converted_rgb = apply_rotation_rgb(raw_rgb, frame_rot)
                    best_frames[target] = (diff, converted_rgb)
                elif ts > target + 0.15:
                    continue
                if target > ts + 0.5:
                    break

    if progress_cb is not None:
        progress_cb(total_targets, total_targets)

    return {ts: img for ts, (_, img) in best_frames.items()}


def decode_original_frame_at(
    video_meta: VideoMetadata,
    timestamp_seconds: float,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Re-decode a single original-resolution upright RGB frame closest to timestamp_seconds."""
    batch = decode_original_frames_batch(
        video_meta,
        [timestamp_seconds],
        cancel_token=cancel_token,
    )
    if timestamp_seconds not in batch:
        raise RuntimeError(f"无法在时间点 {timestamp_seconds:.3f}s 解码原始帧。")
    return batch[timestamp_seconds]
