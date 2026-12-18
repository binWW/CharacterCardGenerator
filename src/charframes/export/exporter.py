"""Stage 2 & 6 original-resolution PNG and metadata.json exporter."""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from PIL import Image

from charframes.config.settings import GoogleDriveSyncSettings
from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.export.gdrive_sync import (
    GoogleDriveSyncResult,
    sync_export_to_gdrive,
)
from charframes.video import VideoMetadata, decode_original_frames_batch

logger = logging.getLogger("charframes.export.exporter")

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


@dataclass(frozen=True)
class ExportFrameSpec:
    """Descriptor for one selected frame to export at original resolution."""

    timestamp_seconds: float
    face_angle: str = "unknown"
    shot_type: str = "unknown"
    quality_score: float = 0.0


@dataclass(frozen=True)
class ExportResult:
    """Summary returned after successful export."""

    output_dir: Path
    exported_files: list[Path]
    metadata_path: Path | None
    gdrive_sync: GoogleDriveSyncResult | None = None


def sanitize_filename_part(text: str) -> str:
    """Remove Windows-illegal filename characters while preserving Chinese/Unicode text."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", text).strip().strip(".")
    return cleaned or "video"


def build_frame_filename(video_stem: str, order_index: int, spec: ExportFrameSpec) -> str:
    """Build Section 8 PNG filename: {stem}_{01}_{angle}_{shot}_{ts:06.3f}s.png."""
    safe_stem = sanitize_filename_part(video_stem)
    angle = sanitize_filename_part(spec.face_angle or "unknown")
    shot = sanitize_filename_part(spec.shot_type or "unknown")
    return f"{safe_stem}_{order_index:02d}_{angle}_{shot}_{spec.timestamp_seconds:06.3f}s.png"


def _create_unique_export_dir(output_root_dir: Path, video_stem: str, now: datetime) -> Path:
    root = Path(output_root_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe_stem = sanitize_filename_part(video_stem)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    base_name = f"{safe_stem}_{stamp}"
    candidate = root / base_name
    suffix = 1
    while candidate.exists():
        candidate = root / f"{base_name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def export_selected_frames(
    video_meta: VideoMetadata,
    specs: list[ExportFrameSpec],
    output_root_dir: Path,
    export_metadata_json: bool = True,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    gdrive_sync_settings: GoogleDriveSyncSettings | None = None,
) -> ExportResult:
    """Re-decode selected timestamps at native resolution and write PNG + metadata.json.

    If cancelled mid-export, removes the newly created incomplete directory without touching
    any previously exported results.
    """
    if not specs:
        raise ValueError("至少需要 1 张待导出帧。")

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    now = datetime.now().astimezone()
    export_dir = _create_unique_export_dir(output_root_dir, video_meta.path.stem, now)

    try:
        timestamps = [spec.timestamp_seconds for spec in specs]
        decoded = decode_original_frames_batch(
            video_meta,
            timestamps,
            cancel_token=cancel_token,
        )

        exported_files: list[Path] = []
        metadata_frames: list[dict] = []
        total = len(specs)

        for idx, spec in enumerate(specs, start=1):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

            rgb = decoded.get(spec.timestamp_seconds)
            if rgb is None:
                raise RuntimeError(f"无法解码时间点 {spec.timestamp_seconds:.3f}s 的原图。")

            filename = build_frame_filename(video_meta.path.stem, idx, spec)
            out_path = export_dir / filename
            Image.fromarray(rgb, mode="RGB").save(out_path, format="PNG")
            exported_files.append(out_path)
            metadata_frames.append(
                {
                    "file": filename,
                    "timestamp_seconds": round(spec.timestamp_seconds, 3),
                    "face_angle": spec.face_angle,
                    "shot_type": spec.shot_type,
                    "quality_score": round(float(spec.quality_score), 4),
                }
            )
            if progress_cb is not None:
                progress_cb(idx, total)

        metadata_path: Path | None = None
        if export_metadata_json:
            metadata_path = export_dir / "metadata.json"
            payload = {
                "source_video": video_meta.file_name,
                "processed_at": now.isoformat(timespec="seconds"),
                "output_count": len(exported_files),
                "frames": metadata_frames,
            }
            with metadata_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)

        logger.info("Exported %d PNG frames to %s", len(exported_files), export_dir)

        # Best-effort single-attempt copy to local Google Drive mount (never fails export)
        gdrive_result = (
            sync_export_to_gdrive(export_dir, gdrive_sync_settings)
            if gdrive_sync_settings is not None
            else None
        )

        return ExportResult(
            output_dir=export_dir,
            exported_files=exported_files,
            metadata_path=metadata_path,
            gdrive_sync=gdrive_result,
        )
    except TaskCancelledError:
        logger.info("Export cancelled; removing incomplete folder %s", export_dir)
        shutil.rmtree(export_dir, ignore_errors=True)
        raise
    except Exception:
        logger.exception("Export failed; removing incomplete folder %s", export_dir)
        shutil.rmtree(export_dir, ignore_errors=True)
        raise
