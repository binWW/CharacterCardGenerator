"""End-to-end local analysis pipeline coordinating Stages 2-5 with instant re-scoring."""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

from charframes.config.paths import AppPaths
from charframes.config.settings import AppSettings
from charframes.core.cancellation import CancellationToken
from charframes.export import TaskTempDir
from charframes.scoring import ScoredCandidate, SelectionResult, score_all_frames, select_keyframes
from charframes.video import ExtractedFrame, VideoMetadata, extract_analysis_frames
from charframes.vision import FrameAnalysis, VisionTimingStats, analyze_extracted_frames

logger = logging.getLogger("charframes.core.pipeline")


@dataclass(frozen=True)
class PipelineProgress:
    """Progress snapshot reported to Page 2 during background analysis."""

    stage_title: str
    detail: str
    progress: float  # 0.0 .. 1.0
    eta_seconds: float | None = None


@dataclass
class CandidatePreview:
    """Scored candidate paired with an in-memory JPEG thumbnail (no temp files on disk)."""

    candidate: ScoredCandidate
    thumbnail_bytes: bytes


@dataclass
class AnalysisPipelineResult:
    """Complete result produced by Stages 2-5 for Page 3 confirmation and instant re-tuning."""

    video: VideoMetadata
    output_dir: Path
    target_count: int
    selection: SelectionResult
    timing: VisionTimingStats
    total_elapsed_seconds: float
    selected_previews: list[CandidatePreview]
    backup_previews: list[CandidatePreview]
    # Cached in-memory frames & Stage 3 vision outputs for instant (<0.1s) weight re-tuning
    extracted_frames: list[ExtractedFrame] = field(default_factory=list)
    frame_analyses: list[FrameAnalysis] = field(default_factory=list)
    thumbnail_cache: dict[int, bytes] = field(default_factory=dict)


def _encode_thumbnail_jpeg(frame: ExtractedFrame, max_side: int = 420) -> bytes:
    """Encode an in-memory JPEG thumbnail for Flet preview (avoids writing temp screenshots)."""
    im = Image.fromarray(frame.image_rgb, mode="RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def _build_previews(
    selection: SelectionResult,
    frames_by_index: dict[int, ExtractedFrame],
    thumbnail_cache: dict[int, bytes],
) -> tuple[list[CandidatePreview], list[CandidatePreview]]:
    def _get_thumb(frame_index: int) -> bytes:
        cached = thumbnail_cache.get(frame_index)
        if cached is None:
            cached = _encode_thumbnail_jpeg(frames_by_index[frame_index])
            thumbnail_cache[frame_index] = cached
        return cached

    selected_previews = [
        CandidatePreview(candidate=cand, thumbnail_bytes=_get_thumb(cand.frame_index))
        for cand in selection.selected
        if cand.frame_index in frames_by_index
    ]
    backup_previews = [
        CandidatePreview(candidate=cand, thumbnail_bytes=_get_thumb(cand.frame_index))
        for cand in selection.backups[:18]
        if cand.frame_index in frames_by_index
    ]
    return selected_previews, backup_previews


def rescore_and_select(
    prev_result: AnalysisPipelineResult,
    settings: AppSettings,
    target_count: int | None = None,
) -> AnalysisPipelineResult:
    """Instantly re-run Stage 4 scoring + Stage 5 selection on cached Stage 3 vision results.

    Lets the user tune quality/angle/shot/penalty weights across multiple rounds in <0.1s
    without re-decoding the video or re-running YOLO Pose / MediaPipe Face Landmarker.
    """
    if not prev_result.extracted_frames or not prev_result.frame_analyses:
        raise ValueError("当前结果未缓存中间视觉分析数据，请先执行一次完整分析。")

    t0 = time.perf_counter()
    count = target_count if target_count is not None else prev_result.target_count
    scored = score_all_frames(prev_result.extracted_frames, prev_result.frame_analyses, settings)
    selection = select_keyframes(scored, target_count=count, settings=settings)

    frames_by_index = {f.index: f for f in prev_result.extracted_frames}
    thumb_cache = dict(prev_result.thumbnail_cache)
    selected_previews, backup_previews = _build_previews(selection, frames_by_index, thumb_cache)

    elapsed = round(time.perf_counter() - t0, 3)
    logger.info(
        "Instant rescore completed for %s in %.3fs | success=%s selected=%d backups=%d",
        prev_result.video.file_name,
        elapsed,
        selection.success,
        len(selected_previews),
        len(backup_previews),
    )

    return AnalysisPipelineResult(
        video=prev_result.video,
        output_dir=prev_result.output_dir,
        target_count=count,
        selection=selection,
        timing=prev_result.timing,
        total_elapsed_seconds=elapsed,
        selected_previews=selected_previews,
        backup_previews=backup_previews,
        extracted_frames=prev_result.extracted_frames,
        frame_analyses=prev_result.frame_analyses,
        thumbnail_cache=thumb_cache,
    )


def run_analysis_pipeline(
    video: VideoMetadata,
    output_dir: Path,
    target_count: int,
    paths: AppPaths,
    settings: AppSettings,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[PipelineProgress], None] | None = None,
) -> AnalysisPipelineResult:
    """Execute full offline analysis: model check -> extract -> pose+face -> score -> select."""
    started_at = time.perf_counter()

    def _emit(stage_title: str, detail: str, progress: float) -> None:
        if progress_cb is None:
            return
        clamped = max(0.0, min(1.0, progress))
        elapsed = time.perf_counter() - started_at
        eta: float | None = None
        if clamped >= 0.08 and clamped < 0.995:
            eta = max(0.0, elapsed * (1.0 - clamped) / clamped)
        progress_cb(
            PipelineProgress(
                stage_title=stage_title,
                detail=detail,
                progress=clamped,
                eta_seconds=eta,
            )
        )

    with TaskTempDir(paths.temp_root_dir, prefix="task_analysis"):
        _emit(
            "读取视频与准备抽帧",
            f"正在按 {settings.video_limits.analysis_fps:.0f} fps 抽取分析帧...",
            0.05,
        )

        def _on_extract(done: int, total: int) -> None:
            frac = done / max(1, total)
            _emit(
                "抽取候选帧",
                (
                    f"已抽取 {done} / 约 {total} 帧"
                    f"（等比缩放至长边 ≤ {settings.video_limits.analysis_max_side}px）"
                ),
                0.05 + 0.18 * min(1.0, frac),
            )

        frames = extract_analysis_frames(
            video,
            fps=settings.video_limits.analysis_fps,
            max_side=settings.video_limits.analysis_max_side,
            cancel_token=cancel_token,
            progress_cb=_on_extract,
        )

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        def _on_model_status(msg: str, frac: float) -> None:
            _emit("准备本地视觉模型", msg, 0.23 + 0.12 * min(1.0, frac))

        def _on_vision_progress(done: int, total: int, msg: str) -> None:
            frac = done / max(1, total)
            is_face_stage = "人脸" in msg
            if not is_face_stage:
                _emit("分析人物姿态（CUDA GPU）", msg, 0.35 + 0.20 * frac)
            else:
                _emit("分析人脸关键点与朝向", msg, 0.55 + 0.27 * frac)

        analyses, timing = analyze_extracted_frames(
            frames,
            paths=paths,
            settings=settings,
            cancel_token=cancel_token,
            model_status_cb=_on_model_status,
            progress_cb=_on_vision_progress,
        )

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        _emit("计算清晰度与综合质量分", "正在评估人脸清晰度、曝光、构图并过滤低质量帧...", 0.85)
        scored = score_all_frames(frames, analyses, settings)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        _emit("去重与多角度多样性选帧", "正在聚类去重并按配置权重筛选最佳画面...", 0.91)
        selection = select_keyframes(scored, target_count=target_count, settings=settings)

        _emit("生成预览缩略图", "正在准备候选帧确认页（仅内存缓存，不写入临时图片）...", 0.96)
        frames_by_index = {f.index: f for f in frames}
        thumb_cache: dict[int, bytes] = {}
        selected_previews, backup_previews = _build_previews(
            selection, frames_by_index, thumb_cache
        )

        total_elapsed = round(time.perf_counter() - started_at, 2)
        _emit("分析完成", f"共分析 {len(frames)} 帧，耗时 {total_elapsed:.1f} 秒。", 1.0)
        logger.info(
            "Pipeline completed for %s in %.2fs | success=%s selected=%d backups=%d",
            video.file_name,
            total_elapsed,
            selection.success,
            len(selected_previews),
            len(backup_previews),
        )

        return AnalysisPipelineResult(
            video=video,
            output_dir=output_dir,
            target_count=target_count,
            selection=selection,
            timing=timing,
            total_elapsed_seconds=total_elapsed,
            selected_previews=selected_previews,
            backup_previews=backup_previews,
            extracted_frames=frames,
            frame_analyses=analyses,
            thumbnail_cache=thumb_cache,
        )
