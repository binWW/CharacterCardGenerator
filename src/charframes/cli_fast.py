"""Headless one-step fast export CLI invoked by FastStart.bat (no UI confirmation)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from charframes.config import AppPaths, AppSettings, get_app_paths, load_settings
from charframes.core import setup_logging
from charframes.core.pipeline import (
    AnalysisPipelineResult,
    PipelineProgress,
    run_analysis_pipeline,
)
from charframes.export import (
    ExportFrameSpec,
    ExportResult,
    GoogleDriveSyncStatus,
    cleanup_stale_temp_dirs,
    export_selected_frames,
)
from charframes.video import validate_video

logger = logging.getLogger("charframes.cli_fast")


@dataclass
class FastExportOutcome:
    """Outcome of a single headless fast-export run."""

    video_path: Path
    success: bool
    export_result: ExportResult | None = None
    analysis_result: AnalysisPipelineResult | None = None
    error_message: str = ""


def run_fast_export(
    video_path: Path,
    output_root_dir: Path,
    paths: AppPaths,
    settings: AppSettings,
    target_count: int | None = None,
    status_cb: Callable[[str], None] | None = None,
) -> FastExportOutcome:
    """Validate, analyze on CUDA, export native PNG + metadata.json, and sync Google Drive."""
    path = Path(video_path)

    def _say(msg: str) -> None:
        if status_cb is not None:
            status_cb(msg)

    if not torch.cuda.is_available():
        return FastExportOutcome(
            video_path=path,
            success=False,
            error_message=(
                "未检测到可用 CUDA GPU。当前版本要求 NVIDIA 独立显卡，不进入慢速 CPU 回退。"
            ),
        )

    _say(f"[1/4] 正在校验视频：{path.name}")
    validation = validate_video(path, settings)
    if not validation.is_valid or validation.metadata is None:
        reasons = "；".join(issue.message for issue in validation.errors)
        return FastExportOutcome(
            video_path=path,
            success=False,
            error_message=f"视频校验未通过：{reasons}",
        )

    meta = validation.metadata
    count = target_count if target_count is not None else settings.output_rules.default_count
    count = max(settings.output_rules.min_count, min(settings.output_rules.max_count, count))

    _say(
        f"[2/4] 正在分析：{meta.file_name}"
        f"（{meta.resolution_label} · {meta.duration_seconds:.1f}s · 目标 {count} 张）"
    )

    last_stage = {"title": ""}

    def _on_progress(p: PipelineProgress) -> None:
        if p.stage_title != last_stage["title"]:
            last_stage["title"] = p.stage_title
            _say(f"      {int(round(p.progress * 100)):3d}% | {p.stage_title} - {p.detail}")

    analysis = run_analysis_pipeline(
        video=meta,
        output_dir=output_root_dir,
        target_count=count,
        paths=paths,
        settings=settings,
        progress_cb=_on_progress,
    )

    if not analysis.selection.success:
        return FastExportOutcome(
            video_path=path,
            success=False,
            analysis_result=analysis,
            error_message=analysis.selection.failure_message,
        )

    for note in analysis.selection.notices:
        _say(f"      [提示] {note}")

    specs = [
        ExportFrameSpec(
            timestamp_seconds=c.timestamp_seconds,
            face_angle=c.face_angle.value,
            shot_type=c.shot_type.value,
            quality_score=c.quality.total_score,
        )
        for c in analysis.selection.selected
    ]

    _say(f"[3/4] 正在导出 {len(specs)} 张原分辨率 PNG 与 metadata.json -> {output_root_dir}")
    export_res = export_selected_frames(
        video_meta=meta,
        specs=specs,
        output_root_dir=output_root_dir,
        export_metadata_json=settings.output_rules.export_metadata_json,
        gdrive_sync_settings=settings.gdrive_sync,
    )

    _say(f"[4/4] 本地导出完成：{export_res.output_dir}")
    sync = export_res.gdrive_sync
    if sync is not None:
        if sync.status == GoogleDriveSyncStatus.SUCCESS:
            _say(f"      [Google Drive] 已同步复制 {sync.copied_files} 个文件 -> {sync.target_dir}")
        elif sync.status == GoogleDriveSyncStatus.FAILED:
            _say(
                "      [Google Drive 警告] 同步 Google Drive 失败（不影响本次本地导出结果）："
                f"{sync.error_message}"
            )
        else:
            _say("      [Google Drive] 当前配置未启用同步。")

    return FastExportOutcome(
        video_path=path,
        success=True,
        export_result=export_res,
        analysis_result=analysis,
    )


def parse_fast_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="charframes-fast",
        description="无确认一键自动提取人物关键帧并导出原分辨率 PNG（供 FastStart.bat 调用）",
    )
    parser.add_argument(
        "videos",
        nargs="+",
        help="一个或多个拖入的视频文件路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "CharacterFrames",
        help="导出根目录（默认：项目目录下的 CharacterFrames）",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="可选：覆盖默认输出张数（3 ~ 10）",
    )
    parser.add_argument(
        "--open-dir",
        action="store_true",
        help="导出成功后自动打开结果目录",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_fast_args(argv)
    paths = get_app_paths()
    os.environ.setdefault("MPLCONFIGDIR", str(paths.temp_root_dir / "matplotlib"))
    setup_logging(paths.logs_dir)
    cleanup_stale_temp_dirs(paths.temp_root_dir)
    settings = load_settings(paths.settings_file)

    output_root = Path(args.output_dir).resolve()
    any_failed = False
    last_export_dir: Path | None = None

    for idx, raw_video in enumerate(args.videos, start=1):
        if len(args.videos) > 1:
            print(f"\n========== 任务 {idx}/{len(args.videos)} ==========")
        try:
            outcome = run_fast_export(
                video_path=Path(raw_video),
                output_root_dir=output_root,
                paths=paths,
                settings=settings,
                target_count=args.count,
                status_cb=print,
            )
        except Exception as exc:
            logger.exception("Fast export crashed for %s", raw_video)
            print(f"[错误] 处理失败：{exc}")
            any_failed = True
            continue

        if outcome.success and outcome.export_result is not None:
            last_export_dir = outcome.export_result.output_dir
            print(
                f"[完成] 成功导出 {len(outcome.export_result.exported_files)} 张原分辨率 PNG"
                f"（耗时 {outcome.analysis_result.total_elapsed_seconds:.1f}s）"
                if outcome.analysis_result
                else "[完成] 导出成功"
            )
        else:
            print(f"[失败] {outcome.error_message}")
            any_failed = True

    if args.open_dir and last_export_dir is not None and last_export_dir.exists():
        try:
            os.startfile(str(last_export_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("Failed to open output folder %s: %s", last_export_dir, exc)

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
