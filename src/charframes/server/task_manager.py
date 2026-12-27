"""Thread-safe task manager with download pool, single-GPU analysis queue, and Google Drive sync."""

from __future__ import annotations

import gc
import json
import logging
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from charframes.config import AppPaths, AppSettings, load_settings
from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.core.pipeline import PipelineProgress, run_analysis_pipeline
from charframes.export import (
    ExportFrameSpec,
    GoogleDriveSyncStatus,
    export_selected_frames,
    sanitize_filename_part,
    sync_files_to_gdrive,
)
from charframes.server.models import (
    FrameItemSummary,
    GDriveSyncSummary,
    LanTaskRecord,
    TaskPhase,
    VideoInfoSummary,
)
from charframes.server.platform_fetcher import (
    PlatformFetchError,
    PlatformVideoFetcher,
    detect_platform_and_url,
)
from charframes.video import probe_video, validate_video

logger = logging.getLogger("charframes.server.task_manager")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class LanTaskManager:
    """Coordinates mobile downloads, serial GPU analysis, ZIP packaging, and Google Drive sync."""

    def __init__(
        self,
        workspace_dir: Path,
        paths: AppPaths,
        fetcher: PlatformVideoFetcher,
        settings_override: AppSettings | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_file = self.workspace_dir / "tasks.json"
        self.paths = paths
        self.fetcher = fetcher
        self._settings_override = settings_override

        self._lock = threading.RLock()
        self._tasks: dict[str, LanTaskRecord] = {}
        self._tokens: dict[str, CancellationToken] = {}

        self._download_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lan-dl")
        self._analysis_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lan-gpu")

        self._load_tasks()

    def _current_settings(self) -> AppSettings:
        if self._settings_override is not None:
            return self._settings_override
        return load_settings(self.paths.settings_file)

    def _load_tasks(self) -> None:
        if not self.tasks_file.exists():
            return
        try:
            raw = json.loads(self.tasks_file.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for item in raw:
                if not isinstance(item, dict):
                    continue
                rec = LanTaskRecord.from_dict(item)
                # Mark interrupted active tasks from prior server shutdown cleanly
                if rec.phase == TaskPhase.DOWNLOADING.value:
                    rec.phase = TaskPhase.DOWNLOAD_FAILED.value
                    rec.stage_text = "服务重启导致下载中断"
                    rec.error_message = "上次服务重启时下载未完成，请重新提交链接。"
                elif rec.phase in (TaskPhase.ANALYZING.value, TaskPhase.ANALYZING_QUEUED.value):
                    rec.phase = TaskPhase.DOWNLOADED.value
                    rec.stage_text = "服务重启，视频已就绪（可重新点击分析）"
                    rec.progress = 0.0
                self._tasks[rec.task_id] = rec
        except Exception as exc:
            logger.warning("Failed to load tasks.json: %s", exc)

    def _save_tasks(self) -> None:
        with self._lock:
            ordered = sorted(
                self._tasks.values(),
                key=lambda t: t.created_at,
                reverse=True,
            )[:50]
            tmp = self.tasks_file.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps([t.to_dict() for t in ordered], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self.tasks_file)

    def _update_task(self, task_id: str, **fields) -> LanTaskRecord | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            for k, v in fields.items():
                setattr(rec, k, v)
            rec.updated_at = _now_iso()
            self._save_tasks()
            return rec

    def list_tasks(self) -> list[dict]:
        with self._lock:
            ordered = sorted(
                self._tasks.values(),
                key=lambda t: t.created_at,
                reverse=True,
            )
            return [t.to_public_dict() for t in ordered[:30]]

    def get_task(self, task_id: str) -> LanTaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def create_download_task(self, raw_text: str) -> LanTaskRecord:
        platform, url = detect_platform_and_url(raw_text)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
        task_dir = self.workspace_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        now = _now_iso()
        settings = self._current_settings()
        rec = LanTaskRecord(
            task_id=task_id,
            platform=platform,
            source_input=raw_text.strip(),
            source_url=url,
            phase=TaskPhase.DOWNLOADING.value,
            stage_text="正在调用本地下载工具...",
            progress=0.02,
            created_at=now,
            updated_at=now,
            task_dir=str(task_dir),
            target_count=settings.output_rules.default_count,
        )
        token = CancellationToken()

        with self._lock:
            self._tasks[task_id] = rec
            self._tokens[task_id] = token
            self._save_tasks()

        self._download_pool.submit(self._run_download, task_id, token)
        return rec

    def _build_gdrive_folder_name(self, rec: LanTaskRecord, video_stem: str) -> str:
        safe_stem = sanitize_filename_part(video_stem)[:50]
        parts = rec.task_id.split("_")
        suffix = (
            "_".join(parts[:2])
            if len(parts) >= 2
            else datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        return f"{safe_stem}_{suffix}"

    def _run_download(self, task_id: str, token: CancellationToken) -> None:
        rec = self.get_task(task_id)
        if rec is None:
            return
        task_dir = Path(rec.task_dir)

        def _on_dl_progress(stage: str, frac: float) -> None:
            if not token.is_cancelled:
                self._update_task(
                    task_id,
                    stage_text=stage,
                    progress=round(max(0.0, min(0.95, frac)), 3),
                )

        try:
            fetched = self.fetcher.fetch(
                raw_text=rec.source_input,
                task_dir=task_dir,
                cancel_token=token,
                progress_cb=_on_dl_progress,
            )

            token.raise_if_cancelled()

            self._update_task(
                task_id,
                title=fetched.title,
                source_video_path=str(fetched.file_path),
                stage_text="下载完成，正在读取视频信息...",
                progress=0.96,
            )

            settings = self._current_settings()
            meta = probe_video(fetched.file_path)
            validation = validate_video(fetched.file_path, settings)
            block_reason = "；".join(issue.message for issue in validation.errors)

            video_info = VideoInfoSummary(
                file_name=meta.file_name,
                file_size_mb=round(meta.file_size_mb, 2),
                duration_seconds=round(meta.duration_seconds, 2),
                display_width=meta.display_width,
                display_height=meta.display_height,
                fps=round(meta.fps, 2),
                codec_name=meta.codec_name,
                orientation=meta.orientation.value,
                orientation_zh=meta.orientation.label_zh,
                can_analyze=validation.is_valid,
                analyze_block_reason=block_reason,
            )

            # Immediately sync source video to Google Drive (independent of analysis)
            self._update_task(
                task_id,
                video_info=video_info,
                stage_text="正在同步源视频到 Google Drive...",
                progress=0.98,
            )
            folder_name = self._build_gdrive_folder_name(rec, fetched.file_path.stem)
            sync_res = sync_files_to_gdrive(
                [fetched.file_path],
                folder_name=folder_name,
                sync_settings=settings.gdrive_sync,
            )
            gd_summary = GDriveSyncSummary(
                status=sync_res.status.value,
                target_dir=str(sync_res.target_dir) if sync_res.target_dir else None,
                copied_files=sync_res.copied_files,
                message=(
                    f"源视频已同步至 Google Drive：{sync_res.target_dir}"
                    if sync_res.status == GoogleDriveSyncStatus.SUCCESS
                    else (
                        sync_res.error_message
                        if sync_res.status == GoogleDriveSyncStatus.FAILED
                        else "未启用 Google Drive 同步"
                    )
                ),
                source_synced=(sync_res.status == GoogleDriveSyncStatus.SUCCESS),
                analysis_synced=False,
            )

            self._update_task(
                task_id,
                phase=TaskPhase.DOWNLOADED.value,
                stage_text="视频已下载就绪，可下载到手机或发起人物关键帧分析。",
                progress=1.0,
                error_message="",
                video_info=video_info,
                gdrive_sync=gd_summary,
            )
        except TaskCancelledError:
            self._update_task(
                task_id,
                phase=TaskPhase.CANCELLED.value,
                stage_text="已取消下载。",
                error_message="",
            )
        except (PlatformFetchError, Exception) as exc:
            logger.exception("LAN download task %s failed", task_id)
            self._update_task(
                task_id,
                phase=TaskPhase.DOWNLOAD_FAILED.value,
                stage_text="下载失败",
                error_message=str(exc),
            )

    def start_analysis(self, task_id: str, target_count: int | None = None) -> LanTaskRecord:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                raise KeyError("未找到指定任务。")
            if not rec.source_video_path or not Path(rec.source_video_path).is_file():
                raise ValueError("源视频尚未下载完成，无法开始分析。")
            if rec.phase in (TaskPhase.ANALYZING_QUEUED.value, TaskPhase.ANALYZING.value):
                return rec
            if rec.video_info and not rec.video_info.can_analyze:
                raise ValueError(rec.video_info.analyze_block_reason or "该视频不符合分析限制。")

            settings = self._current_settings()
            count = (
                target_count
                if target_count is not None
                else settings.output_rules.default_count
            )
            count = max(
                settings.output_rules.min_count,
                min(settings.output_rules.max_count, int(count)),
            )

            token = CancellationToken()
            self._tokens[task_id] = token
            rec.target_count = count
            rec.phase = TaskPhase.ANALYZING_QUEUED.value
            rec.stage_text = "已加入 GPU 分析队列，等待执行..."
            rec.progress = 0.0
            rec.error_message = ""
            rec.notices = []
            rec.updated_at = _now_iso()
            self._save_tasks()

        self._analysis_pool.submit(self._run_analysis, task_id, token)
        return rec

    def _run_analysis(self, task_id: str, token: CancellationToken) -> None:
        rec = self.get_task(task_id)
        if rec is None:
            return
        task_dir = Path(rec.task_dir)
        source_path = Path(rec.source_video_path)
        settings = self._current_settings()

        try:
            token.raise_if_cancelled()

            if not torch.cuda.is_available():
                raise RuntimeError("PC 未检测到可用 CUDA GPU，当前版本不支持纯 CPU 回退。")

            self._update_task(
                task_id,
                phase=TaskPhase.ANALYZING.value,
                stage_text="正在校验并开始提取人物关键帧...",
                progress=0.03,
            )

            validation = validate_video(source_path, settings)
            if not validation.is_valid or validation.metadata is None:
                reasons = "；".join(i.message for i in validation.errors)
                raise ValueError(f"视频不符合分析要求：{reasons}")

            meta = validation.metadata

            def _on_progress(p: PipelineProgress) -> None:
                if not token.is_cancelled:
                    self._update_task(
                        task_id,
                        stage_text=f"{p.stage_title}：{p.detail}",
                        progress=round(0.05 + 0.80 * p.progress, 3),
                    )

            analysis = run_analysis_pipeline(
                video=meta,
                output_dir=task_dir / "output",
                target_count=rec.target_count,
                paths=self.paths,
                settings=settings,
                cancel_token=token,
                progress_cb=_on_progress,
            )

            if not analysis.selection.success:
                self._update_task(
                    task_id,
                    phase=TaskPhase.ANALYSIS_FAILED.value,
                    stage_text="分析未产出合格关键帧",
                    error_message=analysis.selection.failure_message,
                    progress=1.0,
                )
                return

            self._update_task(
                task_id,
                stage_text="正在导出原分辨率 PNG 与 metadata.json...",
                progress=0.88,
            )

            selected_cands = analysis.selection.selected
            specs = [
                ExportFrameSpec(
                    timestamp_seconds=c.timestamp_seconds,
                    face_angle=c.face_angle.value,
                    shot_type=c.shot_type.value,
                    quality_score=c.quality.total_score,
                )
                for c in selected_cands
            ]

            export_res = export_selected_frames(
                video_meta=meta,
                specs=specs,
                output_root_dir=task_dir / "output",
                export_metadata_json=settings.output_rules.export_metadata_json,
                cancel_token=token,
                gdrive_sync_settings=None,  # Managed below so source & results share one folder
            )

            # Generate lightweight mobile preview thumbnails in task_dir/thumbs
            thumbs_dir = task_dir / "thumbs"
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            frame_summaries: list[FrameItemSummary] = []
            for png_path, cand in zip(export_res.exported_files, selected_cands):
                try:
                    with Image.open(png_path) as im:
                        im.thumbnail((480, 480), Image.Resampling.LANCZOS)
                        im.convert("RGB").save(
                            thumbs_dir / f"{png_path.stem}.jpg",
                            format="JPEG",
                            quality=84,
                        )
                except Exception as exc:
                    logger.debug("Thumbnail generation failed for %s: %s", png_path.name, exc)

                frame_summaries.append(
                    FrameItemSummary(
                        file_name=png_path.name,
                        timestamp_seconds=round(cand.timestamp_seconds, 3),
                        face_angle=cand.face_angle.value,
                        face_angle_zh=cand.face_angle.label_zh,
                        shot_type=cand.shot_type.value,
                        shot_type_zh=cand.shot_type.label_zh,
                        quality_score=round(cand.quality.total_score, 4),
                        face_unoccluded=round(cand.quality.face_unoccluded, 4),
                        face_sharpness=round(cand.quality.face_sharpness, 4),
                        penalty=round(cand.quality.penalty, 4),
                    )
                )

            # Sync analysis outputs into the SAME Google Drive folder (single attempt, non-fatal)
            self._update_task(
                task_id,
                stage_text="正在同步分析结果到 Google Drive...",
                progress=0.95,
            )
            cur = self.get_task(task_id)
            prev_gd = cur.gdrive_sync if cur else GDriveSyncSummary()
            existing_dir = Path(prev_gd.target_dir) if prev_gd.target_dir else None

            files_to_sync = list(export_res.exported_files)
            if export_res.metadata_path and export_res.metadata_path.exists():
                files_to_sync.append(export_res.metadata_path)
            if not prev_gd.source_synced and source_path.is_file():
                files_to_sync.insert(0, source_path)

            folder_name = self._build_gdrive_folder_name(rec, source_path.stem)
            sync_res = sync_files_to_gdrive(
                files_to_sync,
                folder_name=folder_name,
                sync_settings=settings.gdrive_sync,
                existing_target_dir=existing_dir,
            )

            if sync_res.status == GoogleDriveSyncStatus.SUCCESS:
                synced_dir = (
                    str(sync_res.target_dir) if sync_res.target_dir else prev_gd.target_dir
                )
                prev_count = prev_gd.copied_files if existing_dir else 0
                gd_summary = GDriveSyncSummary(
                    status="success",
                    target_dir=synced_dir,
                    copied_files=prev_count + sync_res.copied_files,
                    message=f"源视频与分析结果均已同步至 Google Drive：{sync_res.target_dir}",
                    source_synced=True,
                    analysis_synced=True,
                )
            elif sync_res.status == GoogleDriveSyncStatus.FAILED:
                gd_summary = GDriveSyncSummary(
                    status="failed",
                    target_dir=prev_gd.target_dir,
                    copied_files=prev_gd.copied_files,
                    message=sync_res.error_message,
                    source_synced=prev_gd.source_synced,
                    analysis_synced=False,
                )
            else:
                gd_summary = GDriveSyncSummary(
                    status="disabled",
                    message="未启用 Google Drive 同步",
                )

            self._update_task(
                task_id,
                phase=TaskPhase.COMPLETED.value,
                stage_text=(
                    f"分析完成，已导出 {len(frame_summaries)} 张原分辨率 PNG"
                    f"（耗时 {analysis.total_elapsed_seconds:.1f}s）。"
                ),
                progress=1.0,
                export_dir=str(export_res.output_dir),
                zip_path="",
                frames=frame_summaries,
                notices=list(analysis.selection.notices),
                gdrive_sync=gd_summary,
            )
        except TaskCancelledError:
            self._update_task(
                task_id,
                phase=TaskPhase.DOWNLOADED.value,
                stage_text="已取消分析（原视频保留，可重新发起分析）。",
                progress=0.0,
            )
        except Exception as exc:
            logger.exception("LAN analysis task %s failed", task_id)
            self._update_task(
                task_id,
                phase=TaskPhase.ANALYSIS_FAILED.value,
                stage_text="分析失败",
                error_message=str(exc),
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            token = self._tokens.get(task_id)
            if token is None:
                return False
            token.cancel()
            return True

    def resolve_source_video(self, task_id: str) -> Path:
        rec = self.get_task(task_id)
        if rec is None or not rec.source_video_path:
            raise FileNotFoundError("未找到该任务的源视频。")
        path = Path(rec.source_video_path).resolve()
        task_root = Path(rec.task_dir).resolve()
        if task_root not in path.parents or not path.is_file():
            raise FileNotFoundError("源视频文件不存在。")
        return path

    def resolve_frame_file(self, task_id: str, filename: str, thumb: bool = False) -> Path:
        if "/" in filename or "\\" in filename or ".." in filename or not filename:
            raise ValueError("非法文件名。")
        rec = self.get_task(task_id)
        if rec is None or not rec.export_dir:
            raise FileNotFoundError("该任务尚未产出分析结果。")

        export_root = Path(rec.export_dir).resolve()
        target = (export_root / filename).resolve()
        if export_root not in target.parents or not target.is_file():
            raise FileNotFoundError("未找到指定图片文件。")

        if thumb:
            thumb_candidate = (Path(rec.task_dir).resolve() / "thumbs" / f"{target.stem}.jpg")
            if thumb_candidate.is_file():
                return thumb_candidate
        return target

    def get_or_build_zip(self, task_id: str) -> Path:
        rec = self.get_task(task_id)
        if rec is None or not rec.export_dir:
            raise FileNotFoundError("该任务尚未产出分析结果。")
        export_root = Path(rec.export_dir).resolve()
        if not export_root.is_dir():
            raise FileNotFoundError("导出目录不存在。")

        if rec.zip_path and Path(rec.zip_path).is_file():
            return Path(rec.zip_path)

        safe_name = sanitize_filename_part(rec.title or rec.task_id)[:40]
        zip_path = Path(rec.task_dir).resolve() / f"{safe_name}_keyframes.zip"
        tmp_zip = zip_path.with_suffix(".zip.tmp")

        # ZIP_STORED avoids wasting CPU re-compressing already-compressed PNGs
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
            for item in sorted(export_root.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)

        tmp_zip.replace(zip_path)
        self._update_task(task_id, zip_path=str(zip_path))
        return zip_path

    def shutdown(self) -> None:
        self._download_pool.shutdown(wait=False, cancel_futures=True)
        self._analysis_pool.shutdown(wait=False, cancel_futures=True)
        self.fetcher.douk.shutdown()
