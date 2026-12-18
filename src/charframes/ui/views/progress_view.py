"""Page 2: Background Analysis Progress & Cancellation View (Stage 6)."""

from __future__ import annotations

import asyncio
import logging
from typing import Callable

import flet as ft

from charframes.config.paths import AppPaths
from charframes.config.settings import AppSettings
from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.core.pipeline import (
    AnalysisPipelineResult,
    PipelineProgress,
    run_analysis_pipeline,
)
from charframes.ui.views.import_view import ImportJobConfig

logger = logging.getLogger("charframes.ui.progress_view")


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "正在估算剩余时间..."
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"预计剩余约 {sec} 秒"
    mins, rem = divmod(sec, 60)
    return f"预计剩余约 {mins} 分 {rem} 秒"


def build_progress_view(
    page: ft.Page,
    job: ImportJobConfig,
    paths: AppPaths,
    settings: AppSettings,
    on_complete: Callable[[AnalysisPipelineResult], None],
    on_cancelled: Callable[[str], None],
    on_back_to_import: Callable[[], None],
) -> tuple[ft.Control, CancellationToken]:
    """Build Page 2 and immediately schedule the local analysis pipeline in the background."""
    cancel_token = CancellationToken()

    stage_text = ft.Text("正在准备任务...", size=18, weight=ft.FontWeight.W_600)
    detail_text = ft.Text(
        (
            f"视频：{job.video.file_name}"
            f"（{job.video.resolution_label} · {job.video.duration_seconds:.1f} 秒）"
        ),
        size=13,
        color=ft.Colors.ON_SURFACE_VARIANT,
    )
    progress_bar = ft.ProgressBar(value=0.0, bar_height=10, border_radius=5)
    percent_text = ft.Text("0%", size=13, weight=ft.FontWeight.W_600)
    eta_text = ft.Text("正在估算剩余时间...", size=13, color=ft.Colors.ON_SURFACE_VARIANT)

    cancel_button = ft.OutlinedButton(
        content="取消分析",
        icon=ft.Icons.CANCEL_OUTLINED,
    )
    retry_button = ft.FilledButton(
        content="重试",
        icon=ft.Icons.REFRESH,
        visible=False,
    )
    back_button = ft.OutlinedButton(
        content="返回导入页",
        icon=ft.Icons.ARROW_BACK,
        visible=False,
        on_click=lambda _: on_back_to_import(),
    )

    error_box = ft.Container(visible=False)

    def show_error(title: str, message: str, allow_retry: bool = True) -> None:
        progress_bar.visible = False
        cancel_button.visible = False
        retry_button.visible = allow_retry
        back_button.visible = True
        stage_text.value = title
        detail_text.value = f"视频：{job.video.file_name}"
        eta_text.value = ""
        percent_text.value = ""

        error_box.visible = True
        error_box.padding = ft.Padding.all(16)
        error_box.border_radius = 10
        error_box.bgcolor = ft.Colors.with_opacity(0.09, ft.Colors.RED_600)
        error_box.border = ft.Border.all(1, ft.Colors.with_opacity(0.35, ft.Colors.RED_700))
        error_box.content = ft.Row(
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.START,
            controls=[
                ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, color=ft.Colors.RED_700, size=28),
                ft.Column(
                    spacing=6,
                    expand=True,
                    controls=[
                        ft.Text(title, size=15, weight=ft.FontWeight.BOLD, color=ft.Colors.RED_700),
                        ft.Text(message, size=13),
                    ],
                ),
            ],
        )
        page.update()

    def on_cancel_click(_: ft.ControlEvent) -> None:
        if cancel_token.is_cancelled:
            return
        cancel_token.cancel()
        cancel_button.disabled = True
        cancel_button.content = "正在取消并清理..."
        detail_text.value = "正在安全终止当前步骤并清理临时目录..."
        page.update()

    cancel_button.on_click = on_cancel_click

    async def _run_task() -> None:
        loop = asyncio.get_running_loop()

        def _apply_progress(p: PipelineProgress) -> None:
            if cancel_token.is_cancelled:
                return
            stage_text.value = p.stage_title
            detail_text.value = p.detail
            progress_bar.value = p.progress
            percent_text.value = f"{int(round(p.progress * 100))}%"
            eta_text.value = _format_eta(p.eta_seconds)
            page.update()

        def _thread_progress_cb(p: PipelineProgress) -> None:
            loop.call_soon_threadsafe(_apply_progress, p)

        try:
            result = await asyncio.to_thread(
                run_analysis_pipeline,
                job.video,
                job.output_dir,
                job.output_count,
                paths,
                settings,
                cancel_token,
                _thread_progress_cb,
            )
        except TaskCancelledError:
            logger.info("Analysis cancelled by user.")
            on_cancelled("已取消分析，任务临时文件已自动清理。")
            return
        except Exception as exc:
            logger.exception("Analysis failed for %s", job.video.file_name)
            msg = str(exc)
            if "httpx" in type(exc).__module__ or "Connect" in type(exc).__name__:
                msg = (
                    f"首次下载本地视觉模型失败（不会上传任何视频数据）：{exc}\n"
                    "请检查本机网络连接后点击“重试”。"
                )
            show_error("分析未能完成", msg, allow_retry=True)
            return

        if not result.selection.success:
            extra = (
                f"\n\n统计：共抽样分析 {result.selection.total_frames_analyzed} 帧，"
                f"通过基础筛选 {result.selection.qualified_count} 帧，"
                f"去重后剩余 {result.selection.unique_cluster_count} 帧。"
            )
            show_error(
                "视频质量不足",
                result.selection.failure_message + extra,
                allow_retry=False,
            )
            return

        on_complete(result)

    def start_background_run() -> None:
        if hasattr(page, "run_task"):
            page.run_task(_run_task)

    def on_retry_click(_: ft.ControlEvent) -> None:
        nonlocal cancel_token
        cancel_token = CancellationToken()
        error_box.visible = False
        progress_bar.visible = True
        progress_bar.value = 0.0
        percent_text.value = "0%"
        eta_text.value = "正在估算剩余时间..."
        cancel_button.visible = True
        cancel_button.disabled = False
        cancel_button.content = "取消分析"
        retry_button.visible = False
        back_button.visible = False
        page.update()
        start_background_run()

    retry_button.on_click = on_retry_click

    card = ft.Container(
        padding=ft.Padding.all(24),
        border_radius=12,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
        content=ft.Column(
            spacing=16,
            controls=[
                ft.Row(
                    spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=28, color=ft.Colors.PRIMARY),
                        ft.Column(
                            spacing=2,
                            expand=True,
                            controls=[stage_text, detail_text],
                        ),
                    ],
                ),
                progress_bar,
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[percent_text, eta_text],
                ),
                error_box,
                ft.Row(
                    alignment=ft.MainAxisAlignment.END,
                    spacing=10,
                    controls=[back_button, retry_button, cancel_button],
                ),
            ],
        ),
    )

    view = ft.Column(
        expand=True,
        spacing=16,
        controls=[
            ft.Column(
                spacing=2,
                controls=[
                    ft.Text("正在分析视频", size=22, weight=ft.FontWeight.BOLD),
                    ft.Text(
                        "全程在本地 GPU 完成，不保存中间截图，不上传任何人物或视频数据",
                        size=13,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                    ),
                ],
            ),
            card,
        ],
    )

    start_background_run()
    return view, cancel_token
