"""Flet desktop application shell wiring Pages 1-4, Weight Tuning, and Environment Check."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import flet as ft

from charframes import APP_DISPLAY_NAME, __version__
from charframes.config import get_app_paths, load_settings
from charframes.core import CancellationToken, run_environment_checks, setup_logging
from charframes.core.pipeline import AnalysisPipelineResult, rescore_and_select
from charframes.export import ExportResult, cleanup_stale_temp_dirs
from charframes.ui.views import (
    ImportJobConfig,
    build_complete_view,
    build_env_check_view,
    build_import_view,
    build_progress_view,
    build_review_view,
    build_tuning_view,
)
from charframes.video import validate_video


def _empty_state(icon: ft.IconData, title: str, subtitle: str) -> ft.Control:
    return ft.Container(
        expand=True,
        alignment=ft.Alignment.CENTER,
        content=ft.Column(
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=10,
            controls=[
                ft.Icon(icon, size=48, color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Text(title, size=18, weight=ft.FontWeight.W_600),
                ft.Text(
                    subtitle,
                    size=13,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                    text_align=ft.TextAlign.CENTER,
                ),
            ],
        ),
    )


def run_app(
    page: ft.Page,
    initial_video_path: Path | None = None,
    auto_start: bool = False,
) -> None:
    """Main Flet entry point."""
    paths = get_app_paths()
    os.environ.setdefault("MPLCONFIGDIR", str(paths.temp_root_dir / "matplotlib"))
    setup_logging(paths.logs_dir)
    cleanup_stale_temp_dirs(paths.temp_root_dir)

    logger = logging.getLogger("charframes.ui.app")
    settings = load_settings(paths.settings_file)
    logger.info("Starting %s v%s (data_dir=%s)", APP_DISPLAY_NAME, __version__, paths.base_dir)

    env_report = run_environment_checks(paths)

    page.title = f"{APP_DISPLAY_NAME} v{__version__}"
    page.window.width = 1160
    page.window.height = 820
    page.window.min_width = 940
    page.window.min_height = 660
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.padding = 0

    content_area = ft.Container(expand=True, padding=ft.Padding.all(24))

    app_state: dict[str, object] = {
        "current_job": None,
        "last_analysis": None,
        "last_export": None,
        "active_cancel_token": None,
        "is_analyzing": False,
        "import_banner": "",
    }

    rail: ft.NavigationRail

    def show_import(notice: str = "", preload_video: Path | None = None) -> None:
        app_state["is_analyzing"] = False
        app_state["import_banner"] = notice
        rail.selected_index = 0
        rail.disabled = False
        import_view = build_import_view(
            page,
            settings,
            cuda_available=env_report.cuda_available,
            on_start_analysis=start_analysis,
            downloads_dir=paths.downloads_dir,
            settings_file=paths.settings_file,
            initial_video_path=preload_video,
        )
        if notice:
            content_area.content = ft.Column(
                expand=True,
                spacing=12,
                controls=[
                    ft.Container(
                        padding=ft.Padding.symmetric(horizontal=14, vertical=10),
                        border_radius=8,
                        bgcolor=ft.Colors.with_opacity(0.10, ft.Colors.BLUE_700),
                        content=ft.Text(notice, size=13, color=ft.Colors.BLUE_700),
                    ),
                    import_view,
                ],
            )
        else:
            content_area.content = import_view
        page.update()

    def show_review(analysis_result: AnalysisPipelineResult) -> None:
        app_state["is_analyzing"] = False
        app_state["last_analysis"] = analysis_result
        rail.selected_index = 1
        rail.disabled = False
        content_area.content = build_review_view(
            page,
            analysis_result,
            settings,
            on_exported=show_complete,
            on_reanalyze=reanalyze_current,
            on_back_to_import=lambda: show_import(),
            on_open_tuning=show_tuning,
        )
        page.update()

    def show_complete(export_result: ExportResult) -> None:
        app_state["is_analyzing"] = False
        app_state["last_export"] = export_result
        rail.selected_index = 1
        rail.disabled = False
        content_area.content = build_complete_view(
            export_result,
            on_reanalyze=reanalyze_current,
            on_import_new=lambda: show_import(),
        )
        page.update()

    def apply_tuning_and_rescore() -> str | None:
        last_analysis = app_state.get("last_analysis")
        if not isinstance(last_analysis, AnalysisPipelineResult):
            return "当前还没有已分析的视频，已保存配置；请先分析一段视频。"
        if not last_analysis.extracted_frames or not last_analysis.frame_analyses:
            return "当前缓存不可用，请点击“重新分析”。"

        new_res = rescore_and_select(last_analysis, settings)
        app_state["last_analysis"] = new_res
        if not new_res.selection.success:
            return (
                f"当前阈值/权重过严：{new_res.selection.failure_message}"
                " 请适当调低最低准入质量分或扣分项后再试。"
            )
        show_review(new_res)
        return None

    def show_tuning() -> None:
        rail.selected_index = 2
        last_analysis = app_state.get("last_analysis")
        has_cache = (
            isinstance(last_analysis, AnalysisPipelineResult)
            and bool(last_analysis.extracted_frames)
            and bool(last_analysis.frame_analyses)
        )
        content_area.content = build_tuning_view(
            page,
            paths,
            settings,
            has_cached_analysis=has_cache,
            on_apply_and_rescore=apply_tuning_and_rescore,
        )
        page.update()

    def start_analysis(job: ImportJobConfig) -> None:
        app_state["current_job"] = job
        app_state["is_analyzing"] = True
        rail.disabled = True
        progress_view, token = build_progress_view(
            page,
            job=job,
            paths=paths,
            settings=settings,
            on_complete=show_review,
            on_cancelled=lambda msg: show_import(notice=msg),
            on_back_to_import=lambda: show_import(),
        )
        app_state["active_cancel_token"] = token
        content_area.content = progress_view
        page.update()

    def reanalyze_current() -> None:
        job = app_state.get("current_job")
        if isinstance(job, ImportJobConfig):
            start_analysis(job)
        else:
            show_import()

    def show_env_check() -> None:
        rail.selected_index = 3
        content_area.content = build_env_check_view(page, paths, settings)
        page.update()

    def on_nav_change(e: ft.ControlEvent) -> None:
        if app_state["is_analyzing"]:
            return
        idx = e.control.selected_index
        if idx == 0:
            show_import()
        elif idx == 1:
            last_analysis = app_state.get("last_analysis")
            if (
                isinstance(last_analysis, AnalysisPipelineResult)
                and last_analysis.selection.success
            ):
                show_review(last_analysis)
            else:
                rail.selected_index = 1
                content_area.content = _empty_state(
                    ft.Icons.PHOTO_LIBRARY_OUTLINED,
                    "暂无待确认的候选帧",
                    "请先在“导入视频”页面选择一段短视频并点击“开始分析”。",
                )
                page.update()
        elif idx == 2:
            show_tuning()
        elif idx == 3:
            show_env_check()

    initial_index = 0 if env_report.is_ready_for_analysis else 3

    rail = ft.NavigationRail(
        selected_index=initial_index,
        label_type=ft.NavigationRailLabelType.ALL,
        min_width=92,
        min_extended_width=180,
        destinations=[
            ft.NavigationRailDestination(
                icon=ft.Icons.VIDEO_FILE_OUTLINED,
                selected_icon=ft.Icons.VIDEO_FILE,
                label="导入视频",
            ),
            ft.NavigationRailDestination(
                icon=ft.Icons.PHOTO_LIBRARY_OUTLINED,
                selected_icon=ft.Icons.PHOTO_LIBRARY,
                label="候选确认",
            ),
            ft.NavigationRailDestination(
                icon=ft.Icons.TUNE_OUTLINED,
                selected_icon=ft.Icons.TUNE_ROUNDED,
                label="权重调优",
            ),
            ft.NavigationRailDestination(
                icon=ft.Icons.MONITOR_HEART_OUTLINED,
                selected_icon=ft.Icons.MONITOR_HEART,
                label="环境检查",
            ),
        ],
        on_change=on_nav_change,
    )

    page.add(
        ft.Row(
            expand=True,
            spacing=0,
            controls=[
                rail,
                ft.VerticalDivider(width=1),
                content_area,
            ],
        )
    )

    # Ensure active task is cancelled if user closes the window mid-analysis
    def on_window_event(e: ft.WindowEvent) -> None:
        if getattr(e, "type", None) == ft.WindowEventType.CLOSE:
            token = app_state.get("active_cancel_token")
            if isinstance(token, CancellationToken):
                token.cancel()

    page.window.on_event = on_window_event

    if initial_video_path is not None and env_report.is_ready_for_analysis:
        validation = validate_video(initial_video_path, settings)
        if validation.is_valid and validation.metadata is not None and auto_start:
            logger.info("Auto-starting analysis for dropped video: %s", initial_video_path)
            start_analysis(
                ImportJobConfig(
                    video=validation.metadata,
                    output_count=settings.output_rules.default_count,
                    output_dir=validation.default_output_dir,
                    quality_preset=settings.quality_preset,
                )
            )
        else:
            show_import(preload_video=initial_video_path)
    elif initial_index == 0:
        show_import()
    else:
        show_env_check()
