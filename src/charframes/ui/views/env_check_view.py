"""Stage 0 Environment Check View (Flet 1.x)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import flet as ft

from charframes.config.paths import AppPaths
from charframes.config.settings import AppSettings
from charframes.core.env_check import (
    CheckItem,
    CheckStatus,
    EnvironmentReport,
    run_environment_checks,
)

logger = logging.getLogger("charframes.ui.env_check")


def _status_style(status: CheckStatus) -> tuple[ft.IconData, str, str]:
    if status == CheckStatus.OK:
        return ft.Icons.CHECK_CIRCLE, ft.Colors.GREEN_600, "正常"
    if status == CheckStatus.WARNING:
        return ft.Icons.WARNING_AMBER_ROUNDED, ft.Colors.AMBER_700, "提示"
    return ft.Icons.ERROR_ROUNDED, ft.Colors.RED_600, "异常"


def _open_folder(path: Path) -> None:
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Failed to open folder %s: %s", path, exc)


def _build_check_card(item: CheckItem) -> ft.Container:
    icon, color, badge_text = _status_style(item.status)
    return ft.Container(
        padding=ft.Padding.symmetric(horizontal=16, vertical=12),
        border_radius=10,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
        content=ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Row(
                    spacing=12,
                    expand=True,
                    controls=[
                        ft.Icon(icon, color=color, size=24),
                        ft.Column(
                            spacing=2,
                            expand=True,
                            controls=[
                                ft.Row(
                                    spacing=8,
                                    controls=[
                                        ft.Text(
                                            item.name,
                                            weight=ft.FontWeight.W_600,
                                            size=14,
                                        ),
                                        ft.Text(
                                            item.summary,
                                            size=13,
                                            color=ft.Colors.ON_SURFACE_VARIANT,
                                        ),
                                    ],
                                ),
                                ft.Text(
                                    item.detail,
                                    size=12,
                                    color=ft.Colors.ON_SURFACE_VARIANT,
                                    selectable=True,
                                )
                                if item.detail
                                else ft.Container(),
                            ],
                        ),
                    ],
                ),
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                    border_radius=999,
                    bgcolor=ft.Colors.with_opacity(0.12, color),
                    content=ft.Text(
                        badge_text,
                        size=12,
                        weight=ft.FontWeight.W_600,
                        color=color,
                    ),
                ),
            ],
        ),
    )


def build_env_check_view(
    page: ft.Page,
    paths: AppPaths,
    settings: AppSettings,
) -> ft.Control:
    """Build the Stage 0 runtime & GPU/CUDA environment check page."""
    banner_container = ft.Container()
    checks_column = ft.Column(spacing=10)

    def render_report(report: EnvironmentReport) -> None:
        if report.is_ready_for_analysis:
            banner_color = ft.Colors.GREEN_700
            banner_bg = ft.Colors.with_opacity(0.10, ft.Colors.GREEN_600)
            banner_icon = ft.Icons.VERIFIED_ROUNDED
            banner_title = "环境就绪：已检测到支持 CUDA 的 NVIDIA 显卡"
            banner_desc = (
                f"GPU: {report.gpu_name} ({report.gpu_vram_gb:.1f} GB VRAM) · "
                f"质量策略: 平衡（MVP 默认）· 全程本地离线运行，不上传任何视频或人脸数据。"
            )
        else:
            banner_color = ft.Colors.RED_700
            banner_bg = ft.Colors.with_opacity(0.10, ft.Colors.RED_600)
            banner_icon = (
                ft.Icons.G_PP_MAYBE_ROUNDED
                if hasattr(ft.Icons, "G_PP_MAYBE_ROUNDED")
                else ft.Icons.ERROR_OUTLINE
            )
            banner_title = "环境未满足运行要求"
            banner_desc = (
                "请检查下方标记为“异常”的项目。当前版本要求可用的 NVIDIA CUDA GPU，"
                "不会回退到慢速 CPU 推理。"
            )

        banner_container.padding = ft.Padding.all(16)
        banner_container.border_radius = 12
        banner_container.bgcolor = banner_bg
        banner_container.border = ft.Border.all(1, ft.Colors.with_opacity(0.35, banner_color))
        banner_container.content = ft.Row(
            spacing=14,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Icon(banner_icon, color=banner_color, size=32),
                ft.Column(
                    spacing=4,
                    expand=True,
                    controls=[
                        ft.Text(
                            banner_title,
                            size=16,
                            weight=ft.FontWeight.BOLD,
                            color=banner_color,
                        ),
                        ft.Text(banner_desc, size=13),
                    ],
                ),
            ],
        )

        checks_column.controls = [_build_check_card(item) for item in report.items]

    def on_recheck(_: ft.ControlEvent | None = None) -> None:
        logger.info("Running local environment check...")
        report = run_environment_checks(paths)
        logger.info(
            "Environment check complete: cuda=%s gpu=%s ready=%s",
            report.cuda_available,
            report.gpu_name,
            report.is_ready_for_analysis,
        )
        render_report(report)
        page.update()

    # Initial synchronous check
    initial_report = run_environment_checks(paths)
    render_report(initial_report)

    paths_card = ft.Container(
        padding=ft.Padding.all(16),
        border_radius=10,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
        content=ft.Column(
            spacing=8,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Text("本地目录与配置", size=14, weight=ft.FontWeight.W_600),
                        ft.OutlinedButton(
                            content="打开数据目录",
                            icon=ft.Icons.FOLDER_OPEN,
                            on_click=lambda _: _open_folder(paths.base_dir),
                        ),
                    ],
                ),
                ft.Text(f"配置目录：{paths.config_dir}", size=12, selectable=True),
                ft.Text(f"模型目录：{paths.models_dir}", size=12, selectable=True),
                ft.Text(f"日志目录：{paths.logs_dir}", size=12, selectable=True),
                ft.Text(f"临时目录：{paths.temp_root_dir}", size=12, selectable=True),
                ft.Text(
                    f"视频限制：≤ {int(settings.video_limits.max_duration_seconds)} 秒 / "
                    f"≤ {int(settings.video_limits.max_file_size_mb)} MB · "
                    f"默认输出：{settings.output_rules.default_count} 张原分辨率 PNG"
                    " + metadata.json",
                    size=12,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
            ],
        ),
    )

    return ft.Column(
        expand=True,
        scroll=ft.ScrollMode.AUTO,
        spacing=16,
        controls=[
            ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Column(
                        spacing=2,
                        controls=[
                            ft.Text("运行环境检查", size=22, weight=ft.FontWeight.BOLD),
                            ft.Text(
                                "阶段 0：校验本地 GPU / CUDA、依赖库与离线数据目录",
                                size=13,
                                color=ft.Colors.ON_SURFACE_VARIANT,
                            ),
                        ],
                    ),
                    ft.FilledButton(
                        content="重新检测",
                        icon=ft.Icons.REFRESH,
                        on_click=on_recheck,
                    ),
                ],
            ),
            banner_container,
            checks_column,
            paths_card,
        ],
    )
