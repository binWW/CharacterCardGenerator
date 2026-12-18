"""Page 1: Video Import (Local File + URL Download), Validation, and Export Settings View."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import flet as ft

from charframes.config.settings import AppSettings, save_settings
from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.video import (
    DownloadError,
    DownloadProgress,
    VideoMetadata,
    VideoValidationResult,
    download_video_from_url,
    validate_video,
)

logger = logging.getLogger("charframes.ui.import_view")


@dataclass
class ImportJobConfig:
    """Validated user selections passed from Page 1 into the analysis pipeline."""

    video: VideoMetadata
    output_count: int
    output_dir: Path
    quality_preset: str = "balanced"


def _meta_row(label: str, value: str) -> ft.Row:
    return ft.Row(
        spacing=12,
        controls=[
            ft.Text(
                label,
                size=13,
                color=ft.Colors.ON_SURFACE_VARIANT,
                width=88,
            ),
            ft.Text(
                value,
                size=13,
                weight=ft.FontWeight.W_500,
                selectable=True,
                expand=True,
            ),
        ],
    )


def build_import_view(
    page: ft.Page,
    settings: AppSettings,
    cuda_available: bool,
    on_start_analysis: Callable[[ImportJobConfig], None] | None = None,
    downloads_dir: Path | None = None,
    settings_file: Path | None = None,
    initial_video_path: Path | None = None,
) -> ft.Control:
    """Build Page 1: local file pick/drop, URL download, metadata/validation, and settings."""
    file_picker = ft.FilePicker()
    if hasattr(page, "services") and isinstance(page.services, list):
        page.services.append(file_picker)

    resolved_downloads_dir = downloads_dir or (Path.cwd() / "downloads")

    state: dict[str, object] = {
        "validation": None,
        "output_count": settings.output_rules.default_count,
        "custom_output_dir": None,
        "default_output_dir": Path.cwd() / settings.output_rules.default_subdir_name,
        "is_downloading": False,
        "download_token": None,
    }

    supported_exts = [ext.lstrip(".") for ext in settings.video_limits.supported_extensions]
    supported_hint = " / ".join(ext.upper() for ext in supported_exts)

    path_input = ft.TextField(
        label="本地视频路径（支持拖入或粘贴路径后回车）",
        hint_text=r"例如：D:\videos\sample.mp4",
        expand=True,
        dense=True,
    )

    url_input = ft.TextField(
        label="通过 URL 下载视频（支持 .mp4/.mov 等直链及主流短视频平台链接或分享文案）",
        hint_text="粘贴 https://... 链接后回车或点击下载",
        expand=True,
        dense=True,
    )
    download_btn = ft.FilledButton(
        content="下载并载入",
        icon=ft.Icons.CLOUD_DOWNLOAD_OUTLINED,
    )
    cancel_download_btn = ft.OutlinedButton(
        content="取消下载",
        icon=ft.Icons.CLOSE,
        visible=False,
    )
    download_progress_bar = ft.ProgressBar(visible=False, bar_height=6, border_radius=3)
    download_status_text = ft.Text("", size=12, visible=False)

    error_banner = ft.Container(visible=False)
    info_card = ft.Container(visible=False)
    status_notice = ft.Text("", size=13, color=ft.Colors.PRIMARY, visible=False)

    count_label = ft.Text(
        f"{settings.output_rules.default_count} 张",
        size=14,
        weight=ft.FontWeight.BOLD,
        color=ft.Colors.PRIMARY,
    )

    output_dir_text = ft.Text(
        str(state["default_output_dir"]),
        size=13,
        selectable=True,
        expand=True,
    )
    output_dir_hint = ft.Text(
        "默认使用源视频同级 CharacterFrames 目录",
        size=12,
        color=ft.Colors.ON_SURFACE_VARIANT,
    )

    gdrive_path_text = ft.Text(
        settings.gdrive_sync.drive_path,
        size=13,
        selectable=True,
        expand=True,
    )

    def _persist_settings() -> None:
        if settings_file is not None:
            try:
                save_settings(settings, settings_file)
            except Exception as exc:
                logger.warning("Failed to persist Google Drive sync settings: %s", exc)

    def on_gdrive_toggle(e: ft.ControlEvent) -> None:
        settings.gdrive_sync.enabled = bool(e.control.value)
        gdrive_path_row.opacity = 1.0 if settings.gdrive_sync.enabled else 0.5
        _persist_settings()
        page.update()

    async def on_pick_gdrive_dir(_: ft.ControlEvent) -> None:
        initial = settings.gdrive_sync.drive_path
        selected = await file_picker.get_directory_path(
            dialog_title="选择 Google Drive 共享盘目录",
            initial_directory=initial if Path(initial).exists() else None,
        )
        if selected:
            settings.gdrive_sync.drive_path = selected
            gdrive_path_text.value = selected
            _persist_settings()
            page.update()

    gdrive_switch = ft.Switch(
        label="导出后同步复制到 Google Drive",
        value=settings.gdrive_sync.enabled,
        on_change=on_gdrive_toggle,
    )
    gdrive_path_row = ft.Row(
        spacing=8,
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
        opacity=1.0 if settings.gdrive_sync.enabled else 0.5,
        controls=[
            ft.Container(
                expand=True,
                padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                border_radius=8,
                border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                content=gdrive_path_text,
            ),
            ft.OutlinedButton(
                content="选择路径",
                icon=ft.Icons.CLOUD_DONE_OUTLINED,
                on_click=on_pick_gdrive_dir,
            ),
        ],
    )

    start_button = ft.FilledButton(
        content="开始分析",
        icon=ft.Icons.PLAY_ARROW_ROUNDED,
        disabled=True,
    )

    def current_output_dir() -> Path:
        custom = state["custom_output_dir"]
        if isinstance(custom, Path):
            return custom
        return state["default_output_dir"]  # type: ignore[return-value]

    def refresh_output_dir_ui() -> None:
        output_dir_text.value = str(current_output_dir())
        if state["custom_output_dir"] is not None:
            output_dir_hint.value = "已使用自定义输出目录（每次导出自动新建唯一子目录）"
        else:
            output_dir_hint.value = "默认使用源视频同级 CharacterFrames 目录（自动新建子目录）"

    def refresh_start_button() -> None:
        validation = state["validation"]
        valid = isinstance(validation, VideoValidationResult) and validation.is_valid
        start_button.disabled = not (valid and cuda_available and not state["is_downloading"])

    def render_validation(result: VideoValidationResult) -> None:
        state["validation"] = result
        state["default_output_dir"] = result.default_output_dir
        refresh_output_dir_ui()
        status_notice.visible = False

        if result.errors:
            error_banner.visible = True
            error_banner.padding = ft.Padding.all(14)
            error_banner.border_radius = 10
            error_banner.bgcolor = ft.Colors.with_opacity(0.10, ft.Colors.RED_600)
            error_banner.border = ft.Border.all(
                1, ft.Colors.with_opacity(0.35, ft.Colors.RED_700)
            )
            error_banner.content = ft.Row(
                spacing=12,
                vertical_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Icon(ft.Icons.ERROR_ROUNDED, color=ft.Colors.RED_700, size=24),
                    ft.Column(
                        spacing=4,
                        expand=True,
                        controls=[
                            ft.Text(
                                "视频校验未通过",
                                size=14,
                                weight=ft.FontWeight.BOLD,
                                color=ft.Colors.RED_700,
                            ),
                            *[
                                ft.Text(f"• {issue.message}", size=13)
                                for issue in result.errors
                            ],
                        ],
                    ),
                ],
            )
        else:
            error_banner.visible = False

        if result.metadata is not None:
            meta = result.metadata
            fps_text = f"{meta.fps:.2f} fps" if meta.fps > 0 else "未知"
            info_card.visible = True
            info_card.padding = ft.Padding.all(16)
            info_card.border_radius = 10
            info_card.border = ft.Border.all(1, ft.Colors.OUTLINE_VARIANT)
            info_card.bgcolor = ft.Colors.SURFACE_CONTAINER_LOWEST
            info_card.content = ft.Column(
                spacing=8,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        controls=[
                            ft.Text("视频基本信息", size=15, weight=ft.FontWeight.W_600),
                            ft.Container(
                                padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                                border_radius=999,
                                bgcolor=ft.Colors.with_opacity(
                                    0.12,
                                    ft.Colors.GREEN_600 if result.is_valid else ft.Colors.RED_600,
                                ),
                                content=ft.Text(
                                    "校验通过" if result.is_valid else "不符合限制",
                                    size=12,
                                    weight=ft.FontWeight.W_600,
                                    color=(
                                        ft.Colors.GREEN_700
                                        if result.is_valid
                                        else ft.Colors.RED_700
                                    ),
                                ),
                            ),
                        ],
                    ),
                    ft.Divider(height=1),
                    _meta_row("文件名", meta.file_name),
                    _meta_row("时长", f"{meta.duration_seconds:.2f} 秒"),
                    _meta_row("分辨率", meta.resolution_label),
                    _meta_row("文件大小", f"{meta.file_size_mb:.2f} MB"),
                    _meta_row("方向", meta.orientation_label),
                    _meta_row("帧率 / 编码", f"{fps_text} · {meta.codec_name}"),
                ],
            )
        else:
            info_card.visible = False

        refresh_start_button()
        page.update()

    def load_video_path(raw_path: str) -> None:
        cleaned = raw_path.strip().strip('"').strip("'")
        if not cleaned:
            return
        path_input.value = cleaned
        logger.info("Validating imported video: %s", cleaned)
        result = validate_video(cleaned, settings)
        render_validation(result)

    async def on_pick_video(_: ft.ControlEvent) -> None:
        files = await file_picker.pick_files(
            dialog_title="选择短视频文件",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=supported_exts,
            allow_multiple=False,
        )
        if files and files[0].path:
            load_video_path(files[0].path)

    async def on_download_url(_: ft.ControlEvent | None = None) -> None:
        if state["is_downloading"]:
            return
        raw_url = (url_input.value or "").strip()
        if not raw_url:
            download_status_text.value = "请先粘贴视频链接（URL）。"
            download_status_text.color = ft.Colors.RED_700
            download_status_text.visible = True
            page.update()
            return

        token = CancellationToken()
        state["is_downloading"] = True
        state["download_token"] = token
        download_btn.disabled = True
        url_input.disabled = True
        cancel_download_btn.visible = True
        cancel_download_btn.disabled = False
        download_progress_bar.visible = True
        download_progress_bar.value = None  # indeterminate while resolving
        download_status_text.value = "正在解析视频链接..."
        download_status_text.color = ft.Colors.PRIMARY
        download_status_text.visible = True
        refresh_start_button()
        page.update()

        loop = asyncio.get_running_loop()

        def _apply_dl_progress(p: DownloadProgress) -> None:
            if token.is_cancelled:
                return
            download_status_text.value = p.stage
            download_progress_bar.value = p.fraction
            page.update()

        def _thread_dl_progress(p: DownloadProgress) -> None:
            loop.call_soon_threadsafe(_apply_dl_progress, p)

        try:
            dl_res = await asyncio.to_thread(
                download_video_from_url,
                raw_url,
                resolved_downloads_dir,
                settings,
                token,
                _thread_dl_progress,
            )
        except TaskCancelledError:
            download_status_text.value = "已取消下载。"
            download_status_text.color = ft.Colors.ON_SURFACE_VARIANT
            download_status_text.visible = True
            return
        except DownloadError as exc:
            download_status_text.value = str(exc)
            download_status_text.color = ft.Colors.RED_700
            download_status_text.visible = True
            return
        except Exception as exc:
            logger.exception("Unexpected URL download error")
            download_status_text.value = f"下载异常：{exc}"
            download_status_text.color = ft.Colors.RED_700
            download_status_text.visible = True
            return
        finally:
            state["is_downloading"] = False
            state["download_token"] = None
            download_btn.disabled = False
            url_input.disabled = False
            cancel_download_btn.visible = False
            download_progress_bar.visible = False
            refresh_start_button()
            page.update()

        download_status_text.value = f"下载完成（{dl_res.file_path.name}），已自动载入校验。"
        download_status_text.color = ft.Colors.GREEN_700
        download_status_text.visible = True
        load_video_path(str(dl_res.file_path))

    def on_cancel_download(_: ft.ControlEvent) -> None:
        token = state.get("download_token")
        if isinstance(token, CancellationToken):
            token.cancel()
            cancel_download_btn.disabled = True
            download_status_text.value = "正在取消下载并清理残留文件..."
            page.update()

    async def on_pick_output_dir(_: ft.ControlEvent) -> None:
        selected = await file_picker.get_directory_path(
            dialog_title="选择输出目录",
            initial_directory=str(current_output_dir().parent),
        )
        if selected:
            state["custom_output_dir"] = Path(selected)
            refresh_output_dir_ui()
            page.update()

    def on_reset_output_dir(_: ft.ControlEvent) -> None:
        state["custom_output_dir"] = None
        refresh_output_dir_ui()
        page.update()

    def on_count_change(e: ft.ControlEvent) -> None:
        val = int(round(float(e.control.value)))
        state["output_count"] = val
        count_label.value = f"{val} 张"
        page.update()

    def on_start_click(_: ft.ControlEvent) -> None:
        validation = state["validation"]
        if not (isinstance(validation, VideoValidationResult) and validation.is_valid):
            return
        assert validation.metadata is not None
        job = ImportJobConfig(
            video=validation.metadata,
            output_count=int(state["output_count"]),
            output_dir=current_output_dir(),
            quality_preset=settings.quality_preset,
        )
        if on_start_analysis is not None:
            on_start_analysis(job)
        else:
            status_notice.value = (
                f"已就绪：{job.video.file_name} · 目标 {job.output_count} 张 · "
                f"输出至 {job.output_dir}"
            )
            status_notice.visible = True
            page.update()

    path_input.on_submit = lambda e: load_video_path(e.control.value or "")
    url_input.on_submit = on_download_url
    download_btn.on_click = on_download_url
    cancel_download_btn.on_click = on_cancel_download
    start_button.on_click = on_start_click

    drop_zone = ft.Container(
        padding=ft.Padding.all(20),
        border_radius=12,
        border=ft.Border.all(1.5, ft.Colors.PRIMARY),
        bgcolor=ft.Colors.with_opacity(0.04, ft.Colors.PRIMARY),
        content=ft.Column(
            spacing=12,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Icon(ft.Icons.VIDEO_FILE_ROUNDED, size=38, color=ft.Colors.PRIMARY),
                ft.Text("选择本地视频或粘贴 URL 下载", size=16, weight=ft.FontWeight.W_600),
                ft.Text(
                    f"支持 {supported_hint} · "
                    f"最长 {int(settings.video_limits.max_duration_seconds)} 秒 · "
                    f"最大 {int(settings.video_limits.max_file_size_mb)} MB · 分析全程本地离线",
                    size=12,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
                ft.FilledButton(
                    content="选择本地视频",
                    icon=ft.Icons.FOLDER_OPEN_ROUNDED,
                    on_click=on_pick_video,
                ),
                ft.Row(
                    spacing=8,
                    controls=[
                        path_input,
                        ft.OutlinedButton(
                            content="载入",
                            icon=ft.Icons.CHECK_ROUNDED,
                            on_click=lambda _: load_video_path(path_input.value or ""),
                        ),
                    ],
                ),
                ft.Divider(height=1),
                ft.Row(
                    spacing=8,
                    controls=[
                        url_input,
                        download_btn,
                        cancel_download_btn,
                    ],
                ),
                download_progress_bar,
                download_status_text,
            ],
        ),
    )

    settings_card = ft.Container(
        padding=ft.Padding.all(16),
        border_radius=10,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
        content=ft.Column(
            spacing=14,
            controls=[
                ft.Text("输出与筛选设置", size=15, weight=ft.FontWeight.W_600),
                ft.Divider(height=1),
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Text("目标输出数量（3 ~ 10 张）", size=13),
                        count_label,
                    ],
                ),
                ft.Slider(
                    min=settings.output_rules.min_count,
                    max=settings.output_rules.max_count,
                    divisions=settings.output_rules.max_count - settings.output_rules.min_count,
                    value=settings.output_rules.default_count,
                    label="{value} 张",
                    on_change=on_count_change,
                ),
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Text("质量策略", size=13),
                        ft.Container(
                            padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                            border_radius=999,
                            bgcolor=ft.Colors.with_opacity(0.10, ft.Colors.PRIMARY),
                            content=ft.Text(
                                "平衡（可在“权重调优”页微调）",
                                size=12,
                                weight=ft.FontWeight.W_600,
                                color=ft.Colors.PRIMARY,
                            ),
                        ),
                    ],
                ),
                ft.Column(
                    spacing=6,
                    controls=[
                        ft.Text("输出目录", size=13),
                        ft.Row(
                            spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            controls=[
                                ft.Container(
                                    expand=True,
                                    padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                                    border_radius=8,
                                    border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                                    content=output_dir_text,
                                ),
                                ft.OutlinedButton(
                                    content="选择目录",
                                    icon=ft.Icons.CREATE_NEW_FOLDER_OUTLINED,
                                    on_click=on_pick_output_dir,
                                ),
                                ft.OutlinedButton(
                                    content="恢复默认",
                                    on_click=on_reset_output_dir,
                                ),
                            ],
                        ),
                        output_dir_hint,
                    ],
                ),
                ft.Divider(height=1),
                ft.Column(
                    spacing=6,
                    controls=[
                        gdrive_switch,
                        gdrive_path_row,
                        ft.Text(
                            "将在该目录的 CharacterFrames 子文件夹保存副本；"
                            "若同步失败仅在结果页提示，不重试且不影响本地导出。",
                            size=12,
                            color=ft.Colors.ON_SURFACE_VARIANT,
                        ),
                    ],
                ),
                ft.Text(
                    "导出规则：保持原视频分辨率 PNG，不做人物裁剪，并默认生成 metadata.json。",
                    size=12,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
            ],
        ),
    )

    cuda_warning = ft.Text(
        "当前未检测到可用 CUDA GPU，无法开始分析（请先在“环境检查”页确认显卡状态）。",
        size=12,
        color=ft.Colors.RED_700,
        visible=not cuda_available,
    )

    view = ft.Column(
        expand=True,
        scroll=ft.ScrollMode.AUTO,
        spacing=16,
        controls=[
            ft.Column(
                spacing=2,
                controls=[
                    ft.Text("导入视频与设置", size=22, weight=ft.FontWeight.BOLD),
                    ft.Text(
                        "导入本地短视频或粘贴 URL 下载，自动校验格式、时长、大小与旋转方向",
                        size=13,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                    ),
                ],
            ),
            drop_zone,
            error_banner,
            info_card,
            settings_card,
            ft.Row(
                alignment=ft.MainAxisAlignment.END,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
                controls=[
                    cuda_warning,
                    start_button,
                ],
            ),
            status_notice,
        ],
    )

    if initial_video_path is not None:
        load_video_path(str(initial_video_path))

    return view
