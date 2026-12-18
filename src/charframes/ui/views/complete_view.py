"""Page 4: Export Complete View (Stage 6)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable

import flet as ft

from charframes.export import ExportResult, GoogleDriveSyncStatus

logger = logging.getLogger("charframes.ui.complete_view")


def _open_folder(path: Path) -> None:
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Failed to open folder %s: %s", path, exc)


def build_complete_view(
    export_result: ExportResult,
    on_reanalyze: Callable[[], None],
    on_import_new: Callable[[], None],
) -> ft.Control:
    """Build Page 4: export summary, open directory, re-analyze, and import new video."""
    file_items = [
        ft.Row(
            spacing=8,
            controls=[
                ft.Icon(ft.Icons.IMAGE_OUTLINED, size=18, color=ft.Colors.PRIMARY),
                ft.Text(f.name, size=13, selectable=True),
            ],
        )
        for f in export_result.exported_files
    ]

    metadata_note = (
        ft.Text(
            f"已同时生成 {export_result.metadata_path.name}，"
            "记录每张导出帧的时间点、朝向标签、景别标签与质量分，方便后续工作流读取。",
            size=12,
            color=ft.Colors.ON_SURFACE_VARIANT,
        )
        if export_result.metadata_path is not None
        else ft.Container()
    )

    summary_card = ft.Container(
        padding=ft.Padding.all(20),
        border_radius=12,
        border=ft.Border.all(1, ft.Colors.with_opacity(0.35, ft.Colors.GREEN_700)),
        bgcolor=ft.Colors.with_opacity(0.08, ft.Colors.GREEN_600),
        content=ft.Row(
            spacing=14,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Icon(ft.Icons.CHECK_CIRCLE_ROUNDED, size=38, color=ft.Colors.GREEN_700),
                ft.Column(
                    spacing=4,
                    expand=True,
                    controls=[
                        ft.Text(
                            f"导出完成：已保存 {len(export_result.exported_files)} 张原分辨率 PNG",
                            size=18,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.GREEN_700,
                        ),
                        ft.Text(
                            f"输出目录：{export_result.output_dir}",
                            size=13,
                            selectable=True,
                        ),
                        ft.Text(
                            "任务临时文件已自动清理，未向网络上传任何数据。",
                            size=12,
                            color=ft.Colors.ON_SURFACE_VARIANT,
                        ),
                    ],
                ),
            ],
        ),
    )

    files_card = ft.Container(
        padding=ft.Padding.all(16),
        border_radius=10,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
        content=ft.Column(
            spacing=8,
            controls=[
                ft.Text("已导出文件列表", size=14, weight=ft.FontWeight.W_600),
                ft.Divider(height=1),
                *file_items,
                metadata_note,
            ],
        ),
    )

    sync_card: ft.Control = ft.Container(visible=False)
    sync_info = export_result.gdrive_sync
    if sync_info is not None and sync_info.status == GoogleDriveSyncStatus.SUCCESS:
        target_dir = sync_info.target_dir
        sync_card = ft.Container(
            padding=ft.Padding.all(14),
            border_radius=10,
            border=ft.Border.all(1, ft.Colors.with_opacity(0.35, ft.Colors.BLUE_700)),
            bgcolor=ft.Colors.with_opacity(0.08, ft.Colors.BLUE_600),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
                controls=[
                    ft.Row(
                        spacing=10,
                        expand=True,
                        controls=[
                            ft.Icon(
                                ft.Icons.CLOUD_DONE_ROUNDED,
                                color=ft.Colors.BLUE_700,
                                size=24,
                            ),
                            ft.Column(
                                spacing=2,
                                expand=True,
                                controls=[
                                    ft.Text(
                                        "已同步复制到 Google Drive",
                                        size=14,
                                        weight=ft.FontWeight.W_600,
                                        color=ft.Colors.BLUE_700,
                                    ),
                                    ft.Text(
                                        f"云盘目录：{target_dir}" if target_dir else "",
                                        size=12,
                                        selectable=True,
                                    ),
                                ],
                            ),
                        ],
                    ),
                    ft.OutlinedButton(
                        content="打开云盘目录",
                        icon=ft.Icons.FOLDER_OPEN_ROUNDED,
                        on_click=lambda _: _open_folder(target_dir) if target_dir else None,
                    )
                    if target_dir is not None
                    else ft.Container(),
                ],
            ),
        )
    elif sync_info is not None and sync_info.status == GoogleDriveSyncStatus.FAILED:
        sync_card = ft.Container(
            padding=ft.Padding.all(14),
            border_radius=10,
            border=ft.Border.all(1, ft.Colors.with_opacity(0.40, ft.Colors.AMBER_800)),
            bgcolor=ft.Colors.with_opacity(0.10, ft.Colors.AMBER_700),
            content=ft.Row(
                spacing=10,
                vertical_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Icon(
                        ft.Icons.CLOUD_OFF_ROUNDED,
                        color=ft.Colors.AMBER_800,
                        size=24,
                    ),
                    ft.Column(
                        spacing=3,
                        expand=True,
                        controls=[
                            ft.Text(
                                "同步 Google Drive 失败（不影响本次本地导出结果）",
                                size=14,
                                weight=ft.FontWeight.W_600,
                                color=ft.Colors.AMBER_900
                                if hasattr(ft.Colors, "AMBER_900")
                                else ft.Colors.AMBER_800,
                            ),
                            ft.Text(
                                sync_info.error_message or "复制过程出现异常，未自动重试。",
                                size=12,
                            ),
                        ],
                    ),
                ],
            ),
        )

    return ft.Column(
        expand=True,
        scroll=ft.ScrollMode.AUTO,
        spacing=16,
        controls=[
            ft.Text("导出完成", size=22, weight=ft.FontWeight.BOLD),
            summary_card,
            sync_card,
            ft.Row(
                spacing=12,
                controls=[
                    ft.FilledButton(
                        content="打开结果目录",
                        icon=ft.Icons.FOLDER_OPEN_ROUNDED,
                        on_click=lambda _: _open_folder(export_result.output_dir),
                    ),
                    ft.OutlinedButton(
                        content="重新分析当前视频",
                        icon=ft.Icons.REFRESH,
                        on_click=lambda _: on_reanalyze(),
                    ),
                    ft.OutlinedButton(
                        content="导入新视频",
                        icon=ft.Icons.VIDEO_FILE_OUTLINED,
                        on_click=lambda _: on_import_new(),
                    ),
                ],
            ),
            files_card,
        ],
    )
