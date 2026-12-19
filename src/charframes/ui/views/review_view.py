"""Page 3: Candidate Frame Review, Deselect/Backfill, and Export Trigger View (Stage 6)."""

from __future__ import annotations

import asyncio
import logging
from typing import Callable

import flet as ft

from charframes.config.settings import AppSettings
from charframes.core.cancellation import CancellationToken
from charframes.core.pipeline import AnalysisPipelineResult, CandidatePreview
from charframes.export import ExportFrameSpec, ExportResult, export_selected_frames

logger = logging.getLogger("charframes.ui.review_view")


def _badge(text: str, color: str) -> ft.Container:
    return ft.Container(
        padding=ft.Padding.symmetric(horizontal=8, vertical=3),
        border_radius=999,
        bgcolor=ft.Colors.with_opacity(0.12, color),
        content=ft.Text(text, size=11, weight=ft.FontWeight.W_600, color=color),
    )


def build_review_view(
    page: ft.Page,
    result: AnalysisPipelineResult,
    settings: AppSettings,
    on_exported: Callable[[ExportResult], None],
    on_reanalyze: Callable[[], None],
    on_back_to_import: Callable[[], None],
    on_open_tuning: Callable[[], None] | None = None,
) -> ft.Control:
    """Build Page 3: grid preview with tags/scores, toggle/backfill, and Export PNG button."""
    min_export = settings.output_rules.min_count

    # Track selected frame_index set across primary + backup lists
    selected_ids: set[int] = {p.candidate.frame_index for p in result.selected_previews}
    all_previews: dict[int, CandidatePreview] = {
        p.candidate.frame_index: p
        for p in (*result.selected_previews, *result.backup_previews)
    }

    primary_list: list[CandidatePreview] = list(result.selected_previews)
    backup_list: list[CandidatePreview] = list(result.backup_previews)

    count_text = ft.Text("", size=14, weight=ft.FontWeight.BOLD)
    export_status_text = ft.Text("", size=13, color=ft.Colors.PRIMARY, visible=False)
    export_error_text = ft.Text("", size=13, color=ft.Colors.RED_700, visible=False)

    export_button = ft.FilledButton(
        content="导出原分辨率 PNG",
        icon=ft.Icons.DOWNLOAD_ROUNDED,
    )

    primary_grid = ft.Row(wrap=True, spacing=14, run_spacing=14)
    backup_grid = ft.Row(wrap=True, spacing=14, run_spacing=14)
    backup_section = ft.Column(spacing=10)

    def _update_header_state() -> None:
        n = len(selected_ids)
        count_text.value = (
            f"当前已选：{n} 张（目标 {result.target_count} 张，最少 {min_export} 张）"
        )
        count_text.color = ft.Colors.GREEN_700 if n >= min_export else ft.Colors.RED_700
        export_button.disabled = n < min_export

    def _make_card(preview: CandidatePreview, is_backup_pool: bool) -> ft.Container:
        cand = preview.candidate
        fid = cand.frame_index
        is_checked = fid in selected_ids
        q = cand.quality

        score_pct = int(round(q.total_score * 100))
        score_color = (
            ft.Colors.GREEN_700
            if score_pct >= 75
            else (ft.Colors.AMBER_700 if score_pct >= 55 else ft.Colors.RED_600)
        )
        tooltip_detail = (
            f"人脸清晰度: {q.face_sharpness:.2f} | 主体清晰度: {q.frame_sharpness:.2f}\n"
            f"人脸尺寸可见性: {q.face_visibility_size:.2f} | 人脸无遮挡: {q.face_unoccluded:.2f}\n"
            f"曝光对比: {q.exposure_contrast:.2f} | 构图完整度: {q.composition_completeness:.2f}\n"
            f"扣分: {q.penalty:.2f}"
            + (f" ({', '.join(q.penalty_reasons)})" if q.penalty_reasons else "")
        )

        def on_toggle(_: ft.ControlEvent) -> None:
            if fid in selected_ids:
                selected_ids.remove(fid)
            else:
                selected_ids.add(fid)
            _rebuild_grids()
            page.update()

        def on_promote_backup(_: ft.ControlEvent) -> None:
            if preview in backup_list:
                backup_list.remove(preview)
                primary_list.append(preview)
                primary_list.sort(key=lambda p: p.candidate.timestamp_seconds)
            selected_ids.add(fid)
            _rebuild_grids()
            page.update()

        action_control: ft.Control
        if is_backup_pool:
            action_control = ft.OutlinedButton(
                content="补选此帧",
                icon=ft.Icons.ADD_PHOTO_ALTERNATE_OUTLINED,
                on_click=on_promote_backup,
            )
        else:
            action_control = ft.Checkbox(
                label="导出此帧" if is_checked else "已取消（点击恢复）",
                value=is_checked,
                on_change=on_toggle,
            )

        border_color = (
            ft.Colors.PRIMARY
            if (is_checked and not is_backup_pool)
            else ft.Colors.OUTLINE_VARIANT
        )

        yaw_val = cand.analysis.face.yaw_deg if cand.analysis.face else None
        yaw_str = f"yaw {yaw_val:+.0f}°" if yaw_val is not None else "yaw --"
        sub_metrics = (
            f"{yaw_str} · 脸清 {int(round(q.face_sharpness * 100))} · "
            f"无遮挡 {int(round(q.face_unoccluded * 100))} · "
            f"曝光 {int(round(q.exposure_contrast * 100))}"
        )
        if q.penalty > 0:
            sub_metrics += f" · 扣 -{int(round(q.penalty * 100))}"

        return ft.Container(
            width=278,
            padding=ft.Padding.all(10),
            border_radius=12,
            border=ft.Border.all(1.5 if (is_checked and not is_backup_pool) else 1, border_color),
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
            opacity=1.0 if (is_checked or is_backup_pool) else 0.52,
            tooltip=tooltip_detail,
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Container(
                        width=256,
                        height=220,
                        border_radius=8,
                        bgcolor=(
                            ft.Colors.BLACK_12
                            if hasattr(ft.Colors, "BLACK_12")
                            else ft.Colors.SURFACE_CONTAINER_HIGHEST
                        ),
                        alignment=ft.Alignment.CENTER,
                        clip_behavior=ft.ClipBehavior.HARD_EDGE,
                        content=ft.Image(
                            src=preview.thumbnail_bytes,
                            width=256,
                            height=220,
                            fit=ft.BoxFit.CONTAIN,
                        ),
                    ),
                    ft.Row(
                        spacing=6,
                        wrap=True,
                        controls=[
                            _badge(cand.face_angle.label_zh, ft.Colors.BLUE_700),
                            _badge(cand.shot_type.label_zh, ft.Colors.TEAL_700),
                            _badge(f"质量 {score_pct} 分", score_color),
                        ],
                    ),
                    ft.Text(
                        sub_metrics,
                        size=11,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                    ),
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Text(
                                f"时间点：{cand.timestamp_seconds:06.3f}s",
                                size=12,
                                color=ft.Colors.ON_SURFACE_VARIANT,
                            ),
                            action_control,
                        ],
                    ),
                ],
            ),
        )

    def _rebuild_grids() -> None:
        primary_grid.controls = [_make_card(p, is_backup_pool=False) for p in primary_list]
        backup_grid.controls = [_make_card(p, is_backup_pool=True) for p in backup_list]
        backup_section.visible = len(backup_list) > 0
        _update_header_state()

    async def on_export_click(_: ft.ControlEvent) -> None:
        if len(selected_ids) < min_export:
            return
        export_button.disabled = True
        if settings.gdrive_sync.enabled:
            export_status_text.value = (
                "正在从原视频重解码原分辨率 PNG 并同步复制到 Google Drive..."
            )
        else:
            export_status_text.value = "正在从原视频重解码原分辨率 PNG 并写入 metadata.json..."
        export_status_text.visible = True
        export_error_text.visible = False
        page.update()

        chosen_previews = sorted(
            [all_previews[fid] for fid in selected_ids if fid in all_previews],
            key=lambda p: p.candidate.timestamp_seconds,
        )
        specs = [
            ExportFrameSpec(
                timestamp_seconds=p.candidate.timestamp_seconds,
                face_angle=p.candidate.face_angle.value,
                shot_type=p.candidate.shot_type.value,
                quality_score=p.candidate.quality.total_score,
            )
            for p in chosen_previews
        ]

        try:
            export_res = await asyncio.to_thread(
                export_selected_frames,
                result.video,
                specs,
                result.output_dir,
                settings.output_rules.export_metadata_json,
                CancellationToken(),
                None,
                settings.gdrive_sync,
            )
        except Exception as exc:
            logger.exception("Export failed")
            export_status_text.visible = False
            export_error_text.value = f"导出失败：{exc}（请检查输出目录权限与磁盘空间）"
            export_error_text.visible = True
            _update_header_state()
            page.update()
            return

        on_exported(export_res)

    export_button.on_click = on_export_click

    notices_banner = ft.Container(visible=bool(result.selection.notices))
    if result.selection.notices:
        notices_banner.padding = ft.Padding.all(12)
        notices_banner.border_radius = 10
        notices_banner.bgcolor = ft.Colors.with_opacity(0.10, ft.Colors.AMBER_700)
        notices_banner.border = ft.Border.all(
            1, ft.Colors.with_opacity(0.35, ft.Colors.AMBER_800)
        )
        notices_banner.content = ft.Row(
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.START,
            controls=[
                ft.Icon(ft.Icons.INFO_OUTLINE_ROUNDED, color=ft.Colors.AMBER_800, size=20),
                ft.Column(
                    spacing=2,
                    expand=True,
                    controls=[
                        ft.Text(f"• {note}", size=13) for note in result.selection.notices
                    ],
                ),
            ],
        )

    backup_section.controls = [
        ft.Divider(height=16),
        ft.Column(
            spacing=2,
            controls=[
                ft.Text("其他备用候选帧（可点击补选）", size=16, weight=ft.FontWeight.W_600),
                ft.Text(
                    "以下为去重后的其余合格候选帧，如对上方某张不满意可取消勾选并从下方补选。",
                    size=12,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
            ],
        ),
        backup_grid,
    ]

    _rebuild_grids()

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
                            ft.Text("候选帧确认", size=22, weight=ft.FontWeight.BOLD),
                            ft.Text(
                                f"{result.video.file_name} · "
                                f"原分辨率 {result.video.resolution_label} · "
                                f"分析耗时 {result.total_elapsed_seconds:.1f} 秒（共抽样 "
                                f"{result.selection.total_frames_analyzed} 帧）",
                                size=12,
                                color=ft.Colors.ON_SURFACE_VARIANT,
                            ),
                        ],
                    ),
                    ft.Row(
                        spacing=8,
                        controls=[
                            *(
                                [
                                    ft.OutlinedButton(
                                        content="调整权重",
                                        icon=ft.Icons.TUNE_ROUNDED,
                                        on_click=lambda _: on_open_tuning(),
                                    )
                                ]
                                if on_open_tuning is not None
                                else []
                            ),
                            ft.OutlinedButton(
                                content="重新分析",
                                icon=ft.Icons.REFRESH,
                                on_click=lambda _: on_reanalyze(),
                            ),
                            ft.OutlinedButton(
                                content="换一个视频",
                                icon=ft.Icons.VIDEO_FILE_OUTLINED,
                                on_click=lambda _: on_back_to_import(),
                            ),
                            export_button,
                        ],
                    ),
                ],
            ),
            ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                controls=[
                    count_text,
                    ft.Text(
                        f"输出目录：{result.output_dir}",
                        size=12,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                        selectable=True,
                    ),
                ],
            ),
            export_status_text,
            export_error_text,
            notices_banner,
            primary_grid,
            backup_section,
        ],
    )
