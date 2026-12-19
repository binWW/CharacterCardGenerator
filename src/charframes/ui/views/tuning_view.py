"""Interactive Weight & Threshold Tuning View for rapid multi-round calibration."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable

import flet as ft

from charframes.config import (
    AngleWeights,
    AppPaths,
    AppSettings,
    FaceYawThresholds,
    PenaltyWeights,
    QualityThresholds,
    ScoringWeights,
    SelectionTuning,
    ShotWeights,
    save_settings,
)

logger = logging.getLogger("charframes.ui.tuning_view")


def _open_folder(path: Path) -> None:
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
    except Exception as exc:
        logger.warning("Failed to open folder %s: %s", path, exc)


def build_tuning_view(
    page: ft.Page,
    paths: AppPaths,
    settings: AppSettings,
    has_cached_analysis: bool,
    on_apply_and_rescore: Callable[[], str | None] | None = None,
) -> ft.Control:
    """Build the interactive Weight Tuning page with live sliders and instant rescore."""
    status_banner = ft.Container(visible=False)
    norm_summary_text = ft.Text("", size=12, color=ft.Colors.PRIMARY)

    def _show_status(msg: str, is_error: bool = False) -> None:
        color = ft.Colors.RED_700 if is_error else ft.Colors.GREEN_700
        status_banner.visible = True
        status_banner.padding = ft.Padding.symmetric(horizontal=14, vertical=10)
        status_banner.border_radius = 8
        status_banner.bgcolor = ft.Colors.with_opacity(0.10, color)
        status_banner.border = ft.Border.all(1, ft.Colors.with_opacity(0.35, color))
        status_banner.content = ft.Text(msg, size=13, color=color)

    def _update_norm_summary() -> None:
        wf, wfr, wv, wu, we, wc = settings.scoring_weights.normalized()
        norm_summary_text.value = (
            f"实际归一化占比：人脸清晰 {wf * 100:.0f}% · 主体清晰 {wfr * 100:.0f}% · "
            f"人脸尺寸 {wv * 100:.0f}% · 无遮挡 {wu * 100:.0f}% · "
            f"曝光对比 {we * 100:.0f}% · 构图完整 {wc * 100:.0f}%"
        )

    slider_updaters: list[Callable[[], None]] = []

    def _make_slider_row(
        title: str,
        hint: str,
        getter: Callable[[], float],
        setter: Callable[[float], None],
        min_val: float,
        max_val: float,
        step: float,
        fmt: str = "{:.2f}",
        refresh_norm: bool = False,
    ) -> ft.Column:
        divisions = max(1, int(round((max_val - min_val) / step)))
        val_text = ft.Text(
            fmt.format(getter()),
            size=13,
            weight=ft.FontWeight.W_600,
            color=ft.Colors.PRIMARY,
            width=64,
            text_align=ft.TextAlign.RIGHT,
        )

        def on_change(e: ft.ControlEvent) -> None:
            raw = float(e.control.value)
            snapped = round(raw / step) * step
            setter(snapped)
            val_text.value = fmt.format(snapped)
            if refresh_norm:
                _update_norm_summary()
            page.update()

        slider = ft.Slider(
            min=min_val,
            max=max_val,
            divisions=divisions,
            value=max(min_val, min(max_val, float(getter()))),
            on_change=on_change,
            expand=True,
        )

        def sync_from_settings() -> None:
            cur = max(min_val, min(max_val, float(getter())))
            slider.value = cur
            val_text.value = fmt.format(cur)

        slider_updaters.append(sync_from_settings)

        return ft.Column(
            spacing=0,
            controls=[
                ft.Row(
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Column(
                            spacing=1,
                            width=170,
                            controls=[
                                ft.Text(title, size=13, weight=ft.FontWeight.W_500),
                                ft.Text(hint, size=11, color=ft.Colors.ON_SURFACE_VARIANT),
                            ],
                        ),
                        slider,
                        val_text,
                    ],
                )
            ],
        )

    def _section_card(
        title: str,
        subtitle: str,
        rows: list[ft.Control],
        extra_header: ft.Control | None = None,
    ) -> ft.Container:
        header_controls: list[ft.Control] = [
            ft.Text(title, size=15, weight=ft.FontWeight.W_600),
            ft.Text(subtitle, size=12, color=ft.Colors.ON_SURFACE_VARIANT),
        ]
        if extra_header is not None:
            header_controls.append(extra_header)
        return ft.Container(
            padding=ft.Padding.all(16),
            border_radius=10,
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST,
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Column(spacing=2, controls=header_controls),
                    ft.Divider(height=1),
                    *rows,
                ],
            ),
        )

    # Card 1: Quality scoring weights
    quality_rows: list[ft.Control] = [
        _make_slider_row(
            "人脸清晰度",
            "face_sharpness",
            lambda: settings.scoring_weights.face_sharpness,
            lambda v: setattr(settings.scoring_weights, "face_sharpness", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
        _make_slider_row(
            "主体清晰度",
            "frame_sharpness",
            lambda: settings.scoring_weights.frame_sharpness,
            lambda v: setattr(settings.scoring_weights, "frame_sharpness", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
        _make_slider_row(
            "人脸尺寸与可见性",
            "face_visibility_size",
            lambda: settings.scoring_weights.face_visibility_size,
            lambda v: setattr(settings.scoring_weights, "face_visibility_size", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
        _make_slider_row(
            "正脸 / 人脸无遮挡",
            "face_unoccluded（手/书本遮挡检测）",
            lambda: settings.scoring_weights.face_unoccluded,
            lambda v: setattr(settings.scoring_weights, "face_unoccluded", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
        _make_slider_row(
            "曝光与对比度",
            "exposure_contrast",
            lambda: settings.scoring_weights.exposure_contrast,
            lambda v: setattr(settings.scoring_weights, "exposure_contrast", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
        _make_slider_row(
            "构图完整度",
            "composition_completeness",
            lambda: settings.scoring_weights.composition_completeness,
            lambda v: setattr(settings.scoring_weights, "composition_completeness", v),
            0.0,
            1.0,
            0.05,
            refresh_norm=True,
        ),
    ]

    # Card 2: Face angle weights
    angle_rows: list[ft.Control] = [
        _make_slider_row(
            "正脸权重",
            "front（默认 1.20）",
            lambda: settings.angle_weights.front,
            lambda v: setattr(settings.angle_weights, "front", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "左 45 度权重",
            "left_45（默认 1.00）",
            lambda: settings.angle_weights.left_45,
            lambda v: setattr(settings.angle_weights, "left_45", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "右 45 度权重",
            "right_45（默认 1.00）",
            lambda: settings.angle_weights.right_45,
            lambda v: setattr(settings.angle_weights, "right_45", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "左侧脸权重",
            "left_profile（0 = 跳过）",
            lambda: settings.angle_weights.left_profile,
            lambda v: setattr(settings.angle_weights, "left_profile", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "右侧脸权重",
            "right_profile（0 = 跳过）",
            lambda: settings.angle_weights.right_profile,
            lambda v: setattr(settings.angle_weights, "right_profile", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "未知朝向权重",
            "unknown（默认 0.40）",
            lambda: settings.angle_weights.unknown,
            lambda v: setattr(settings.angle_weights, "unknown", v),
            0.0,
            1.5,
            0.05,
        ),
    ]

    # Card 3: Shot type weights
    shot_rows: list[ft.Control] = [
        _make_slider_row(
            "全身景别权重",
            "full（默认 1.05）",
            lambda: settings.shot_weights.full,
            lambda v: setattr(settings.shot_weights, "full", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "半身景别权重",
            "medium（默认 1.00）",
            lambda: settings.shot_weights.medium,
            lambda v: setattr(settings.shot_weights, "medium", v),
            0.0,
            2.0,
            0.05,
        ),
        _make_slider_row(
            "近景景别权重",
            "close（默认 0.95）",
            lambda: settings.shot_weights.close,
            lambda v: setattr(settings.shot_weights, "close", v),
            0.0,
            2.0,
            0.05,
        ),
    ]

    # Card 4: Penalties, angle boundaries & dedup/diversity thresholds
    threshold_rows: list[ft.Control] = [
        _make_slider_row(
            "人脸遮挡扣分",
            "face_occluded（默认 0.28）",
            lambda: settings.penalty_weights.face_occluded,
            lambda v: setattr(settings.penalty_weights, "face_occluded", v),
            0.0,
            0.60,
            0.02,
        ),
        _make_slider_row(
            "闭眼 / 眨眼扣分",
            "eyes_closed（默认 0.14）",
            lambda: settings.penalty_weights.eyes_closed,
            lambda v: setattr(settings.penalty_weights, "eyes_closed", v),
            0.0,
            0.40,
            0.02,
        ),
        _make_slider_row(
            "头部贴顶边扣分",
            "head_near_top_edge（默认 0.10）",
            lambda: settings.penalty_weights.head_near_top_edge,
            lambda v: setattr(settings.penalty_weights, "head_near_top_edge", v),
            0.0,
            0.30,
            0.02,
        ),
        _make_slider_row(
            "人脸模糊扣分",
            "face_blurry（默认 0.25）",
            lambda: settings.penalty_weights.face_blurry,
            lambda v: setattr(settings.penalty_weights, "face_blurry", v),
            0.0,
            0.50,
            0.05,
        ),
        _make_slider_row(
            "曝光异常扣分",
            "exposure_issue（默认 0.12）",
            lambda: settings.penalty_weights.exposure_issue,
            lambda v: setattr(settings.penalty_weights, "exposure_issue", v),
            0.0,
            0.30,
            0.02,
        ),
        _make_slider_row(
            "正脸最大偏航角",
            "front_max_abs（默认 15°）",
            lambda: settings.yaw_thresholds.front_max_abs,
            lambda v: setattr(settings.yaw_thresholds, "front_max_abs", v),
            5.0,
            30.0,
            1.0,
            fmt="{:.0f}°",
        ),
        _make_slider_row(
            "45° 最大偏航角",
            "angle_45_max_abs（默认 45°）",
            lambda: settings.yaw_thresholds.angle_45_max_abs,
            lambda v: setattr(settings.yaw_thresholds, "angle_45_max_abs", v),
            30.0,
            65.0,
            1.0,
            fmt="{:.0f}°",
        ),
        _make_slider_row(
            "最低准入质量分",
            "min_quality_score（默认 0.40）",
            lambda: settings.quality_thresholds.min_quality_score,
            lambda v: setattr(settings.quality_thresholds, "min_quality_score", v),
            0.10,
            0.80,
            0.02,
        ),
        _make_slider_row(
            "多样性权重",
            "越高越强调画面差异（默认 0.45）",
            lambda: settings.selection_tuning.diversity_weight,
            lambda v: setattr(settings.selection_tuning, "diversity_weight", v),
            0.0,
            0.80,
            0.05,
        ),
        _make_slider_row(
            "去重相似度阈值",
            "越低去重越严格（默认 0.88）",
            lambda: settings.selection_tuning.dedup_similarity_threshold,
            lambda v: setattr(settings.selection_tuning, "dedup_similarity_threshold", v),
            0.70,
            0.96,
            0.02,
        ),
    ]

    def on_save_only(_: ft.ControlEvent) -> None:
        save_settings(settings, paths.settings_file)
        _show_status(f"权重已保存到 {paths.settings_file}，下次分析生效。")
        page.update()

    def on_save_and_rescore(_: ft.ControlEvent) -> None:
        save_settings(settings, paths.settings_file)
        if on_apply_and_rescore is not None:
            err = on_apply_and_rescore()
            if err:
                _show_status(err, is_error=True)
                page.update()
        else:
            _show_status("权重已保存。")
            page.update()

    def on_reset_defaults(_: ft.ControlEvent) -> None:
        settings.scoring_weights = ScoringWeights()
        settings.angle_weights = AngleWeights()
        settings.shot_weights = ShotWeights()
        settings.penalty_weights = PenaltyWeights()
        settings.yaw_thresholds = FaceYawThresholds()
        settings.selection_tuning = SelectionTuning()
        settings.quality_thresholds = QualityThresholds()
        save_settings(settings, paths.settings_file)
        for fn in slider_updaters:
            fn()
        _update_norm_summary()
        _show_status("已恢复全部默认权重并保存到本地配置文件。")
        page.update()

    _update_norm_summary()

    rescore_btn = ft.FilledButton(
        content="保存并立即重筛（免重跑模型）",
        icon=ft.Icons.BOLT_ROUNDED,
        disabled=not has_cached_analysis,
        tooltip=(
            "基于当前已分析视频的缓存数据，50 毫秒内即时重算打分并跳转到候选页对比"
            if has_cached_analysis
            else "请先在“导入视频”页分析至少一段视频，即可启用免重跑模型即时重筛"
        ),
        on_click=on_save_and_rescore,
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
                            ft.Text("打分与角度权重调优", size=22, weight=ft.FontWeight.BOLD),
                            ft.Text(
                                "支持多轮快速调参：先分析一次视频，再在此页拖动权重后"
                                "一键即时重筛（免重跑 GPU 模型）",
                                size=12,
                                color=ft.Colors.ON_SURFACE_VARIANT,
                            ),
                        ],
                    ),
                    ft.Row(
                        spacing=8,
                        controls=[
                            ft.OutlinedButton(
                                content="恢复默认",
                                icon=ft.Icons.RESTORE,
                                on_click=on_reset_defaults,
                            ),
                            ft.OutlinedButton(
                                content="仅保存配置",
                                icon=ft.Icons.SAVE_OUTLINED,
                                on_click=on_save_only,
                            ),
                            rescore_btn,
                        ],
                    ),
                ],
            ),
            status_banner,
            _section_card(
                "一、画面质量打分权重",
                "拖动任意滑块系统都会自动归一化到 100%，无需手动凑和为 1。",
                quality_rows,
                extra_header=norm_summary_text,
            ),
            _section_card(
                "二、各方向角度权重",
                "权重决定槽位优先顺序及补位倾向；设为 0.0 表示跳过该角度（仅在无其他帧时兜底）。",
                angle_rows,
            ),
            _section_card(
                "三、景别偏好权重",
                "控制全身 / 半身 / 近景在多样性补槽与评分时的偏好强度。",
                shot_rows,
            ),
            _section_card(
                "四、扣分项与筛选阈值",
                "用于微调闭眼/贴边惩罚、正脸与 45° 偏航角边界以及去重/多样性平衡。",
                threshold_rows,
            ),
            ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Text(
                        f"配置文件位置：{paths.settings_file}",
                        size=12,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                        selectable=True,
                    ),
                    ft.OutlinedButton(
                        content="打开配置目录",
                        icon=ft.Icons.FOLDER_OPEN,
                        on_click=lambda _: _open_folder(paths.config_dir),
                    ),
                ],
            ),
        ],
    )
