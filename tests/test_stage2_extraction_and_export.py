"""Stage 2 unit tests: frame extraction, scaling, native-res PNG export, metadata, cancellation."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.export import (
    ExportFrameSpec,
    TaskTempDir,
    build_frame_filename,
    cleanup_stale_temp_dirs,
    export_selected_frames,
)
from charframes.video import (
    decode_original_frame_at,
    extract_analysis_frames,
    probe_video,
    scale_for_analysis,
)


def _make_video(
    path: Path,
    width: int = 1600,
    height: int = 900,
    fps: int = 12,
    duration_seconds: float = 2.0,
    rotation: int | None = None,
) -> Path:
    total = max(1, int(round(fps * duration_seconds)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        if rotation is not None:
            stream.set_display_rotation(rotation)
        for i in range(total):
            img = np.full((height, width, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_scale_for_analysis_respects_max_side_without_upscaling() -> None:
    landscape = np.zeros((1440, 2560, 3), dtype=np.uint8)
    scaled_l = scale_for_analysis(landscape, max_side=1280)
    assert scaled_l.shape == (720, 1280, 3)

    portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
    scaled_p = scale_for_analysis(portrait, max_side=1280)
    assert scaled_p.shape == (1280, 720, 3)

    small = np.zeros((672, 448, 3), dtype=np.uint8)
    scaled_s = scale_for_analysis(small, max_side=1280)
    assert scaled_s.shape == (672, 448, 3)


def test_extract_scaled_and_export_native_resolution(tmp_path: Path) -> None:
    video_path = _make_video(
        tmp_path / "hd_test.mp4",
        width=1600,
        height=900,
        fps=12,
        duration_seconds=2.0,
    )
    meta = probe_video(video_path)

    frames = extract_analysis_frames(meta, fps=4.0, max_side=1280)
    assert 6 <= len(frames) <= 10
    assert frames[0].image_rgb.shape == (720, 1280, 3)
    assert frames[0].orig_width == 1600
    assert frames[0].orig_height == 900

    specs = [
        ExportFrameSpec(
            timestamp_seconds=frames[1].timestamp_seconds,
            face_angle="front",
            shot_type="medium",
            quality_score=0.91,
        ),
        ExportFrameSpec(
            timestamp_seconds=frames[-1].timestamp_seconds,
            face_angle="left_45",
            shot_type="close",
            quality_score=0.85,
        ),
    ]
    out_root = tmp_path / "CharacterFrames"
    result = export_selected_frames(meta, specs, out_root, export_metadata_json=True)

    assert len(result.exported_files) == 2
    for png_path in result.exported_files:
        assert png_path.exists()
        with Image.open(png_path) as im:
            assert im.size == (1600, 900)
            assert im.format == "PNG"

    assert result.metadata_path is not None and result.metadata_path.exists()
    payload = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert payload["source_video"] == "hd_test.mp4"
    assert payload["output_count"] == 2
    assert len(payload["frames"]) == 2
    assert payload["frames"][0]["face_angle"] == "front"
    assert payload["frames"][0]["shot_type"] == "medium"


def test_rotated_video_exports_upright_native_resolution(tmp_path: Path) -> None:
    video_path = _make_video(
        tmp_path / "mobile_rot.mp4",
        width=640,
        height=360,
        fps=10,
        duration_seconds=1.0,
        rotation=90,
    )
    meta = probe_video(video_path)
    assert (meta.display_width, meta.display_height) == (360, 640)

    rgb = decode_original_frame_at(meta, 0.3)
    assert rgb.shape == (640, 360, 3)


def test_cancellation_stops_extraction_and_cleans_export(tmp_path: Path) -> None:
    video_path = _make_video(
        tmp_path / "cancel_test.mp4",
        width=320,
        height=180,
        fps=10,
        duration_seconds=2.0,
    )
    meta = probe_video(video_path)

    token = CancellationToken()
    token.cancel()
    with pytest.raises(TaskCancelledError):
        extract_analysis_frames(meta, fps=4.0, cancel_token=token)

    out_root = tmp_path / "CharacterFrames"
    specs = [
        ExportFrameSpec(
            timestamp_seconds=0.25,
            face_angle="front",
            shot_type="close",
            quality_score=0.8,
        )
    ]
    with pytest.raises(TaskCancelledError):
        export_selected_frames(meta, specs, out_root, cancel_token=token)

    # No partial export subdir should exist
    assert not out_root.exists() or list(out_root.iterdir()) == []


def test_task_temp_dir_and_stale_cleanup(tmp_path: Path) -> None:
    temp_root = tmp_path / "temp"
    with TaskTempDir(temp_root) as work_dir:
        marker = work_dir / "intermediate.bin"
        marker.write_bytes(b"123")
        assert marker.exists()
    assert not work_dir.exists()

    # Simulate leftover stale temp dir
    stale = temp_root / "task_deadbeef01"
    stale.mkdir(parents=True)
    (stale / "leftover.png").write_bytes(b"abc")
    removed = cleanup_stale_temp_dirs(temp_root)
    assert removed == 1
    assert not stale.exists()


def test_filename_builder_and_real_sample_video(tmp_path: Path) -> None:
    name = build_frame_filename(
        "测试:视频/01",
        3,
        ExportFrameSpec(
            timestamp_seconds=14.875,
            face_angle="right_profile",
            shot_type="full",
            quality_score=0.9,
        ),
    )
    assert name == "测试_视频_01_03_right_profile_full_14.875s.png"

    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")
    if sample.exists():
        meta = probe_video(sample)
        frames = extract_analysis_frames(meta, fps=4.0, max_side=1280)
        assert len(frames) >= 35
        res = export_selected_frames(
            meta,
            [
                ExportFrameSpec(frames[2].timestamp_seconds, "front", "medium", 0.9),
                ExportFrameSpec(frames[15].timestamp_seconds, "left_45", "close", 0.85),
                ExportFrameSpec(frames[30].timestamp_seconds, "right_45", "full", 0.82),
            ],
            tmp_path / "CharacterFrames",
        )
        assert len(res.exported_files) == 3
        with Image.open(res.exported_files[0]) as im:
            assert im.size == (meta.display_width, meta.display_height)
