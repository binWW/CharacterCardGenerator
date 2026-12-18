"""Stage 7 exception, boundary, multi-container, 4K, rotation, and CLI drag-drop tests."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from charframes.config import AppPaths, AppSettings
from charframes.core.pipeline import run_analysis_pipeline
from charframes.export import ExportFrameSpec, export_selected_frames
from charframes.main import parse_cli_args
from charframes.scoring import score_frame
from charframes.ui.views import build_import_view
from charframes.video import (
    ExtractedFrame,
    VideoOrientation,
    decode_original_frame_at,
    extract_analysis_frames,
    probe_video,
    validate_video,
)
from charframes.vision import FaceDetection, FrameAnalysis, PersonDetection


def _synth_video(
    path: Path,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
    duration_seconds: float = 1.5,
    codec: str = "mpeg4",
    rotation: int | None = None,
    fill_rgb: tuple[int, int, int] = (90, 120, 150),
) -> Path:
    total = max(1, int(round(fps * duration_seconds)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        if rotation is not None:
            stream.set_display_rotation(rotation)
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :] = fill_rgb
        for i in range(total):
            # Subtle per-frame pixel variation so frames are valid video packets
            img[0:4, 0:4, 0] = (i * 13) % 255
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_30s_exact_boundary_and_over_limit(tmp_path: Path) -> None:
    settings = AppSettings()
    ok_30s = _synth_video(
        tmp_path / "exact_30s.mp4",
        width=160,
        height=90,
        fps=2,
        duration_seconds=30.0,
    )
    res_ok = validate_video(ok_30s, settings)
    assert res_ok.is_valid
    assert res_ok.metadata is not None
    assert res_ok.metadata.duration_seconds <= 30.0

    bad_31s = _synth_video(
        tmp_path / "over_31s.mp4",
        width=160,
        height=90,
        fps=2,
        duration_seconds=31.0,
    )
    res_bad = validate_video(bad_31s, settings)
    assert not res_bad.is_valid
    assert any(e.code == "DURATION_TOO_LONG" for e in res_bad.errors)


def test_4k_video_scales_for_analysis_and_exports_native_4k(tmp_path: Path) -> None:
    video_4k = _synth_video(
        tmp_path / "uhd_4k.mp4",
        width=3840,
        height=2160,
        fps=4,
        duration_seconds=0.75,
    )
    meta = probe_video(video_4k)
    assert (meta.display_width, meta.display_height) == (3840, 2160)

    frames = extract_analysis_frames(meta, fps=4.0, max_side=1280)
    assert len(frames) >= 2
    assert frames[0].image_rgb.shape == (720, 1280, 3)

    exp = export_selected_frames(
        meta,
        [ExportFrameSpec(frames[0].timestamp_seconds, "front", "full", 0.9)],
        tmp_path / "CharacterFrames",
    )
    with Image.open(exp.exported_files[0]) as im:
        assert im.size == (3840, 2160)


@pytest.mark.parametrize(
    ("rotation", "expected_size", "expected_orientation"),
    [
        (0, (320, 180), VideoOrientation.LANDSCAPE),
        (90, (180, 320), VideoOrientation.PORTRAIT),
        (180, (320, 180), VideoOrientation.LANDSCAPE),
        (270, (180, 320), VideoOrientation.PORTRAIT),
    ],
)
def test_all_rotation_angles_probe_and_decode_upright(
    tmp_path: Path,
    rotation: int,
    expected_size: tuple[int, int],
    expected_orientation: VideoOrientation,
) -> None:
    vid = _synth_video(
        tmp_path / f"rot_{rotation}.mp4",
        width=320,
        height=180,
        fps=8,
        duration_seconds=1.0,
        rotation=rotation if rotation else None,
    )
    meta = probe_video(vid)
    assert (meta.display_width, meta.display_height) == expected_size
    assert meta.orientation == expected_orientation

    rgb = decode_original_frame_at(meta, 0.25)
    assert (rgb.shape[1], rgb.shape[0]) == expected_size


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".avi", ".mkv"])
def test_multiple_supported_containers(tmp_path: Path, ext: str) -> None:
    vid = _synth_video(
        tmp_path / f"container_test{ext}",
        width=240,
        height=160,
        fps=8,
        duration_seconds=1.0,
    )
    res = validate_video(vid, AppSettings())
    assert res.is_valid
    assert res.metadata is not None


def test_empty_corrupted_and_truncated_files_rejected_cleanly(tmp_path: Path) -> None:
    settings = AppSettings()

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    res_empty = validate_video(empty_file, settings)
    assert not res_empty.is_valid
    assert any(e.code == "EMPTY_FILE" for e in res_empty.errors)

    valid_src = _synth_video(
        tmp_path / "good.mp4",
        width=160,
        height=90,
        fps=8,
        duration_seconds=1.0,
    )
    truncated = tmp_path / "truncated.mp4"
    truncated.write_bytes(valid_src.read_bytes()[:64])
    res_trunc = validate_video(truncated, settings)
    assert not res_trunc.is_valid
    assert any(e.code == "UNDECODABLE" for e in res_trunc.errors)


def test_extreme_dark_and_overexposed_frames_penalized() -> None:
    settings = AppSettings()
    person = PersonDetection(
        bbox_xyxy=(40.0, 20.0, 260.0, 440.0),
        confidence=0.9,
        area_ratio=0.5,
        keypoints=np.ones((17, 3), dtype=np.float32),
    )
    face = FaceDetection(
        bbox_xyxy=(100.0, 40.0, 200.0, 160.0),
        width_px=100.0,
        height_px=120.0,
        landmarks_2d=np.zeros((468, 2), dtype=np.float32),
        yaw_deg=0.0,
        confidence=1.0,
    )
    analysis = FrameAnalysis(0, 0.5, 320, 480, 1, person, face, True)

    black_img = np.full((480, 320, 3), 5, dtype=np.uint8)
    white_img = np.full((480, 320, 3), 252, dtype=np.uint8)

    dark_cand = score_frame(ExtractedFrame(0, 0.5, 0, black_img, 320, 480), analysis, settings)
    bright_cand = score_frame(ExtractedFrame(1, 1.0, 1, white_img, 320, 480), analysis, settings)

    assert "underexposed" in dark_cand.quality.penalty_reasons
    assert not dark_cand.is_qualified
    assert "overexposed" in bright_cand.quality.penalty_reasons
    assert not bright_cand.is_qualified


def test_empty_scene_video_fails_gracefully_with_no_person(tmp_path: Path) -> None:
    models_dir = Path("models").resolve()
    if not (models_dir / "yolo11s-pose.pt").exists():
        return

    empty_scene = _synth_video(
        tmp_path / "no_person.mp4",
        width=320,
        height=240,
        fps=8,
        duration_seconds=1.5,
        fill_rgb=(70, 110, 140),
    )
    paths = AppPaths(
        base_dir=tmp_path,
        config_dir=tmp_path / "config",
        models_dir=models_dir,
        logs_dir=tmp_path / "logs",
        temp_root_dir=tmp_path / "temp",
    )
    paths.ensure_dirs()
    meta = probe_video(empty_scene)

    result = run_analysis_pipeline(meta, tmp_path / "out", 6, paths, AppSettings())
    assert not result.selection.success
    assert "未检测到可识别主体人物" in result.selection.failure_message
    assert result.selected_previews == []
    assert list(paths.temp_root_dir.iterdir()) == []


def test_cli_args_and_preload_import_view(tmp_path: Path) -> None:
    args_empty = parse_cli_args([])
    assert args_empty.video_path is None
    assert args_empty.no_auto is False

    args_dropped = parse_cli_args([r"D:\测试目录\my video.mp4"])
    assert args_dropped.video_path == r"D:\测试目录\my video.mp4"
    assert args_dropped.no_auto is False

    args_no_auto = parse_cli_args([r"D:\clip.mp4", "--no-auto"])
    assert args_no_auto.no_auto is True

    class _DummyPage:
        def __init__(self) -> None:
            self.services: list = []

        def update(self) -> None:
            pass

    # Preloading a nonexistent file displays error cleanly without raising
    view = build_import_view(
        _DummyPage(),  # type: ignore[arg-type]
        AppSettings(),
        cuda_available=True,
        initial_video_path=tmp_path / "missing.mp4",
    )
    assert view is not None
