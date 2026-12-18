"""Stage 1 unit tests for video probing, rotation metadata, validation rules, and Import UI."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

from charframes.config.settings import AppSettings
from charframes.ui.views.import_view import build_import_view
from charframes.video import (
    VideoOrientation,
    normalize_rotation,
    probe_video,
    validate_video,
)


def _create_test_video(
    output_path: Path,
    width: int = 320,
    height: int = 180,
    fps: int = 10,
    duration_seconds: float = 2.0,
    rotation: int | None = None,
) -> Path:
    """Generate a lightweight synthetic MP4 video using PyAV."""
    total_frames = max(1, int(round(fps * duration_seconds)))
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        if rotation is not None:
            stream.set_display_rotation(rotation)

        img = np.zeros((height, width, 3), dtype=np.uint8)
        for i in range(total_frames):
            img[:, :, 0] = (i * 15) % 256
            img[:, :, 1] = 80
            img[:, :, 2] = 160
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

    return output_path


def test_normalize_rotation_variants() -> None:
    assert normalize_rotation(None) == 0
    assert normalize_rotation(0) == 0
    assert normalize_rotation(90) == 90
    assert normalize_rotation(-90) == 270
    assert normalize_rotation(180) == 180
    assert normalize_rotation(-180) == 180
    assert normalize_rotation(270) == 270
    assert normalize_rotation(360) == 0


def test_probe_and_validate_landscape_video(tmp_path: Path) -> None:
    video_path = _create_test_video(
        tmp_path / "landscape.mp4",
        width=320,
        height=180,
        fps=10,
        duration_seconds=2.0,
    )
    settings = AppSettings()

    result = validate_video(video_path, settings)
    assert result.is_valid
    assert result.errors == []
    assert result.metadata is not None
    assert result.metadata.display_width == 320
    assert result.metadata.display_height == 180
    assert result.metadata.orientation == VideoOrientation.LANDSCAPE
    assert 1.5 <= result.metadata.duration_seconds <= 2.5
    assert result.default_output_dir == tmp_path / "CharacterFrames"


def test_probe_and_validate_portrait_video(tmp_path: Path) -> None:
    video_path = _create_test_video(
        tmp_path / "portrait.mp4",
        width=180,
        height=320,
        fps=10,
        duration_seconds=1.5,
    )
    settings = AppSettings()

    result = validate_video(video_path, settings)
    assert result.is_valid
    assert result.metadata is not None
    assert result.metadata.display_width == 180
    assert result.metadata.display_height == 320
    assert result.metadata.orientation == VideoOrientation.PORTRAIT


def test_probe_handles_mobile_rotation_metadata(tmp_path: Path) -> None:
    # Coded 320x180 with 90-degree display rotation -> displayed as 180x320 portrait
    video_path = _create_test_video(
        tmp_path / "rotated_mobile.mp4",
        width=320,
        height=180,
        fps=10,
        duration_seconds=1.5,
        rotation=90,
    )
    meta = probe_video(video_path)
    assert meta.coded_width == 320
    assert meta.coded_height == 180
    assert meta.rotation in (90, 270)
    assert meta.display_width == 180
    assert meta.display_height == 320
    assert meta.orientation == VideoOrientation.PORTRAIT


def test_validate_rejects_over_30_seconds(tmp_path: Path) -> None:
    video_path = _create_test_video(
        tmp_path / "too_long.mp4",
        width=160,
        height=90,
        fps=2,
        duration_seconds=32.0,
    )
    settings = AppSettings()

    result = validate_video(video_path, settings)
    assert not result.is_valid
    assert any(issue.code == "DURATION_TOO_LONG" for issue in result.errors)


def test_validate_rejects_unsupported_format(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not a video", encoding="utf-8")

    result = validate_video(bad_file, AppSettings())
    assert not result.is_valid
    assert any(issue.code == "UNSUPPORTED_FORMAT" for issue in result.errors)


def test_validate_rejects_corrupted_video(tmp_path: Path) -> None:
    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"this is definitely not valid mp4 data" * 20)

    result = validate_video(corrupt_file, AppSettings())
    assert not result.is_valid
    assert any(issue.code == "UNDECODABLE" for issue in result.errors)


def test_validate_rejects_file_too_large(tmp_path: Path) -> None:
    video_path = _create_test_video(
        tmp_path / "sample.mp4",
        width=160,
        height=90,
        fps=5,
        duration_seconds=1.0,
    )
    settings = AppSettings()
    settings.video_limits.max_file_size_mb = 0.0001  # Force size limit failure

    result = validate_video(video_path, settings)
    assert not result.is_valid
    assert any(issue.code == "FILE_TOO_LARGE" for issue in result.errors)


def test_validate_rejects_missing_file(tmp_path: Path) -> None:
    result = validate_video(tmp_path / "does_not_exist.mp4", AppSettings())
    assert not result.is_valid
    assert any(issue.code == "FILE_NOT_FOUND" for issue in result.errors)


def test_import_view_builds() -> None:
    class _DummyPage:
        def __init__(self) -> None:
            self.services: list = []

        def update(self) -> None:
            pass

    page = _DummyPage()
    view = build_import_view(page, AppSettings(), cuda_available=True)  # type: ignore[arg-type]
    assert view is not None
    assert len(page.services) == 1
