"""Unit tests for non-fatal, single-attempt local Google Drive sync after export."""

from __future__ import annotations

import shutil
from pathlib import Path

import av
import numpy as np
import pytest

from charframes.config import GoogleDriveSyncSettings, load_settings, save_settings
from charframes.export import (
    ExportFrameSpec,
    ExportResult,
    GoogleDriveSyncResult,
    GoogleDriveSyncStatus,
    export_selected_frames,
    sync_export_to_gdrive,
)
from charframes.ui.views import build_complete_view
from charframes.video import probe_video


def _make_tiny_video(path: Path) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.cctx.width = 160
        stream.cctx.height = 90
        stream.cctx.pix_fmt = "yuv420p"
        img = np.full((90, 160, 3), 140, dtype=np.uint8)
        for _ in range(10):
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def test_gdrive_settings_default_and_roundtrip(tmp_path: Path) -> None:
    cfg = tmp_path / "settings.json"
    loaded = load_settings(cfg)
    assert loaded.gdrive_sync.enabled is True
    assert loaded.gdrive_sync.drive_path == r"G:\我的云端硬盘"
    assert loaded.gdrive_sync.subdir_name == "CharacterFrames"

    loaded.gdrive_sync.enabled = False
    loaded.gdrive_sync.drive_path = r"H:\MyDrive"
    save_settings(loaded, cfg)
    reloaded = load_settings(cfg)
    assert reloaded.gdrive_sync.enabled is False
    assert reloaded.gdrive_sync.drive_path == r"H:\MyDrive"


def test_gdrive_sync_success_and_disabled(tmp_path: Path) -> None:
    local_dir = tmp_path / "local" / "demo_20261218_210000"
    local_dir.mkdir(parents=True)
    (local_dir / "demo_01_front_medium_01.000s.png").write_bytes(b"png-bytes-1")
    (local_dir / "metadata.json").write_text('{"output_count": 1}', encoding="utf-8")

    fake_drive = tmp_path / "GDrive"
    fake_drive.mkdir()

    # Disabled -> no-op
    res_off = sync_export_to_gdrive(
        local_dir,
        GoogleDriveSyncSettings(enabled=False, drive_path=str(fake_drive)),
    )
    assert res_off.status == GoogleDriveSyncStatus.DISABLED
    assert list(fake_drive.iterdir()) == []

    # Enabled -> copies into <drive>/CharacterFrames/<export_folder>
    res_ok = sync_export_to_gdrive(
        local_dir,
        GoogleDriveSyncSettings(enabled=True, drive_path=str(fake_drive)),
    )
    assert res_ok.status == GoogleDriveSyncStatus.SUCCESS
    assert res_ok.copied_files == 2
    assert res_ok.target_dir is not None
    assert (res_ok.target_dir / "demo_01_front_medium_01.000s.png").read_bytes() == b"png-bytes-1"
    assert (res_ok.target_dir / "metadata.json").exists()


def test_gdrive_sync_failure_does_not_retry_and_does_not_fail_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = _make_tiny_video(tmp_path / "clip.mp4")
    meta = probe_video(video_path)
    specs = [ExportFrameSpec(0.2, "front", "medium", 0.9)]

    # Case 1: unmounted / nonexistent drive path -> export still succeeds!
    missing_drive = tmp_path / "MissingGDrive"
    exp1 = export_selected_frames(
        meta,
        specs,
        tmp_path / "out1",
        gdrive_sync_settings=GoogleDriveSyncSettings(enabled=True, drive_path=str(missing_drive)),
    )
    assert len(exp1.exported_files) == 1
    assert exp1.exported_files[0].exists()
    assert exp1.metadata_path is not None and exp1.metadata_path.exists()
    assert exp1.gdrive_sync is not None
    assert exp1.gdrive_sync.status == GoogleDriveSyncStatus.FAILED
    assert "未检测到 Google Drive 目录" in exp1.gdrive_sync.error_message

    # Case 2: I/O error mid-copy -> attempted strictly once (no retry), export still succeeds!
    existing_drive = tmp_path / "BrokenGDrive"
    existing_drive.mkdir()
    call_count = 0

    def _failing_copy2(src, dst, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        raise OSError("Simulated network disconnect on Google Drive mount")

    monkeypatch.setattr(shutil, "copy2", _failing_copy2)

    exp2 = export_selected_frames(
        meta,
        specs,
        tmp_path / "out2",
        gdrive_sync_settings=GoogleDriveSyncSettings(enabled=True, drive_path=str(existing_drive)),
    )
    assert call_count == 1  # Strictly no retry
    assert len(exp2.exported_files) == 1 and exp2.exported_files[0].exists()
    assert exp2.gdrive_sync is not None
    assert exp2.gdrive_sync.status == GoogleDriveSyncStatus.FAILED
    assert "Simulated network disconnect" in exp2.gdrive_sync.error_message


def test_complete_view_renders_all_gdrive_sync_states(tmp_path: Path) -> None:
    for sync_res in (
        GoogleDriveSyncResult(GoogleDriveSyncStatus.SUCCESS, tmp_path / "gdrive", 3),
        GoogleDriveSyncResult(GoogleDriveSyncStatus.FAILED, None, 0, "网络断开"),
        GoogleDriveSyncResult(GoogleDriveSyncStatus.DISABLED),
    ):
        view = build_complete_view(
            ExportResult(
                output_dir=tmp_path / "local",
                exported_files=[tmp_path / "a.png"],
                metadata_path=tmp_path / "metadata.json",
                gdrive_sync=sync_res,
            ),
            on_reanalyze=lambda: None,
            on_import_new=lambda: None,
        )
        assert view is not None
