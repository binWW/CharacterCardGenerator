"""Unit and E2E tests for FastStart.bat and headless one-step fast export CLI."""

from __future__ import annotations

from pathlib import Path

from charframes.cli_fast import parse_fast_args, run_fast_export
from charframes.config import AppPaths, AppSettings, GoogleDriveSyncSettings
from charframes.export import GoogleDriveSyncStatus


def test_batch_scripts_are_strict_crlf_and_pure_ascii() -> None:
    for bat_name in ("start.bat", "FastStart.bat"):
        bat_path = Path(bat_name)
        assert bat_path.exists(), f"{bat_name} missing"
        raw = bat_path.read_bytes()
        assert raw.isascii(), f"{bat_name} must be pure ASCII for Windows cmd.exe compatibility"
        # Every LF must be preceded by CR
        assert raw.count(b"\r\n") == raw.count(b"\n") > 0


def test_parse_fast_args_single_and_multiple() -> None:
    args = parse_fast_args(
        ["--output-dir", r"D:\proj\CharacterFrames", "--open-dir", "a.mp4", "b.mov"]
    )
    assert args.videos == ["a.mp4", "b.mov"]
    assert args.output_dir == Path(r"D:\proj\CharacterFrames")
    assert args.open_dir is True
    assert args.count is None


def test_run_fast_export_rejects_invalid_video(tmp_path: Path) -> None:
    paths = AppPaths(
        tmp_path,
        tmp_path / "config",
        tmp_path / "models",
        tmp_path / "logs",
        tmp_path / "temp",
    )
    paths.ensure_dirs()
    outcome = run_fast_export(
        video_path=tmp_path / "missing.mp4",
        output_root_dir=tmp_path / "CharacterFrames",
        paths=paths,
        settings=AppSettings(),
    )
    assert not outcome.success
    assert outcome.export_result is None
    assert "未找到" in outcome.error_message


def test_run_fast_export_end_to_end_with_gdrive_success_and_nonfatal_failure(
    tmp_path: Path,
) -> None:
    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")
    models_dir = Path("models").resolve()
    if not sample.exists() or not (models_dir / "yolo11s-pose.pt").exists():
        return

    paths = AppPaths(
        base_dir=tmp_path,
        config_dir=tmp_path / "config",
        models_dir=models_dir,
        logs_dir=tmp_path / "logs",
        temp_root_dir=tmp_path / "temp",
    )
    paths.ensure_dirs()

    # Case 1: Google Drive available -> local export + cloud copy both succeed
    fake_drive = tmp_path / "GDrive"
    fake_drive.mkdir()
    settings_ok = AppSettings()
    settings_ok.gdrive_sync = GoogleDriveSyncSettings(enabled=True, drive_path=str(fake_drive))

    logs_ok: list[str] = []
    out_root = tmp_path / "ProjectCharacterFrames"
    res_ok = run_fast_export(
        video_path=sample,
        output_root_dir=out_root,
        paths=paths,
        settings=settings_ok,
        status_cb=logs_ok.append,
    )
    assert res_ok.success
    assert res_ok.export_result is not None
    assert res_ok.export_result.output_dir.parent == out_root
    assert 3 <= len(res_ok.export_result.exported_files) <= 6
    assert res_ok.export_result.gdrive_sync is not None
    assert res_ok.export_result.gdrive_sync.status == GoogleDriveSyncStatus.SUCCESS
    assert res_ok.export_result.gdrive_sync.target_dir is not None
    assert res_ok.export_result.gdrive_sync.target_dir.exists()

    # Case 2: Google Drive missing/offline -> local export STILL succeeds with warning!
    settings_fail_drive = AppSettings()
    settings_fail_drive.gdrive_sync = GoogleDriveSyncSettings(
        enabled=True,
        drive_path=str(tmp_path / "DisconnectedDrive"),
    )
    logs_warn: list[str] = []
    res_warn = run_fast_export(
        video_path=sample,
        output_root_dir=out_root,
        paths=paths,
        settings=settings_fail_drive,
        status_cb=logs_warn.append,
    )
    assert res_warn.success
    assert res_warn.export_result is not None
    assert res_warn.export_result.gdrive_sync is not None
    assert res_warn.export_result.gdrive_sync.status == GoogleDriveSyncStatus.FAILED
    assert any("同步 Google Drive 失败" in line for line in logs_warn)
