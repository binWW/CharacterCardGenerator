"""Best-effort single-attempt copy of exported results to a locally mounted Google Drive."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from charframes.config.settings import GoogleDriveSyncSettings

logger = logging.getLogger("charframes.export.gdrive_sync")


class GoogleDriveSyncStatus(str, Enum):
    DISABLED = "disabled"
    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True)
class GoogleDriveSyncResult:
    """Outcome of syncing an export directory to Google Drive (never fails local export)."""

    status: GoogleDriveSyncStatus
    target_dir: Path | None = None
    copied_files: int = 0
    error_message: str = ""


def _build_unique_dest_dir(base_parent: Path, folder_name: str) -> Path:
    candidate = base_parent / folder_name
    suffix = 1
    while candidate.exists():
        candidate = base_parent / f"{folder_name}_{suffix}"
        suffix += 1
    return candidate


def sync_export_to_gdrive(
    local_export_dir: Path,
    sync_settings: GoogleDriveSyncSettings | None,
) -> GoogleDriveSyncResult:
    """Copy a completed local export folder to Google Drive in a single attempt (no retry).

    Any filesystem, mount, permission, or network error is caught and reported via
    GoogleDriveSyncResult(status=FAILED) so local export always remains successful.
    """
    if sync_settings is None or not sync_settings.enabled:
        return GoogleDriveSyncResult(status=GoogleDriveSyncStatus.DISABLED)

    raw_drive = (sync_settings.drive_path or "").strip()
    if not raw_drive:
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.FAILED,
            error_message="未配置 Google Drive 目录路径。",
        )

    drive_root = Path(raw_drive)
    try:
        if not drive_root.exists() or not drive_root.is_dir():
            return GoogleDriveSyncResult(
                status=GoogleDriveSyncStatus.FAILED,
                error_message=(
                    f"未检测到 Google Drive 目录（{drive_root}），"
                    "请确认共享盘已挂载且网络连接正常。"
                ),
            )

        subdir_name = (sync_settings.subdir_name or "CharacterFrames").strip()
        target_parent = drive_root / subdir_name if subdir_name else drive_root

        # If user already exported directly inside the exact same target folder, skip copy cleanly
        try:
            if local_export_dir.resolve().parent == target_parent.resolve():
                file_count = sum(1 for p in local_export_dir.iterdir() if p.is_file())
                return GoogleDriveSyncResult(
                    status=GoogleDriveSyncStatus.SUCCESS,
                    target_dir=local_export_dir,
                    copied_files=file_count,
                )
        except OSError:
            pass

        target_parent.mkdir(parents=True, exist_ok=True)
        dest_dir = _build_unique_dest_dir(target_parent, local_export_dir.name)
        dest_dir.mkdir(parents=True, exist_ok=False)

        copied = 0
        try:
            for item in sorted(local_export_dir.iterdir()):
                if item.is_file():
                    shutil.copy2(item, dest_dir / item.name)
                    copied += 1
        except Exception as exc:
            # No retry; best-effort cleanup of incomplete remote copy
            logger.warning("Google Drive sync failed while copying to %s: %s", dest_dir, exc)
            try:
                shutil.rmtree(dest_dir, ignore_errors=True)
            except Exception:
                pass
            return GoogleDriveSyncResult(
                status=GoogleDriveSyncStatus.FAILED,
                target_dir=dest_dir,
                error_message=f"复制到 Google Drive 失败：{exc}",
            )

        logger.info("Synced %d files to Google Drive -> %s", copied, dest_dir)
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.SUCCESS,
            target_dir=dest_dir,
            copied_files=copied,
        )
    except Exception as exc:
        logger.warning("Google Drive sync failed (%s): %s", drive_root, exc)
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.FAILED,
            error_message=f"同步到 Google Drive 失败：{exc}",
        )


def sync_files_to_gdrive(
    files: list[Path],
    folder_name: str,
    sync_settings: GoogleDriveSyncSettings | None,
    existing_target_dir: Path | None = None,
) -> GoogleDriveSyncResult:
    """Copy a list of local files into a Google Drive subfolder in a single attempt (no retry).

    When existing_target_dir is provided and still exists, copies directly into that same
    folder so source videos and subsequent analysis results stay grouped together.
    """
    if sync_settings is None or not sync_settings.enabled:
        return GoogleDriveSyncResult(status=GoogleDriveSyncStatus.DISABLED)

    valid_files = [Path(f) for f in files if Path(f).is_file()]
    if not valid_files:
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.FAILED,
            error_message="没有可同步到 Google Drive 的文件。",
        )

    raw_drive = (sync_settings.drive_path or "").strip()
    if not raw_drive:
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.FAILED,
            error_message="未配置 Google Drive 目录路径。",
        )

    drive_root = Path(raw_drive)
    try:
        if not drive_root.exists() or not drive_root.is_dir():
            return GoogleDriveSyncResult(
                status=GoogleDriveSyncStatus.FAILED,
                error_message=(
                    f"未检测到 Google Drive 目录（{drive_root}），"
                    "请确认共享盘已挂载且网络连接正常。"
                ),
            )

        if existing_target_dir is not None and existing_target_dir.exists():
            dest_dir = existing_target_dir
        else:
            subdir_name = (sync_settings.subdir_name or "CharacterFrames").strip()
            target_parent = drive_root / subdir_name if subdir_name else drive_root
            target_parent.mkdir(parents=True, exist_ok=True)
            dest_dir = _build_unique_dest_dir(target_parent, folder_name)
            dest_dir.mkdir(parents=True, exist_ok=False)

        copied = 0
        for item in valid_files:
            shutil.copy2(item, dest_dir / item.name)
            copied += 1

        logger.info("Synced %d files to Google Drive -> %s", copied, dest_dir)
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.SUCCESS,
            target_dir=dest_dir,
            copied_files=copied,
        )
    except Exception as exc:
        logger.warning("Google Drive sync failed (%s): %s", drive_root, exc)
        return GoogleDriveSyncResult(
            status=GoogleDriveSyncStatus.FAILED,
            error_message=f"同步 Google Drive 失败：{exc}",
        )

