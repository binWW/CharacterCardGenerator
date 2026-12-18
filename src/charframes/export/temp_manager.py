"""Task-scoped temporary directory management with guaranteed cleanup."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

logger = logging.getLogger("charframes.export.temp_manager")


class TaskTempDir:
    """Context manager for a single analysis/export task's temporary working directory."""

    def __init__(self, temp_root_dir: Path, prefix: str = "task") -> None:
        self.temp_root_dir = Path(temp_root_dir)
        self.temp_root_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.temp_root_dir / f"{prefix}_{uuid.uuid4().hex[:10]}"
        self._cleaned = False

    def create(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        return self.path

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        if self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
            logger.debug("Cleaned up task temp directory: %s", self.path)

    def __enter__(self) -> Path:
        return self.create()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


def cleanup_stale_temp_dirs(temp_root_dir: Path) -> int:
    """Remove leftover task_* directories from previous unexpected exits."""
    root = Path(temp_root_dir)
    if not root.exists():
        return 0
    removed = 0
    for entry in root.iterdir():
        if entry.is_dir() and entry.name.startswith("task_"):
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
    if removed:
        logger.info("Cleaned up %d stale temp directories under %s", removed, root)
    return removed
