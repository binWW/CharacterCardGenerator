"""Application local directories: config, models, logs, and task temp storage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from charframes import APP_NAME


@dataclass(frozen=True)
class AppPaths:
    """Resolved local filesystem paths used by the application."""

    base_dir: Path
    config_dir: Path
    models_dir: Path
    logs_dir: Path
    temp_root_dir: Path

    @property
    def settings_file(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def downloads_dir(self) -> Path:
        return self.base_dir / "downloads"

    def ensure_dirs(self) -> None:
        """Create all required local directories if they do not exist."""
        for directory in (
            self.base_dir,
            self.config_dir,
            self.models_dir,
            self.logs_dir,
            self.temp_root_dir,
            self.downloads_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_app_paths(base_dir: Path | None = None) -> AppPaths:
    """Resolve application paths on Windows (defaulting to %LOCALAPPDATA%\\CharacterFrames)."""
    if base_dir is not None:
        root = Path(base_dir).resolve()
    elif env_dir := os.environ.get("CHARFRAMES_DATA_DIR"):
        root = Path(env_dir).resolve()
    else:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            root = Path(local_app_data) / APP_NAME
        else:
            root = Path.home() / ".local" / "share" / APP_NAME

    paths = AppPaths(
        base_dir=root,
        config_dir=root / "config",
        models_dir=root / "models",
        logs_dir=root / "logs",
        temp_root_dir=root / "temp",
    )
    paths.ensure_dirs()
    return paths
