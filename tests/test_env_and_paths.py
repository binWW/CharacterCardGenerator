"""Stage 0 unit tests for local paths, settings persistence, and environment checks."""

from __future__ import annotations

from pathlib import Path

from charframes.config.paths import get_app_paths
from charframes.config.settings import load_settings, save_settings
from charframes.core.env_check import CheckStatus, run_environment_checks
from charframes.core.logging_setup import setup_logging
from charframes.ui.views.env_check_view import build_env_check_view


def test_app_paths_created_under_custom_base(tmp_path: Path) -> None:
    paths = get_app_paths(base_dir=tmp_path / "cf_data")
    assert paths.base_dir.is_dir()
    assert paths.config_dir.is_dir()
    assert paths.models_dir.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.temp_root_dir.is_dir()


def test_settings_roundtrip(tmp_path: Path) -> None:
    settings_file = tmp_path / "config" / "settings.json"
    loaded = load_settings(settings_file)
    assert settings_file.exists()
    assert loaded.quality_preset == "balanced"
    assert loaded.video_limits.max_duration_seconds == 30.0
    assert loaded.video_limits.max_file_size_mb == 200.0
    assert loaded.output_rules.default_count == 6
    assert loaded.output_rules.export_metadata_json is True

    loaded.output_rules.default_count = 8
    save_settings(loaded, settings_file)
    reloaded = load_settings(settings_file)
    assert reloaded.output_rules.default_count == 8


def test_logging_creates_local_file(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    logger = setup_logging(logs_dir)
    logger.info("Stage 0 local log check")
    assert (logs_dir / "charframes.log").exists()


def test_environment_checks_run_offline(tmp_path: Path) -> None:
    paths = get_app_paths(base_dir=tmp_path / "cf_env")
    report = run_environment_checks(paths)
    assert len(report.items) >= 5
    python_item = next(item for item in report.items if "Python" in item.name)
    assert python_item.status == CheckStatus.OK
    dir_item = next(item for item in report.items if "本地数据目录" in item.name)
    assert dir_item.status == CheckStatus.OK


def test_env_check_view_builds(tmp_path: Path) -> None:
    class _DummyPage:
        def update(self) -> None:
            pass

    paths = get_app_paths(base_dir=tmp_path / "cf_ui")
    settings = load_settings(paths.settings_file)
    view = build_env_check_view(_DummyPage(), paths, settings)  # type: ignore[arg-type]
    assert view is not None

