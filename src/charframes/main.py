"""Application launcher for CharacterFrames (supports drag-and-drop onto start.bat)."""

from __future__ import annotations

import argparse
from pathlib import Path

import flet as ft

from charframes.ui import run_app


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional dropped video path and auto-start behavior."""
    parser = argparse.ArgumentParser(
        prog="charframes",
        description="短视频人物关键帧提取工具（本地离线 Windows 桌面应用）",
    )
    parser.add_argument(
        "video_path",
        nargs="?",
        default=None,
        help="可选：直接拖放到 start.bat 或命令行的视频文件路径",
    )
    parser.add_argument(
        "--no-auto",
        action="store_true",
        help="载入视频后停留在导入页，不自动开始分析",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_cli_args(argv)
    initial_video = Path(args.video_path) if args.video_path else None
    auto_start = initial_video is not None and not args.no_auto

    def _entry(page: ft.Page) -> None:
        run_app(page, initial_video_path=initial_video, auto_start=auto_start)

    ft.run(_entry)


if __name__ == "__main__":
    main()
