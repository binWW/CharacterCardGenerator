"""External downloader adapters using local DouK-Downloader V5.8 and XHS-Downloader V2.9."""

from __future__ import annotations

import atexit
import logging
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx

from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.export.exporter import sanitize_filename_part
from charframes.video.downloader import DownloadError, extract_http_url

logger = logging.getLogger("charframes.server.platform_fetcher")

_DETAIL_ID_RE = re.compile(r"(?:/video/|/note/|modal_id=|aweme_id=)(\d{15,25})")
_GENERIC_ID_RE = re.compile(r"(\d{15,25})")
_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".heic")

_DOUYIN_REFERER = "https://www.douyin.com/"
_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
)


class PlatformFetchError(RuntimeError):
    """User-facing error raised when DouK-Downloader or XHS-Downloader fails."""


@dataclass(frozen=True)
class FetchedVideo:
    """Result returned by DouK-Downloader / XHS-Downloader adapters."""

    platform: str  # douyin | xiaohongshu
    source_url: str
    title: str
    file_path: Path


def detect_platform_and_url(raw_text: str) -> tuple[str, str]:
    """Extract URL from share text and classify as 'douyin' or 'xiaohongshu'."""
    try:
        url = extract_http_url(raw_text)
    except DownloadError as exc:
        raise PlatformFetchError(str(exc)) from exc

    host = (urlparse(url).hostname or "").lower()
    if any(dom in host for dom in ("douyin.com", "iesdouyin.com")):
        return "douyin", url
    if any(dom in host for dom in ("xiaohongshu.com", "xhslink.com")):
        return "xiaohongshu", url

    raise PlatformFetchError(
        "当前局域网服务仅支持抖音（douyin.com / v.douyin.com）"
        "与小红书（xiaohongshu.com / xhslink.com）视频链接或分享文案。"
    )


def _extract_douyin_detail_id(text: str) -> str | None:
    m = _DETAIL_ID_RE.search(text)
    if m:
        return m.group(1)
    m2 = _GENERIC_ID_RE.search(text)
    return m2.group(1) if m2 else None


def _creation_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


class DouKDownloaderAdapter:
    """Adapter calling local DouK-Downloader V5.8 Web API on http://127.0.0.1:5555."""

    def __init__(
        self,
        exe_path: Path,
        api_base_url: str = "http://127.0.0.1:5555",
        startup_timeout: float = 25.0,
    ) -> None:
        self.exe_path = Path(exe_path)
        self.api_base_url = api_base_url.rstrip("/")
        self.startup_timeout = startup_timeout
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        atexit.register(self.shutdown)

    def _is_api_online(self) -> bool:
        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                r = client.get(f"{self.api_base_url}/docs")
                return r.status_code < 500
        except Exception:
            return False

    def ensure_running(self, progress_cb: Callable[[str, float], None] | None = None) -> None:
        """Ensure local DouK-Downloader Web API (port 5555) is reachable."""
        if self._is_api_online():
            return

        with self._lock:
            if self._is_api_online():
                return
            if not self.exe_path.exists():
                raise PlatformFetchError(
                    f"未找到本地抖音下载工具：{self.exe_path}"
                )

            if progress_cb:
                progress_cb("正在启动本机 DouK-Downloader Web API（端口 5555）...", 0.05)

            logger.info("Launching DouK-Downloader Web API: %s", self.exe_path)
            self._proc = subprocess.Popen(
                [str(self.exe_path)],
                cwd=str(self.exe_path.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_creation_flags(),
            )

            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self._is_api_online():
                    logger.info("DouK-Downloader Web API is online on %s", self.api_base_url)
                    return
                if self._proc.poll() is not None:
                    break
                time.sleep(0.5)

            raise PlatformFetchError(
                "DouK-Downloader Web API（127.0.0.1:5555）未就绪。"
                "请确认 downloads/DouK-Downloader_V5.8_Windows_X64/Volume/settings.json "
                "中已配置 \"run_command\": \"7\" 并手动启动检查。"
            )

    def shutdown(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def fetch(
        self,
        raw_text: str,
        url: str,
        dest_dir: Path,
        cancel_token: CancellationToken | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> FetchedVideo:
        self.ensure_running(progress_cb=progress_cb)
        if cancel_token:
            cancel_token.raise_if_cancelled()

        dest_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Resolve detail_id (either directly from full URL or via /douyin/share)
        detail_id = _extract_douyin_detail_id(url)
        with httpx.Client(timeout=30.0, trust_env=False) as api_client:
            if not detail_id:
                if progress_cb:
                    progress_cb("正在解析抖音短链...", 0.12)
                try:
                    share_resp = api_client.post(
                        f"{self.api_base_url}/douyin/share",
                        json={"text": raw_text},
                    )
                    share_resp.raise_for_status()
                    share_json = share_resp.json()
                except Exception as exc:
                    raise PlatformFetchError(f"解析抖音分享链接失败：{exc}") from exc

                resolved_url = str(share_json.get("url") or "")
                detail_id = _extract_douyin_detail_id(resolved_url)
                if not detail_id:
                    raise PlatformFetchError(
                        "未能从抖音分享链接中解析出作品 ID，请检查链接是否有效。"
                    )

            if cancel_token:
                cancel_token.raise_if_cancelled()

            # Step 2: Query /douyin/detail for highest quality video URL
            if progress_cb:
                progress_cb(f"正在获取抖音作品详情（ID: {detail_id}）...", 0.22)

            try:
                detail_resp = api_client.post(
                    f"{self.api_base_url}/douyin/detail",
                    json={"detail_id": detail_id},
                )
                detail_resp.raise_for_status()
                detail_json = detail_resp.json()
            except Exception as exc:
                raise PlatformFetchError(f"获取抖音作品详情失败：{exc}") from exc

        data = detail_json.get("data")
        message = str(detail_json.get("message") or "")
        if not isinstance(data, dict) or not data:
            hint = f"（{message}）" if message else ""
            raise PlatformFetchError(
                f"抖音接口未返回作品数据{hint}，可能是 Cookie 已失效，"
                "请在 PC 上刷新 DouK-Downloader Cookie。"
            )

        work_type = str(data.get("type") or "")
        if work_type and "图" in work_type and "视频" not in work_type:
            raise PlatformFetchError(f"该抖音链接为「{work_type}」，不是视频作品。")

        raw_downloads = data.get("downloads")
        if isinstance(raw_downloads, list):
            video_url = str(raw_downloads[0]) if raw_downloads else ""
        else:
            video_url = str(raw_downloads or "")

        if not video_url.startswith(("http://", "https://")):
            raise PlatformFetchError("未能获取到抖音视频直链，可能该作品为图文或 Cookie 已失效。")

        title = str(data.get("desc") or data.get("title") or f"douyin_{detail_id}").strip()
        safe_title = sanitize_filename_part(title)[:50] or f"douyin_{detail_id}"
        target_path = dest_dir / f"{safe_title}_{detail_id}.mp4"
        part_path = target_path.with_suffix(".mp4.part")

        # Step 3: Immediately stream-download video with Referer + User-Agent
        if progress_cb:
            progress_cb(f"正在下载抖音超清原片：{safe_title[:24]}...", 0.30)

        try:
            headers = {"Referer": _DOUYIN_REFERER, "User-Agent": _BROWSER_UA}
            with httpx.Client(follow_redirects=True, timeout=180.0, headers=headers) as dl_client:
                with dl_client.stream("GET", video_url) as resp:
                    resp.raise_for_status()
                    raw_len = resp.headers.get("content-length")
                    total_bytes = int(raw_len) if (raw_len and raw_len.isdigit()) else None
                    downloaded = 0

                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            if cancel_token:
                                cancel_token.raise_if_cancelled()
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb:
                                mb_done = downloaded / (1024 * 1024)
                                if total_bytes:
                                    mb_tot = total_bytes / (1024 * 1024)
                                    frac = 0.30 + 0.65 * min(1.0, downloaded / total_bytes)
                                    progress_cb(
                                        f"正在下载抖音原片：{mb_done:.1f} / {mb_tot:.1f} MB",
                                        frac,
                                    )
                                else:
                                    progress_cb(f"正在下载抖音原片：{mb_done:.1f} MB", 0.60)

            if downloaded == 0:
                raise PlatformFetchError("下载到的抖音视频为空（0 字节）。")

            part_path.replace(target_path)
            logger.info("Downloaded Douyin video (%d bytes) -> %s", downloaded, target_path)
            return FetchedVideo(
                platform="douyin",
                source_url=url,
                title=title,
                file_path=target_path,
            )
        except (TaskCancelledError, PlatformFetchError):
            part_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            raise PlatformFetchError(f"下载抖音视频流失败：{exc}") from exc


class XHSDownloaderAdapter:
    """Adapter calling local XHS-Downloader V2.9 CLI directly per task."""

    def __init__(self, exe_path: Path, timeout_seconds: float = 180.0) -> None:
        self.exe_path = Path(exe_path)
        self.timeout_seconds = timeout_seconds

    def fetch(
        self,
        raw_text: str,
        url: str,
        task_dir: Path,
        cancel_token: CancellationToken | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> FetchedVideo:
        if not self.exe_path.exists():
            raise PlatformFetchError(f"未找到本地小红书下载工具：{self.exe_path}")

        source_dir = task_dir / "source"
        source_dir.mkdir(parents=True, exist_ok=True)

        if progress_cb:
            progress_cb("正在调用本机 XHS-Downloader 下载小红书视频...", 0.25)

        cmd = [
            str(self.exe_path),
            "--url",
            url,
            "--work_path",
            str(task_dir),
            "--folder_name",
            "source",
            "--video_preference",
            "resolution",
            "--download_record",
            "false",
        ]

        logger.info("Running XHS-Downloader CLI for %s", url)
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.exe_path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_creation_flags(),
        )

        deadline = time.monotonic() + self.timeout_seconds
        try:
            while proc.poll() is None:
                if cancel_token and cancel_token.is_cancelled:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                    cancel_token.raise_if_cancelled()
                if time.monotonic() > deadline:
                    proc.kill()
                    raise PlatformFetchError("小红书视频下载超时，请稍后重试。")
                time.sleep(0.25)
        except TaskCancelledError:
            raise

        # Scan source_dir recursively (XHS-Downloader may create a title subfolder under source/)
        all_files = [p for p in source_dir.rglob("*") if p.is_file()]
        video_files = sorted(
            [p for p in all_files if p.suffix.lower() in _VIDEO_EXTS and p.stat().st_size > 0],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if video_files:
            chosen = video_files[0]
            if progress_cb:
                progress_cb("小红书视频下载完成。", 0.95)
            return FetchedVideo(
                platform="xiaohongshu",
                source_url=url,
                title=chosen.stem,
                file_path=chosen,
            )

        image_files = [p for p in all_files if p.suffix.lower() in _IMAGE_EXTS]
        if image_files:
            raise PlatformFetchError("该小红书链接为图文笔记，不包含视频文件。")

        raise PlatformFetchError(
            "XHS-Downloader 未下载到有效视频，可能链接已失效、触发风控或需要刷新本地 Cookie。"
        )


class PlatformVideoFetcher:
    """Unified router dispatching Douyin -> DouK-Downloader and Xiaohongshu -> XHS-Downloader."""

    def __init__(self, project_root: Path) -> None:
        dl_root = Path(project_root) / "downloads"
        self.douk = DouKDownloaderAdapter(
            exe_path=dl_root / "DouK-Downloader_V5.8_Windows_X64" / "DouK-Downloader.exe"
        )
        self.xhs = XHSDownloaderAdapter(
            exe_path=dl_root / "XHS-Downloader_V2.9_Windows_X64" / "XHS-Downloader.exe"
        )

    def fetch(
        self,
        raw_text: str,
        task_dir: Path,
        cancel_token: CancellationToken | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> FetchedVideo:
        platform, url = detect_platform_and_url(raw_text)
        if platform == "douyin":
            return self.douk.fetch(
                raw_text=raw_text,
                url=url,
                dest_dir=task_dir / "source",
                cancel_token=cancel_token,
                progress_cb=progress_cb,
            )
        return self.xhs.fetch(
            raw_text=raw_text,
            url=url,
            task_dir=task_dir,
            cancel_token=cancel_token,
            progress_cb=progress_cb,
        )
