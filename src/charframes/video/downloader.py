"""Download short videos from direct HTTP(S) links or platform URLs via yt-dlp."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

import httpx

from charframes.config.settings import AppSettings
from charframes.core.cancellation import CancellationToken, TaskCancelledError

logger = logging.getLogger("charframes.video.downloader")

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_URL_REGEX = re.compile(r"https?://[^\s<>\"'\]\)\}】》]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?。，；：！？、\"'）】》]"

_CONTENT_TYPE_TO_EXT: dict[str, str] = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)


class DownloadError(RuntimeError):
    """User-facing error raised when URL parsing or video downloading fails."""


class _HtmlResponseFallback(Exception):
    """Internal signal that a direct URL returned HTML and should be handled by yt-dlp."""


@dataclass(frozen=True)
class DownloadProgress:
    """Progress snapshot emitted while parsing or downloading a URL video."""

    stage: str
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    fraction: float | None = None


@dataclass(frozen=True)
class DownloadResult:
    """Result returned after saving a URL video to the local downloads directory."""

    file_path: Path
    source_url: str
    title: str
    method: str  # "direct" or "yt-dlp"


def extract_http_url(raw_text: str) -> str:
    """Extract and validate an HTTP/HTTPS URL from user input or platform share text."""
    text = (raw_text or "").strip()
    if not text:
        raise DownloadError("请先输入或粘贴视频链接（URL）。")

    match = _URL_REGEX.search(text)
    if not match:
        raise DownloadError("未识别到有效的 http:// 或 https:// 链接，请检查输入内容。")

    url = match.group(0).rstrip(_TRAILING_PUNCT)
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise DownloadError("仅支持有效的 http:// 或 https:// 视频链接。")
    return url


def is_direct_video_url(url: str, supported_extensions: tuple[str, ...]) -> bool:
    """Return True if the URL path clearly ends with a supported video extension."""
    path = unquote(urlparse(url).path or "")
    suffix = Path(path).suffix.lower()
    return suffix in tuple(ext.lower() for ext in supported_extensions)


def _sanitize_stem(text: str) -> str:
    cleaned = _INVALID_FILENAME_CHARS.sub("_", text).strip().strip(".")
    return cleaned or "video"


def _unique_target_path(download_dir: Path, stem: str, ext: str) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = _sanitize_stem(stem)[:60]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    candidate = download_dir / f"{safe_stem}_{stamp}{clean_ext.lower()}"
    idx = 1
    while candidate.exists():
        candidate = download_dir / f"{safe_stem}_{stamp}_{idx}{clean_ext.lower()}"
        idx += 1
    return candidate


def _download_direct_http(
    url: str,
    download_dir: Path,
    settings: AppSettings,
    cancel_token: CancellationToken | None,
    progress_cb: Callable[[DownloadProgress], None] | None,
    timeout_seconds: float = 120.0,
) -> DownloadResult:
    max_mb = settings.video_limits.max_file_size_mb
    max_bytes = int(max_mb * 1024 * 1024)
    supported_exts = tuple(ext.lower() for ext in settings.video_limits.supported_extensions)

    parsed = urlparse(url)
    url_path = Path(unquote(parsed.path or "video.mp4"))
    stem = url_path.stem or "video"
    ext = url_path.suffix.lower() if url_path.suffix.lower() in supported_exts else ".mp4"

    if progress_cb is not None:
        progress_cb(DownloadProgress(stage="正在连接视频直链...", fraction=None))

    part_path: Path | None = None
    try:
        headers = {"User-Agent": _USER_AGENT}
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout_seconds,
            headers=headers,
        ) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()

                content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if content_type.startswith("text/html"):
                    raise _HtmlResponseFallback()
                if content_type in _CONTENT_TYPE_TO_EXT:
                    ext = _CONTENT_TYPE_TO_EXT[content_type]

                total_bytes: int | None = None
                raw_len = resp.headers.get("content-length")
                if raw_len and raw_len.isdigit():
                    total_bytes = int(raw_len)
                    if total_bytes > max_bytes:
                        size_mb = total_bytes / (1024 * 1024)
                        raise DownloadError(
                            f"远端视频大小为 {size_mb:.1f} MB，"
                            f"超过上限 {int(max_mb)} MB，已停止下载。"
                        )

                target = _unique_target_path(download_dir, stem, ext)
                part_path = target.with_suffix(target.suffix + ".part")

                downloaded = 0
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if cancel_token is not None:
                            cancel_token.raise_if_cancelled()
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            raise DownloadError(
                                f"下载体积已超过上限 {int(max_mb)} MB，已自动中止。"
                            )
                        fh.write(chunk)
                        if progress_cb is not None:
                            frac = (downloaded / total_bytes) if total_bytes else None
                            mb_done = downloaded / (1024 * 1024)
                            if total_bytes:
                                mb_tot = total_bytes / (1024 * 1024)
                                stage = f"正在下载视频：{mb_done:.1f} / {mb_tot:.1f} MB"
                            else:
                                stage = f"正在下载视频：{mb_done:.1f} MB"
                            progress_cb(
                                DownloadProgress(
                                    stage=stage,
                                    downloaded_bytes=downloaded,
                                    total_bytes=total_bytes,
                                    fraction=frac,
                                )
                            )

                if downloaded == 0:
                    raise DownloadError("下载到的文件为空（0 字节），请检查链接是否有效。")

                part_path.replace(target)
                part_path = None
                logger.info("Downloaded direct video (%d bytes) -> %s", downloaded, target)
                return DownloadResult(
                    file_path=target,
                    source_url=url,
                    title=target.stem,
                    method="direct",
                )
    except (_HtmlResponseFallback, TaskCancelledError, DownloadError):
        if part_path is not None:
            part_path.unlink(missing_ok=True)
        raise
    except httpx.HTTPStatusError as exc:
        if part_path is not None:
            part_path.unlink(missing_ok=True)
        raise DownloadError(
            f"视频链接访问失败（HTTP {exc.response.status_code}），请确认链接未失效或无需登录。"
        ) from exc
    except Exception as exc:
        if part_path is not None:
            part_path.unlink(missing_ok=True)
        raise DownloadError(f"下载视频失败：{exc}") from exc


def _download_via_ytdlp(
    url: str,
    download_dir: Path,
    settings: AppSettings,
    cancel_token: CancellationToken | None,
    progress_cb: Callable[[DownloadProgress], None] | None,
) -> DownloadResult:
    try:
        import yt_dlp  # type: ignore[import-untyped]
    except Exception as exc:
        raise DownloadError("未安装 yt-dlp，无法解析网页视频链接。") from exc

    max_duration = settings.video_limits.max_duration_seconds
    max_mb = settings.video_limits.max_file_size_mb
    max_bytes = int(max_mb * 1024 * 1024)
    download_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb is not None:
        progress_cb(DownloadProgress(stage="正在解析视频链接信息...", fraction=None))

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    # Single-file progressive or video-only MP4/WebM stream (no external ffmpeg.exe merge required)
    format_selector = (
        "best[ext=mp4][vcodec!=none]/"
        "bestvideo[ext=mp4]/"
        "best[ext=webm][vcodec!=none]/"
        "bestvideo[ext=webm]/"
        "best[vcodec!=none]/best"
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outtmpl = str(download_dir / f"{stamp}_%(title).40s_%(id)s.%(ext)s")
    recorded_files: list[Path] = []

    def _progress_hook(data: dict) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        status = data.get("status")
        if status == "downloading":
            downloaded = int(data.get("downloaded_bytes") or 0)
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            total_int = int(total) if total else None
            if downloaded > max_bytes:
                raise DownloadError(f"下载体积已超过上限 {int(max_mb)} MB，已自动中止。")
            if progress_cb is not None:
                frac = (downloaded / total_int) if total_int else None
                mb_done = downloaded / (1024 * 1024)
                if total_int:
                    mb_tot = total_int / (1024 * 1024)
                    stage = f"正在下载视频：{mb_done:.1f} / {mb_tot:.1f} MB"
                else:
                    stage = f"正在下载视频：{mb_done:.1f} MB"
                progress_cb(
                    DownloadProgress(
                        stage=stage,
                        downloaded_bytes=downloaded,
                        total_bytes=total_int,
                        fraction=frac,
                    )
                )
        elif status == "finished":
            filename = data.get("filename")
            if filename:
                recorded_files.append(Path(filename))

    ydl_opts = {
        "format": format_selector,
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "windowsfilenames": True,
        "max_filesize": max_bytes,
        "socket_timeout": 30,
        "retries": 2,
        "progress_hooks": [_progress_hook],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise DownloadError("无法从该链接解析出视频信息。")

            if "entries" in info and isinstance(info["entries"], list):
                valid_entries = [e for e in info["entries"] if e is not None]
                if len(valid_entries) != 1:
                    raise DownloadError("请提供单个短视频链接，暂不支持播放列表或合集链接。")
                info = valid_entries[0]

            duration = info.get("duration")
            if duration is not None and float(duration) > max_duration:
                raise DownloadError(
                    f"链接视频时长为 {float(duration):.1f} 秒，"
                    f"超过 {int(max_duration)} 秒限制，已取消下载。"
                )

            est_size = info.get("filesize") or info.get("filesize_approx")
            if est_size is not None and int(est_size) > max_bytes:
                size_mb = int(est_size) / (1024 * 1024)
                raise DownloadError(
                    f"链接视频预计大小约 {size_mb:.1f} MB，超过上限 {int(max_mb)} MB，已取消下载。"
                )

            if cancel_token is not None:
                cancel_token.raise_if_cancelled()

            title = str(info.get("title") or "video")
            if progress_cb is not None:
                progress_cb(
                    DownloadProgress(
                        stage=f"解析成功：{title[:30]}，开始下载...",
                        fraction=0.0,
                    )
                )

            final_info = ydl.extract_info(url, download=True)
            if recorded_files and recorded_files[-1].exists():
                saved_path = recorded_files[-1]
            else:
                prepared = Path(ydl.prepare_filename(final_info))
                saved_path = prepared

        if not saved_path.exists():
            # Fallback scan for any newly created file with this timestamp prefix
            matches = sorted(
                [p for p in download_dir.glob(f"{stamp}_*") if not p.name.endswith(".part")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not matches:
                raise DownloadError("下载未生成有效视频文件，可能该链接受体积限制或格式不受支持。")
            saved_path = matches[0]

        logger.info("Downloaded URL video via yt-dlp -> %s", saved_path)
        return DownloadResult(
            file_path=saved_path,
            source_url=url,
            title=title,
            method="yt-dlp",
        )
    except (TaskCancelledError, DownloadError):
        for p in download_dir.glob(f"{stamp}_*.part"):
            p.unlink(missing_ok=True)
        raise
    except Exception as exc:
        for p in download_dir.glob(f"{stamp}_*.part"):
            p.unlink(missing_ok=True)
        err_text = str(exc)
        err_lower = err_text.lower()
        if "http error 403" in err_lower or "login" in err_lower or "cookie" in err_lower:
            raise DownloadError(
                "该平台链接需要登录验证或触发了防盗链限制，无法直接免登录下载；"
                "建议先在浏览器保存视频后再拖入本软件。"
            ) from exc
        if "Unsupported URL" in err_text:
            raise DownloadError(
                "暂不支持解析该网页链接，请尝试粘贴视频直链（.mp4/.mov 等）或先下载到本地。"
            ) from exc
        raise DownloadError(f"解析或下载链接失败：{err_text}") from exc


def download_video_from_url(
    raw_input: str,
    download_dir: Path,
    settings: AppSettings,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[DownloadProgress], None] | None = None,
) -> DownloadResult:
    """Download a video from a direct URL or supported short-video platform URL."""
    url = extract_http_url(raw_input)
    supported_exts = settings.video_limits.supported_extensions

    if is_direct_video_url(url, supported_exts):
        try:
            return _download_direct_http(
                url,
                download_dir=download_dir,
                settings=settings,
                cancel_token=cancel_token,
                progress_cb=progress_cb,
            )
        except _HtmlResponseFallback:
            logger.info("Direct URL returned HTML; falling back to yt-dlp for %s", url)

    return _download_via_ytdlp(
        url,
        download_dir=download_dir,
        settings=settings,
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )
