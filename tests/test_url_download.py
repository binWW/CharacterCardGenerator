"""Unit tests for URL extraction, direct HTTP download, size/duration limits, and cancellation."""

from __future__ import annotations

from pathlib import Path

import av
import httpx
import numpy as np
import pytest

from charframes.config import AppSettings
from charframes.core.cancellation import CancellationToken, TaskCancelledError
from charframes.video import (
    DownloadError,
    DownloadProgress,
    download_video_from_url,
    extract_http_url,
    is_direct_video_url,
    validate_video,
)


def _create_tiny_mp4(path: Path) -> bytes:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.cctx.width = 160
        stream.cctx.height = 90
        stream.cctx.pix_fmt = "yuv420p"
        img = np.full((90, 160, 3), 120, dtype=np.uint8)
        for _ in range(10):
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.read_bytes()


def test_extract_http_url_from_plain_and_share_text() -> None:
    assert (
        extract_http_url("https://cdn.example.com/clip.mp4?token=abc")
        == "https://cdn.example.com/clip.mp4?token=abc"
    )
    share = "7.89 复制打开抖音，看看【测试作品】 https://v.douyin.com/iAbC123/ 复制此链接"
    assert extract_http_url(share) == "https://v.douyin.com/iAbC123/"

    with pytest.raises(DownloadError):
        extract_http_url("")
    with pytest.raises(DownloadError):
        extract_http_url("file:///C:/videos/a.mp4")
    with pytest.raises(DownloadError):
        extract_http_url("not a link at all")


def test_is_direct_video_url() -> None:
    exts = AppSettings().video_limits.supported_extensions
    assert is_direct_video_url("https://example.com/a/b/demo.mp4?x=1", exts)
    assert is_direct_video_url("https://example.com/clip.MOV", exts)
    assert not is_direct_video_url("https://www.bilibili.com/video/BV1xx411c7mD", exts)


def test_direct_http_download_limits_and_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mp4_bytes = _create_tiny_mp4(tmp_path / "src.mp4")

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/demo.mp4":
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(mp4_bytes)),
                },
                content=mp4_bytes,
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_mock_handler)
    real_client = httpx.Client

    def _patched_client(*args, **kwargs) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _patched_client)

    base_url = "https://cdn.example.com"
    dl_dir = tmp_path / "downloads"
    settings = AppSettings()

    # 1. Successful download + full Stage 1 validation
    progress_events: list[DownloadProgress] = []
    res = download_video_from_url(
        f"{base_url}/demo.mp4",
        download_dir=dl_dir,
        settings=settings,
        progress_cb=progress_events.append,
    )
    assert res.method == "direct"
    assert res.file_path.exists()
    assert res.file_path.read_bytes() == mp4_bytes
    assert list(dl_dir.glob("*.part")) == []
    assert len(progress_events) >= 1

    val = validate_video(res.file_path, settings)
    assert val.is_valid

    # 2. Size limit rejection via Content-Length
    tiny_settings = AppSettings()
    tiny_settings.video_limits.max_file_size_mb = 0.0001
    with pytest.raises(DownloadError, match="超过上限"):
        download_video_from_url(f"{base_url}/demo.mp4", dl_dir, tiny_settings)

    # 3. Cancelled token aborts and leaves zero .part files
    cancel_token = CancellationToken()
    cancel_token.cancel()
    with pytest.raises(TaskCancelledError):
        download_video_from_url(
            f"{base_url}/demo.mp4",
            dl_dir,
            settings,
            cancel_token=cancel_token,
        )
    assert list(dl_dir.glob("*.part")) == []

    # 4. 404 returns clear DownloadError
    with pytest.raises(DownloadError, match="404"):
        download_video_from_url(f"{base_url}/missing.mp4", dl_dir, settings)


def test_ytdlp_rejects_over_30s_before_downloading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yt_dlp  # type: ignore[import-untyped]

    download_called = False

    class _FakeYDL:
        def __init__(self, opts: dict) -> None:
            self.opts = opts

        def __enter__(self) -> "_FakeYDL":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            pass

        def extract_info(self, url: str, download: bool = True) -> dict:
            nonlocal download_called
            if download:
                download_called = True
            return {"title": "Long Video", "duration": 95.0, "id": "abc"}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)

    with pytest.raises(DownloadError, match="超过 30 秒"):
        download_video_from_url(
            "https://www.bilibili.com/video/BV1test123",
            download_dir=tmp_path / "dl",
            settings=AppSettings(),
        )
    assert not download_called
