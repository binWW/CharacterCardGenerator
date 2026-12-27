"""Tests for LAN FastAPI server, DouK/XHS adapters, immediate Google Drive sync, and mobile ZIP."""

from __future__ import annotations

import io
import shutil
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from charframes.config import AppPaths, AppSettings, GoogleDriveSyncSettings
from charframes.server.app import create_lan_app
from charframes.server.models import TaskPhase
from charframes.server.platform_fetcher import (
    DouKDownloaderAdapter,
    FetchedVideo,
    PlatformFetchError,
    XHSDownloaderAdapter,
    detect_platform_and_url,
)
from charframes.server.task_manager import LanTaskManager


def test_start_lan_server_bat_is_crlf_and_ascii() -> None:
    raw = Path("StartLanServer.bat").read_bytes()
    assert raw.isascii()
    assert raw.count(b"\r\n") == raw.count(b"\n") > 0


def test_detect_lan_ipv4_ignores_clash_tun_and_virtual_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    from types import SimpleNamespace

    import psutil

    from charframes.server.run import detect_lan_ipv4

    fake_addrs = {
        "Meta": [SimpleNamespace(family=socket.AF_INET, address="198.18.0.1")],
        "vEthernet (WSL)": [SimpleNamespace(family=socket.AF_INET, address="172.24.16.1")],
        "本地连接": [SimpleNamespace(family=socket.AF_INET, address="169.254.151.132")],
        "以太网": [SimpleNamespace(family=socket.AF_INET, address="192.168.3.5")],
    }
    fake_stats = {name: SimpleNamespace(isup=True, speed=1000) for name in fake_addrs}
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: fake_addrs)
    monkeypatch.setattr(psutil, "net_if_stats", lambda: fake_stats)

    assert detect_lan_ipv4() == "192.168.3.5"


def test_detect_platform_and_url() -> None:
    plat, url = detect_platform_and_url(
        "7.89 复制打开抖音，看看【测试】 https://v.douyin.com/iAbC123/ 复制此链接"
    )
    assert plat == "douyin"
    assert url == "https://v.douyin.com/iAbC123/"

    plat2, url2 = detect_platform_and_url(
        "小红书分享 http://xhslink.com/a/xyz123 复制后打开"
    )
    assert plat2 == "xiaohongshu"
    assert url2 == "http://xhslink.com/a/xyz123"

    with pytest.raises(PlatformFetchError):
        detect_platform_and_url("https://example.com/unknown")


def test_douk_adapter_two_step_api_and_cookie_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_bytes = Path("demo_samples/head_pose_female_demo_22s.mp4").read_bytes()
    mode = {"empty_data": False}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/docs":
            return httpx.Response(200, text="ok")
        if request.url.path == "/douyin/share":
            return httpx.Response(
                200,
                json={"url": "https://www.douyin.com/video/7412345678901234567"},
            )
        if request.url.path == "/douyin/detail":
            if mode["empty_data"]:
                return httpx.Response(200, json={"data": {}, "message": "cookie invalid"})
            return httpx.Response(
                200,
                json={
                    "data": {
                        "type": "视频",
                        "desc": "测试抖音作品",
                        "downloads": "https://cdn.douyin.example/video.mp4",
                    }
                },
            )
        if request.url.host == "cdn.douyin.example":
            assert request.headers.get("referer") == "https://www.douyin.com/"
            return httpx.Response(
                200,
                headers={"Content-Length": str(len(sample_bytes))},
                content=sample_bytes,
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_mock_handler)
    real_client = httpx.Client

    def _patched_client(*args, **kwargs) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _patched_client)

    adapter = DouKDownloaderAdapter(exe_path=tmp_path / "DouK-Downloader.exe")
    fetched = adapter.fetch(
        raw_text="分享 https://v.douyin.com/abc/",
        url="https://v.douyin.com/abc/",
        dest_dir=tmp_path / "out",
    )
    assert fetched.platform == "douyin"
    assert fetched.file_path.exists()
    assert fetched.file_path.read_bytes() == sample_bytes

    mode["empty_data"] = True
    with pytest.raises(PlatformFetchError, match="Cookie"):
        adapter.fetch(
            raw_text="分享 https://v.douyin.com/abc/",
            url="https://v.douyin.com/abc/",
            dest_dir=tmp_path / "out2",
        )


def test_xhs_adapter_cli_invocation_and_image_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_exe = tmp_path / "XHS-Downloader.exe"
    fake_exe.write_bytes(b"exe")
    captured_cmd: list[str] = []
    emit_mode = {"kind": "video"}

    class _FakePopen:
        def __init__(self, cmd, **kwargs) -> None:
            captured_cmd.clear()
            captured_cmd.extend(cmd)
            work_path = Path(cmd[cmd.index("--work_path") + 1])
            folder_name = cmd[cmd.index("--folder_name") + 1]
            out_dir = work_path / folder_name
            out_dir.mkdir(parents=True, exist_ok=True)
            if emit_mode["kind"] == "video":
                (out_dir / "xhs_demo.mp4").write_bytes(b"video-data")
            else:
                (out_dir / "photo_1.png").write_bytes(b"png-data")

        def poll(self) -> int:
            return 0

    import subprocess

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)

    adapter = XHSDownloaderAdapter(exe_path=fake_exe)
    res = adapter.fetch(
        raw_text="https://xhslink.com/a/123",
        url="https://xhslink.com/a/123",
        task_dir=tmp_path / "task1",
    )
    assert "--download_record" in captured_cmd
    assert "false" in captured_cmd
    assert res.platform == "xiaohongshu"
    assert res.file_path.name == "xhs_demo.mp4"

    emit_mode["kind"] = "image"
    with pytest.raises(PlatformFetchError, match="图文笔记"):
        adapter.fetch(
            raw_text="https://xhslink.com/a/456",
            url="https://xhslink.com/a/456",
            task_dir=tmp_path / "task2",
        )


def _wait_for_phases(
    client: TestClient,
    task_id: str,
    targets: set[str],
    timeout: float = 60.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/tasks/{task_id}")
        assert resp.status_code == 200
        task = resp.json()["task"]
        if task["phase"] in targets:
            return task
        time.sleep(0.2)
    raise AssertionError(f"Task {task_id} did not reach {targets}")


def test_lan_server_full_mobile_flow_and_immediate_gdrive_sync(tmp_path: Path) -> None:
    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")
    models_dir = Path("models").resolve()
    if not sample.exists() or not (models_dir / "yolo11s-pose.pt").exists():
        return

    class _MockFetcher:
        class _DummyDouK:
            def shutdown(self) -> None:
                pass

        douk = _DummyDouK()

        def fetch(
            self,
            raw_text,
            task_dir: Path,
            cancel_token=None,
            progress_cb=None,
        ) -> FetchedVideo:
            src_dir = task_dir / "source"
            src_dir.mkdir(parents=True, exist_ok=True)
            dst = src_dir / "demo_clip.mp4"
            shutil.copyfile(sample, dst)
            return FetchedVideo(
                platform="douyin",
                source_url="https://v.douyin.com/demo/",
                title="演示抖音视频",
                file_path=dst,
            )

    paths = AppPaths(
        base_dir=tmp_path / "appdata",
        config_dir=tmp_path / "appdata" / "config",
        models_dir=models_dir,
        logs_dir=tmp_path / "appdata" / "logs",
        temp_root_dir=tmp_path / "appdata" / "temp",
    )
    paths.ensure_dirs()

    fake_gdrive = tmp_path / "GoogleDrive"
    fake_gdrive.mkdir()

    settings = AppSettings()
    settings.gdrive_sync = GoogleDriveSyncSettings(enabled=True, drive_path=str(fake_gdrive))

    manager = LanTaskManager(
        workspace_dir=tmp_path / "lan_workspace",
        paths=paths,
        fetcher=_MockFetcher(),  # type: ignore[arg-type]
        settings_override=settings,
    )
    app = create_lan_app(manager)

    try:
        with TestClient(app) as client:
            # 1. Index page & health check
            assert client.get("/").status_code == 200
            assert client.get("/api/health").json()["ok"] is True

            # 2. Submit Douyin URL -> download + IMMEDIATE Google Drive sync of source video
            dl_resp = client.post(
                "/api/tasks/download",
                json={"text": "看看这个 https://v.douyin.com/demo/"},
            )
            assert dl_resp.status_code == 200
            task_id = dl_resp.json()["task"]["task_id"]

            downloaded = _wait_for_phases(client, task_id, {TaskPhase.DOWNLOADED.value})
            assert downloaded["has_source_video"] is True
            assert downloaded["video_info"]["can_analyze"] is True
            # Source video must ALREADY be synced to Google Drive before analysis!
            assert downloaded["gdrive_sync"]["status"] == "success"
            assert downloaded["gdrive_sync"]["source_synced"] is True
            assert downloaded["gdrive_sync"]["analysis_synced"] is False
            gdrive_dir = Path(downloaded["gdrive_sync"]["target_dir"])
            assert (gdrive_dir / "demo_clip.mp4").exists()

            # 3. Mobile downloads original video with attachment header
            vid_resp = client.get(f"/api/tasks/{task_id}/video?download=1")
            assert vid_resp.status_code == 200
            assert "attachment" in vid_resp.headers.get("content-disposition", "")
            assert vid_resp.content == sample.read_bytes()

            # 4. Mobile triggers one-click analysis (no manual confirmation)
            an_resp = client.post(f"/api/tasks/{task_id}/analyze", json={})
            assert an_resp.status_code == 200

            completed = _wait_for_phases(client, task_id, {TaskPhase.COMPLETED.value})
            assert completed["has_analysis_results"] is True
            assert 3 <= len(completed["frames"]) <= 6
            # Analysis PNGs + metadata.json appended into the SAME Google Drive folder!
            assert completed["gdrive_sync"]["status"] == "success"
            assert completed["gdrive_sync"]["analysis_synced"] is True
            assert Path(completed["gdrive_sync"]["target_dir"]) == gdrive_dir
            assert (gdrive_dir / "metadata.json").exists()
            assert len(list(gdrive_dir.glob("*.png"))) == len(completed["frames"])

            # 5. Mobile downloads single PNG, thumbnail, and ZIP bundle
            first_frame = completed["frames"][0]["file_name"]
            thumb_resp = client.get(f"/api/tasks/{task_id}/frames/{first_frame}?thumb=1")
            assert thumb_resp.status_code == 200
            assert thumb_resp.headers["content-type"].startswith("image/jpeg")

            png_resp = client.get(f"/api/tasks/{task_id}/frames/{first_frame}?download=1")
            assert png_resp.status_code == 200
            assert png_resp.headers["content-type"].startswith("image/png")

            # Security: reject path traversal
            bad_resp = client.get(f"/api/tasks/{task_id}/frames/..%2Ftasks.json")
            assert bad_resp.status_code in (400, 404)

            zip_resp = client.get(f"/api/tasks/{task_id}/export.zip")
            assert zip_resp.status_code == 200
            with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
                names = set(zf.namelist())
                assert "metadata.json" in names
                assert first_frame in names
    finally:
        manager.shutdown()


def test_lan_server_gdrive_failure_is_nonfatal(tmp_path: Path) -> None:
    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")

    class _MockFetcher:
        class _DummyDouK:
            def shutdown(self) -> None:
                pass

        douk = _DummyDouK()

        def fetch(
            self,
            raw_text,
            task_dir: Path,
            cancel_token=None,
            progress_cb=None,
        ) -> FetchedVideo:
            src_dir = task_dir / "source"
            src_dir.mkdir(parents=True, exist_ok=True)
            dst = src_dir / "clip.mp4"
            shutil.copyfile(sample, dst)
            return FetchedVideo("xiaohongshu", "https://xhslink.com/a/1", "测试", dst)

    paths = AppPaths(
        tmp_path / "a",
        tmp_path / "a" / "c",
        Path("models").resolve(),
        tmp_path / "a" / "l",
        tmp_path / "a" / "t",
    )
    paths.ensure_dirs()
    settings = AppSettings()
    settings.gdrive_sync = GoogleDriveSyncSettings(
        enabled=True,
        drive_path=str(tmp_path / "UnmountedGDrive"),
    )
    manager = LanTaskManager(
        workspace_dir=tmp_path / "lan_ws",
        paths=paths,
        fetcher=_MockFetcher(),  # type: ignore[arg-type]
        settings_override=settings,
    )
    app = create_lan_app(manager)
    try:
        with TestClient(app) as client:
            r = client.post("/api/tasks/download", json={"text": "https://xhslink.com/a/1"})
            tid = r.json()["task"]["task_id"]
            done = _wait_for_phases(client, tid, {TaskPhase.DOWNLOADED.value})
            # Local download still succeeded and video is downloadable on mobile despite Drive error
            assert done["has_source_video"] is True
            assert done["gdrive_sync"]["status"] == "failed"
            assert client.get(f"/api/tasks/{tid}/video?download=1").status_code == 200
    finally:
        manager.shutdown()
