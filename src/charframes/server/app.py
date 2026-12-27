"""FastAPI application for the CharacterFrames local LAN mobile server."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from urllib.parse import quote

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from charframes import __version__
from charframes.server.platform_fetcher import PlatformFetchError
from charframes.server.task_manager import LanTaskManager

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class DownloadRequest(BaseModel):
    text: str = Field(..., min_length=1, description="抖音或小红书分享文案/视频链接")


class AnalyzeRequest(BaseModel):
    target_count: int | None = Field(default=None, ge=3, le=10)


def _content_disposition_attachment(filename: str) -> str:
    ascii_fallback = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in filename)
    if not ascii_fallback.strip("_"):
        suffix = Path(filename).suffix or ".bin"
        ascii_fallback = f"download{suffix}"
    encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


def create_lan_app(manager: LanTaskManager) -> FastAPI:
    """Create the FastAPI app bound to the given LanTaskManager."""
    app = FastAPI(
        title="CharacterFrames LAN Server",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict:
        settings = manager._current_settings()
        return {
            "ok": True,
            "version": __version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "default_count": settings.output_rules.default_count,
            "gdrive_enabled": settings.gdrive_sync.enabled,
            "gdrive_path": settings.gdrive_sync.drive_path,
        }

    @app.post("/api/tasks/download")
    def create_download(req: DownloadRequest) -> dict:
        try:
            rec = manager.create_download_task(req.text)
            return {"task": rec.to_public_dict()}
        except PlatformFetchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks")
    def list_tasks() -> dict:
        return {"tasks": manager.list_tasks()}

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str) -> dict:
        rec = manager.get_task(task_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="未找到该任务。")
        return {"task": rec.to_public_dict()}

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str) -> dict:
        rec = manager.get_task(task_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="未找到该任务。")
        cancelled = manager.cancel_task(task_id)
        return {"ok": cancelled}

    @app.get("/api/tasks/{task_id}/video")
    def get_video(task_id: str, download: int = Query(default=0)) -> FileResponse:
        try:
            video_path = manager.resolve_source_video(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        media_type = mimetypes.guess_type(str(video_path))[0] or "video/mp4"
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = _content_disposition_attachment(video_path.name)
        return FileResponse(path=str(video_path), media_type=media_type, headers=headers)

    @app.post("/api/tasks/{task_id}/analyze")
    def start_analyze(task_id: str, req: AnalyzeRequest | None = None) -> dict:
        count = req.target_count if req is not None else None
        try:
            rec = manager.start_analysis(task_id, target_count=count)
            return {"task": rec.to_public_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/frames/{filename}")
    def get_frame(
        task_id: str,
        filename: str,
        thumb: int = Query(default=0),
        download: int = Query(default=0),
    ) -> FileResponse:
        try:
            file_path = manager.resolve_frame_file(task_id, filename, thumb=bool(thumb))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        media_type = "image/jpeg" if file_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = _content_disposition_attachment(filename)
        return FileResponse(path=str(file_path), media_type=media_type, headers=headers)

    @app.get("/api/tasks/{task_id}/export.zip")
    def download_zip(task_id: str) -> FileResponse:
        try:
            zip_path = manager.get_or_build_zip(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        headers = {"Content-Disposition": _content_disposition_attachment(zip_path.name)}
        return FileResponse(path=str(zip_path), media_type="application/zip", headers=headers)

    return app
