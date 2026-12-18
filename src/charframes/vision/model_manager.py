"""Local model discovery and one-time offline cache downloader."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

from charframes.core.cancellation import CancellationToken

logger = logging.getLogger("charframes.vision.model_manager")


@dataclass(frozen=True)
class ModelSpec:
    """Descriptor for a locally cached CV model file."""

    key: str
    display_name: str
    filename: str
    url: str
    approx_size_mb: float


YOLO_POSE_SPEC = ModelSpec(
    key="yolo_pose",
    display_name="YOLO11s-Pose 人体姿态模型",
    filename="yolo11s-pose.pt",
    url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt",
    approx_size_mb=20.0,
)

MEDIAPIPE_FACE_SPEC = ModelSpec(
    key="mediapipe_face",
    display_name="MediaPipe Face Landmarker 人脸关键点模型",
    filename="face_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
    approx_size_mb=3.8,
)

REQUIRED_MODELS: tuple[ModelSpec, ...] = (YOLO_POSE_SPEC, MEDIAPIPE_FACE_SPEC)


def get_model_path(models_dir: Path, spec: ModelSpec) -> Path:
    return Path(models_dir) / spec.filename


def get_missing_models(models_dir: Path) -> list[ModelSpec]:
    missing: list[ModelSpec] = []
    for spec in REQUIRED_MODELS:
        path = get_model_path(models_dir, spec)
        if not path.exists() or path.stat().st_size < 1024:
            missing.append(spec)
    return missing


def download_model(
    models_dir: Path,
    spec: ModelSpec,
    cancel_token: CancellationToken | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    timeout_seconds: float = 120.0,
) -> Path:
    """Download a single model weight file into models_dir via atomic .part rename."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = get_model_path(models_dir, spec)
    if target.exists() and target.stat().st_size >= 1024:
        return target

    part_path = target.with_suffix(target.suffix + ".part")
    logger.info("Downloading model %s -> %s", spec.display_name, target)

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client:
            with client.stream("GET", spec.url) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                downloaded = 0
                with part_path.open("wb") as fh:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if cancel_token is not None:
                            cancel_token.raise_if_cancelled()
                        if chunk:
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb is not None:
                                progress_cb(downloaded, total)

        part_path.replace(target)
        logger.info("Model ready: %s (%.2f MB)", target.name, target.stat().st_size / (1024 * 1024))
        return target
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def ensure_models_downloaded(
    models_dir: Path,
    cancel_token: CancellationToken | None = None,
    status_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Path]:
    """Ensure all required local models exist, downloading only missing files."""
    resolved: dict[str, Path] = {}
    missing = get_missing_models(models_dir)
    total_missing = len(missing)

    for spec in REQUIRED_MODELS:
        target = get_model_path(models_dir, spec)
        if spec not in missing:
            resolved[spec.key] = target
            continue

        idx = missing.index(spec)
        if status_cb is not None:
            status_cb(
                f"正在首次下载本地模型：{spec.display_name}（约 {spec.approx_size_mb:.1f} MB）",
                0.0,
            )

        def _on_prog(done: int, total: int, _spec: ModelSpec = spec, _idx: int = idx) -> None:
            if status_cb is None:
                return
            frac = (done / total) if total > 0 else 0.0
            overall = (_idx + frac) / max(1, total_missing)
            mb_done = done / (1024 * 1024)
            mb_tot = total / (1024 * 1024) if total > 0 else _spec.approx_size_mb
            status_cb(
                f"正在下载 {_spec.display_name}（{mb_done:.1f} / {mb_tot:.1f} MB）",
                overall,
            )

        resolved[spec.key] = download_model(
            models_dir,
            spec,
            cancel_token=cancel_token,
            progress_cb=_on_prog,
        )

    return resolved
