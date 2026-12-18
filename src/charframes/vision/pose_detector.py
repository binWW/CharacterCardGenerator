"""Ultralytics YOLO Pose detector running strictly on CUDA GPU."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np
import torch

from charframes.vision.models import PersonDetection

logger = logging.getLogger("charframes.vision.pose_detector")


def _compute_clipped_sides(
    bbox: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    margin_ratio: float = 0.015,
) -> tuple[str, ...]:
    x1, y1, x2, y2 = bbox
    mx = max(2.0, img_w * margin_ratio)
    my = max(2.0, img_h * margin_ratio)
    sides: list[str] = []
    if x1 <= mx:
        sides.append("left")
    if y1 <= my:
        sides.append("top")
    if x2 >= img_w - mx:
        sides.append("right")
    if y2 >= img_h - my:
        sides.append("bottom")
    return tuple(sides)


class YoloPoseDetector:
    """CUDA-accelerated YOLO Pose wrapper for single-subject detection and keypoints."""

    def __init__(
        self,
        model_path: Path,
        config_dir: Path | None = None,
        conf_threshold: float = 0.35,
        batch_size: int = 8,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用 CUDA GPU。当前版本要求 NVIDIA 独立显卡，不进入慢速 CPU 回退。"
            )

        if config_dir is not None:
            ultralytics_cfg = Path(config_dir) / "ultralytics"
            ultralytics_cfg.mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(ultralytics_cfg)

        # Keep Ultralytics completely offline / no telemetry sync
        os.environ["ULTRALYTICS_ANALYTICS"] = "False"

        from ultralytics import YOLO  # type: ignore[import-untyped]

        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.batch_size = batch_size
        self.device = "cuda:0"
        logger.info("Loading YOLO Pose model %s on %s", self.model_path.name, self.device)
        self._model = YOLO(str(self.model_path))

    def detect_batch(
        self,
        images_rgb: list[np.ndarray],
    ) -> list[tuple[int, PersonDetection | None]]:
        """Run batched CUDA inference and return (person_count, primary_person) per frame."""
        if not images_rgb:
            return []

        outputs: list[tuple[int, PersonDetection | None]] = []
        # Ultralytics expects BGR numpy arrays when passing raw ndarray lists
        for start in range(0, len(images_rgb), self.batch_size):
            chunk_rgb = images_rgb[start : start + self.batch_size]
            chunk_bgr = [img[:, :, ::-1] for img in chunk_rgb]

            results = self._model.predict(
                source=chunk_bgr,
                device=self.device,
                conf=self.conf_threshold,
                classes=[0],
                imgsz=640,
                verbose=False,
            )

            for rgb_img, res in zip(chunk_rgb, results):
                h, w = rgb_img.shape[:2]
                img_area = float(max(1, w * h))

                if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                    outputs.append((0, None))
                    continue

                boxes_xyxy = res.boxes.xyxy.detach().cpu().numpy()
                boxes_conf = res.boxes.conf.detach().cpu().numpy()
                kps_data = res.keypoints.data.detach().cpu().numpy()  # (N, 17, 3)

                candidates: list[PersonDetection] = []
                for idx in range(len(boxes_xyxy)):
                    x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[idx]]
                    box_area = max(0.0, (x2 - x1) * (y2 - y1))
                    area_ratio = box_area / img_area
                    kps = kps_data[idx].astype(np.float32)
                    if kps.shape != (17, 3):
                        padded = np.zeros((17, 3), dtype=np.float32)
                        n_rows = min(17, kps.shape[0])
                        n_cols = min(3, kps.shape[1])
                        padded[:n_rows, :n_cols] = kps[:n_rows, :n_cols]
                        kps = padded

                    candidates.append(
                        PersonDetection(
                            bbox_xyxy=(x1, y1, x2, y2),
                            confidence=float(boxes_conf[idx]),
                            area_ratio=area_ratio,
                            keypoints=kps,
                            edge_clipped_sides=_compute_clipped_sides((x1, y1, x2, y2), w, h),
                        )
                    )

                # Rank by combined area and confidence so the main foreground subject is first
                candidates.sort(key=lambda p: p.area_ratio * p.confidence, reverse=True)
                outputs.append((len(candidates), candidates[0]))

        return outputs


_POSE_DETECTOR_CACHE: dict[Path, YoloPoseDetector] = {}
_POSE_DETECTOR_LOCK = threading.Lock()


def get_cached_pose_detector(
    model_path: Path,
    config_dir: Path | None = None,
    conf_threshold: float = 0.35,
) -> YoloPoseDetector:
    """Return a process-wide cached CUDA YoloPoseDetector to avoid repeated model reloads."""
    key = Path(model_path).resolve()
    with _POSE_DETECTOR_LOCK:
        detector = _POSE_DETECTOR_CACHE.get(key)
        if detector is None:
            detector = YoloPoseDetector(
                model_path=key,
                config_dir=config_dir,
                conf_threshold=conf_threshold,
            )
            _POSE_DETECTOR_CACHE[key] = detector
        else:
            detector.conf_threshold = conf_threshold
        return detector

