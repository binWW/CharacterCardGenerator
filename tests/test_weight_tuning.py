"""Unit tests for configurable angle/shot/quality/penalty weights and instant rescoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from charframes.config import AppPaths, AppSettings, load_settings, save_settings
from charframes.core.pipeline import rescore_and_select, run_analysis_pipeline
from charframes.scoring import (
    FaceAngle,
    QualityBreakdown,
    ScoredCandidate,
    ShotType,
    select_keyframes,
)
from charframes.ui.views import build_tuning_view
from charframes.video import probe_video
from charframes.vision import FaceDetection, FrameAnalysis, PersonDetection


def _make_cand(
    idx: int,
    ts: float,
    angle: FaceAngle,
    shot: ShotType,
    score: float,
    seed: int,
) -> ScoredCandidate:
    rng = np.random.default_rng(seed)
    dhash = rng.integers(0, 2, size=64, dtype=np.int8).astype(bool)
    hist = rng.random(128).astype(np.float32)
    hist /= hist.sum()
    person = PersonDetection(
        bbox_xyxy=(50.0, 20.0, 250.0, 480.0),
        confidence=0.95,
        area_ratio=0.4,
        keypoints=np.ones((17, 3), dtype=np.float32),
    )
    face = FaceDetection(
        bbox_xyxy=(100.0, 40.0, 200.0, 160.0),
        width_px=100.0,
        height_px=120.0,
        landmarks_2d=np.zeros((468, 2), dtype=np.float32),
        yaw_deg=0.0,
        confidence=1.0,
    )
    analysis = FrameAnalysis(
        frame_index=idx,
        timestamp_seconds=ts,
        image_width=400,
        image_height=600,
        person_count=1,
        person=person,
        face=face,
        is_valid_subject=True,
    )
    return ScoredCandidate(
        frame_index=idx,
        timestamp_seconds=ts,
        analysis=analysis,
        face_angle=angle,
        shot_type=shot,
        quality=QualityBreakdown(score, score, score, score, score, 0.0, score),
        is_qualified=True,
        dhash=dhash,
        color_hist=hist,
    )


def test_settings_backward_compatible_and_normalized(tmp_path: Path) -> None:
    # Simulate an older settings.json that lacks angle_weights / shot_weights / penalty_weights
    legacy_file = tmp_path / "settings.json"
    legacy_file.write_text(
        json.dumps({"quality_preset": "balanced", "scoring_weights": {"face_sharpness": 0.6}}),
        encoding="utf-8",
    )
    loaded = load_settings(legacy_file)
    assert loaded.angle_weights.front == 1.20
    assert loaded.shot_weights.full == 1.05
    assert loaded.penalty_weights.eyes_closed == 0.14
    assert abs(sum(loaded.scoring_weights.normalized()) - 1.0) < 1e-6

    # Save modified angle weight and reload
    loaded.angle_weights.left_profile = 0.0
    loaded.angle_weights.front = 1.8
    save_settings(loaded, legacy_file)
    reloaded = load_settings(legacy_file)
    assert reloaded.angle_weights.left_profile == 0.0
    assert reloaded.angle_weights.front == 1.8


def test_angle_weights_control_selection_and_zero_skips_angle() -> None:
    pool = [
        _make_cand(0, 0.5, FaceAngle.FRONT, ShotType.MEDIUM, 0.86, seed=1),
        _make_cand(1, 2.0, FaceAngle.FRONT, ShotType.CLOSE, 0.84, seed=2),
        _make_cand(2, 3.5, FaceAngle.LEFT_45, ShotType.FULL, 0.83, seed=3),
        _make_cand(3, 5.0, FaceAngle.RIGHT_45, ShotType.MEDIUM, 0.82, seed=4),
        _make_cand(4, 6.5, FaceAngle.LEFT_PROFILE, ShotType.MEDIUM, 0.85, seed=5),
    ]

    settings = AppSettings()
    settings.angle_weights.left_profile = 0.0
    settings.angle_weights.front = 1.8
    sel = select_keyframes(pool, target_count=4, settings=settings)

    assert sel.success
    assert len(sel.selected) == 4
    chosen_angles = [c.face_angle for c in sel.selected]
    assert FaceAngle.LEFT_PROFILE not in chosen_angles
    assert chosen_angles.count(FaceAngle.FRONT) == 2


def test_tuning_view_builds(tmp_path: Path) -> None:
    class _DummyPage:
        def update(self) -> None:
            pass

    paths = AppPaths(
        tmp_path,
        tmp_path / "config",
        tmp_path / "models",
        tmp_path / "logs",
        tmp_path / "temp",
    )
    paths.ensure_dirs()
    view = build_tuning_view(
        _DummyPage(),  # type: ignore[arg-type]
        paths,
        AppSettings(),
        has_cached_analysis=True,
    )
    assert view is not None


def test_instant_rescore_on_sample_video(tmp_path: Path) -> None:
    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")
    models_dir = Path("models").resolve()
    if not sample.exists() or not (models_dir / "yolo11s-pose.pt").exists():
        return

    paths = AppPaths(
        base_dir=tmp_path,
        config_dir=tmp_path / "config",
        models_dir=models_dir,
        logs_dir=tmp_path / "logs",
        temp_root_dir=tmp_path / "temp",
    )
    paths.ensure_dirs()
    settings = AppSettings()
    meta = probe_video(sample)

    initial = run_analysis_pipeline(meta, tmp_path / "out", 6, paths, settings)
    assert initial.selection.success
    assert len(initial.extracted_frames) > 0

    # Strongly prioritize front face and re-score instantly without re-running GPU models
    settings.angle_weights.front = 2.0
    settings.angle_weights.left_45 = 0.5
    settings.yaw_thresholds.front_max_abs = 18.0
    rescored = rescore_and_select(initial, settings)

    assert rescored.selection.success
    assert rescored.total_elapsed_seconds < 1.5
    front_count = sum(
        1
        for p in rescored.selected_previews
        if p.candidate.face_angle == FaceAngle.FRONT
    )
    assert front_count >= 1
