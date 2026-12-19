"""Tests for Stages 3-6: tagging, quality scoring, dedup/selection, UI views, and E2E pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from charframes.config import AppPaths, AppSettings, FaceYawThresholds
from charframes.core.pipeline import CandidatePreview, run_analysis_pipeline
from charframes.export import ExportFrameSpec, ExportResult, export_selected_frames
from charframes.scoring import (
    FaceAngle,
    QualityBreakdown,
    ScoredCandidate,
    ShotType,
    classify_face_angle,
    classify_shot_type,
    deduplicate_candidates,
    score_frame,
    select_keyframes,
)
from charframes.ui.views import (
    ImportJobConfig,
    build_complete_view,
    build_progress_view,
    build_review_view,
)
from charframes.video import ExtractedFrame, probe_video
from charframes.vision import FaceDetection, FrameAnalysis, PersonDetection
from charframes.vision.models import (
    KP_LEFT_ANKLE,
    KP_LEFT_EYE,
    KP_LEFT_HIP,
    KP_LEFT_KNEE,
    KP_LEFT_SHOULDER,
    KP_NOSE,
    KP_RIGHT_ANKLE,
    KP_RIGHT_EYE,
    KP_RIGHT_HIP,
    KP_RIGHT_KNEE,
    KP_RIGHT_SHOULDER,
)


def _dummy_face(yaw: float | None, pitch: float = 0.0) -> FaceDetection:
    return FaceDetection(
        bbox_xyxy=(100.0, 50.0, 220.0, 180.0),
        width_px=120.0,
        height_px=130.0,
        landmarks_2d=np.zeros((468, 2), dtype=np.float32),
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=0.0,
        confidence=1.0,
    )


def _dummy_person(
    has_hips: bool = False,
    has_lower: bool = False,
    bbox_bottom: float = 400.0,
) -> PersonDetection:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[KP_NOSE] = [200.0, 90.0, 0.9]
    kps[KP_LEFT_EYE] = [180.0, 80.0, 0.9]
    kps[KP_RIGHT_EYE] = [220.0, 80.0, 0.9]
    kps[KP_LEFT_SHOULDER] = [160.0, 180.0, 0.9]
    kps[KP_RIGHT_SHOULDER] = [240.0, 180.0, 0.9]
    if has_hips:
        kps[KP_LEFT_HIP] = [170.0, 320.0, 0.9]
        kps[KP_RIGHT_HIP] = [230.0, 320.0, 0.9]
    if has_lower:
        kps[KP_LEFT_KNEE] = [170.0, 440.0, 0.9]
        kps[KP_RIGHT_KNEE] = [230.0, 440.0, 0.9]
        kps[KP_LEFT_ANKLE] = [170.0, 560.0, 0.85]
        kps[KP_RIGHT_ANKLE] = [230.0, 560.0, 0.85]
    return PersonDetection(
        bbox_xyxy=(120.0, 40.0, 280.0, bbox_bottom),
        confidence=0.92,
        area_ratio=0.35,
        keypoints=kps,
    )


def test_face_angle_classification() -> None:
    th = FaceYawThresholds(front_max_abs=15.0, angle_45_max_abs=45.0)
    assert classify_face_angle(_dummy_face(0.0), th) == FaceAngle.FRONT
    assert classify_face_angle(_dummy_face(-15.0), th) == FaceAngle.FRONT
    assert classify_face_angle(_dummy_face(15.0), th) == FaceAngle.FRONT
    assert classify_face_angle(_dummy_face(-28.0), th) == FaceAngle.LEFT_45
    assert classify_face_angle(_dummy_face(32.0), th) == FaceAngle.RIGHT_45
    assert classify_face_angle(_dummy_face(-58.0), th) == FaceAngle.LEFT_PROFILE
    assert classify_face_angle(_dummy_face(62.0), th) == FaceAngle.RIGHT_PROFILE
    assert classify_face_angle(_dummy_face(None), th) == FaceAngle.UNKNOWN
    assert classify_face_angle(_dummy_face(5.0, pitch=65.0), th) == FaceAngle.UNKNOWN


def test_shot_type_classification() -> None:
    assert classify_shot_type(_dummy_person(False, False, 300.0), 400, 600) == ShotType.CLOSE
    assert classify_shot_type(_dummy_person(True, False, 400.0), 400, 600) == ShotType.MEDIUM
    assert classify_shot_type(_dummy_person(True, True, 580.0), 400, 600) == ShotType.FULL
    assert classify_shot_type(None, 400, 600) == ShotType.UNKNOWN


def test_quality_scoring_prefers_sharp_over_blurry() -> None:
    settings = AppSettings()
    # High-contrast warm skin-toned textured synthetic image
    sharp_img = np.full((480, 360, 3), (220, 175, 150), dtype=np.uint8)
    for y in range(0, 480, 10):
        cv2.line(sharp_img, (0, y), (360, y), (165, 125, 105), 2)
    for x in range(0, 360, 12):
        cv2.line(sharp_img, (x, 0), (x, 480), (240, 198, 172), 1)
    blurry_img = cv2.GaussianBlur(sharp_img, (31, 31), 12.0)

    person = _dummy_person(True, False, 420.0)
    face = _dummy_face(0.0)
    analysis = FrameAnalysis(
        frame_index=0,
        timestamp_seconds=1.0,
        image_width=360,
        image_height=480,
        person_count=1,
        person=person,
        face=face,
        is_valid_subject=True,
    )

    sharp_cand = score_frame(ExtractedFrame(0, 1.0, 0, sharp_img, 360, 480), analysis, settings)
    blur_cand = score_frame(ExtractedFrame(1, 2.0, 1, blurry_img, 360, 480), analysis, settings)
    assert sharp_cand.quality.face_sharpness > blur_cand.quality.face_sharpness + 0.35
    assert sharp_cand.quality.total_score > blur_cand.quality.total_score + 0.25


def _make_scored(
    idx: int,
    ts: float,
    angle: FaceAngle,
    shot: ShotType,
    score: float,
    hash_seed: int,
    qualified: bool = True,
) -> ScoredCandidate:
    rng = np.random.default_rng(hash_seed)
    dhash = rng.integers(0, 2, size=64, dtype=np.int8).astype(bool)
    hist = rng.random(128).astype(np.float32)
    hist /= hist.sum()
    analysis = FrameAnalysis(
        frame_index=idx,
        timestamp_seconds=ts,
        image_width=400,
        image_height=600,
        person_count=1,
        person=_dummy_person(),
        face=_dummy_face(0.0),
        is_valid_subject=qualified,
    )
    return ScoredCandidate(
        frame_index=idx,
        timestamp_seconds=ts,
        analysis=analysis,
        face_angle=angle,
        shot_type=shot,
        quality=QualityBreakdown(score, score, score, score, score, 0.0, score),
        is_qualified=qualified,
        dhash=dhash,
        color_hist=hist,
    )


def test_dedup_and_diversity_selection_rules() -> None:
    settings = AppSettings()

    # Duplicate pair with identical dhash/hist close in time -> only higher score survives
    c1 = _make_scored(0, 1.0, FaceAngle.FRONT, ShotType.MEDIUM, 0.72, hash_seed=10)
    c2 = _make_scored(1, 1.2, FaceAngle.FRONT, ShotType.MEDIUM, 0.91, hash_seed=10)
    reps = deduplicate_candidates([c1, c2])
    assert len(reps) == 1
    assert reps[0].frame_index == 1

    # Insufficient (<3) fails cleanly
    low_sel = select_keyframes([c1, c2], target_count=6, settings=settings)
    assert not low_sel.success
    assert "视频质量不足" in low_sel.failure_message

    # Rich set covers front first + left_45 + right_45 + full/medium/close
    pool = [
        _make_scored(0, 0.5, FaceAngle.FRONT, ShotType.MEDIUM, 0.90, hash_seed=1),
        _make_scored(1, 2.0, FaceAngle.LEFT_45, ShotType.CLOSE, 0.85, hash_seed=2),
        _make_scored(2, 3.5, FaceAngle.RIGHT_45, ShotType.FULL, 0.84, hash_seed=3),
        _make_scored(3, 5.0, FaceAngle.RIGHT_PROFILE, ShotType.MEDIUM, 0.80, hash_seed=4),
        _make_scored(4, 7.0, FaceAngle.FRONT, ShotType.CLOSE, 0.88, hash_seed=5),
        _make_scored(5, 9.0, FaceAngle.LEFT_45, ShotType.FULL, 0.82, hash_seed=6),
    ]
    sel = select_keyframes(pool, target_count=4, settings=settings)
    assert sel.success
    assert len(sel.selected) == 4
    selected_angles = {c.face_angle for c in sel.selected}
    assert FaceAngle.FRONT in selected_angles
    assert FaceAngle.LEFT_45 in selected_angles
    assert FaceAngle.RIGHT_45 in selected_angles


def test_stage6_ui_views_construct_cleanly(tmp_path: Path) -> None:
    class _DummyPage:
        def __init__(self) -> None:
            self.services: list = []

        def update(self) -> None:
            pass

    page = _DummyPage()
    settings = AppSettings()
    paths = AppPaths(
        tmp_path,
        tmp_path / "config",
        tmp_path / "models",
        tmp_path / "logs",
        tmp_path / "temp",
    )
    paths.ensure_dirs()

    sample = Path("demo_samples/head_pose_female_demo_22s.mp4")
    if not sample.exists():
        return
    meta = probe_video(sample)
    job = ImportJobConfig(video=meta, output_count=6, output_dir=tmp_path / "out")

    prog_view, token = build_progress_view(
        page,  # type: ignore[arg-type]
        job,
        paths,
        settings,
        on_complete=lambda _: None,
        on_cancelled=lambda _: None,
        on_back_to_import=lambda: None,
    )
    assert prog_view is not None
    assert not token.is_cancelled

    # Build review view with synthetic previews
    cands = [
        _make_scored(i, float(i), FaceAngle.FRONT, ShotType.MEDIUM, 0.85, hash_seed=i + 20)
        for i in range(4)
    ]
    sel = select_keyframes(cands, target_count=3, settings=settings)
    from charframes.core.pipeline import AnalysisPipelineResult
    from charframes.vision import VisionTimingStats

    fake_jpeg = b"\xff\xd8\xff\xd9"
    res = AnalysisPipelineResult(
        video=meta,
        output_dir=tmp_path / "out",
        target_count=3,
        selection=sel,
        timing=VisionTimingStats(4, 1.0, 1.0, 2.0, 4),
        total_elapsed_seconds=2.5,
        selected_previews=[CandidatePreview(c, fake_jpeg) for c in sel.selected],
        backup_previews=[CandidatePreview(c, fake_jpeg) for c in sel.backups],
    )
    rev_view = build_review_view(
        page,  # type: ignore[arg-type]
        res,
        settings,
        on_exported=lambda _: None,
        on_reanalyze=lambda: None,
        on_back_to_import=lambda: None,
    )
    assert rev_view is not None

    done_view = build_complete_view(
        ExportResult(
            output_dir=tmp_path / "out",
            exported_files=[tmp_path / "a.png"],
            metadata_path=tmp_path / "metadata.json",
        ),
        on_reanalyze=lambda: None,
        on_import_new=lambda: None,
    )
    assert done_view is not None


def test_end_to_end_pipeline_on_sample_video(tmp_path: Path) -> None:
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

    progress_events: list[float] = []
    result = run_analysis_pipeline(
        video=meta,
        output_dir=tmp_path / "CharacterFrames",
        target_count=6,
        paths=paths,
        settings=settings,
        progress_cb=lambda p: progress_events.append(p.progress),
    )

    assert result.selection.success
    assert 3 <= len(result.selected_previews) <= 6
    assert result.total_elapsed_seconds < 120.0
    assert progress_events and progress_events[-1] == 1.0
    # Temp directory must be empty after pipeline completes
    assert list(paths.temp_root_dir.iterdir()) == []

    # Export all selected frames at native resolution and verify PNG + metadata.json
    specs = [
        ExportFrameSpec(
            timestamp_seconds=p.candidate.timestamp_seconds,
            face_angle=p.candidate.face_angle.value,
            shot_type=p.candidate.shot_type.value,
            quality_score=p.candidate.quality.total_score,
        )
        for p in result.selected_previews
    ]
    exp = export_selected_frames(meta, specs, tmp_path / "CharacterFrames")
    assert len(exp.exported_files) == len(specs)
    for png in exp.exported_files:
        with Image.open(png) as im:
            assert im.size == (meta.display_width, meta.display_height)
    assert exp.metadata_path is not None and exp.metadata_path.exists()
    md = json.loads(exp.metadata_path.read_text(encoding="utf-8"))
    assert md["output_count"] == len(specs)
    assert md["source_video"] == meta.file_name
