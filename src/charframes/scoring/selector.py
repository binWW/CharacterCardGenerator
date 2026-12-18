"""Stage 5 deduplication clustering and configurable diversity-aware keyframe selection."""

from __future__ import annotations

import math

import numpy as np

from charframes.config.settings import AppSettings
from charframes.scoring.models import (
    FaceAngle,
    ScoredCandidate,
    SelectionResult,
    ShotType,
)


def compute_pair_similarity(a: ScoredCandidate, b: ScoredCandidate) -> float:
    """Compute composite visual + temporal similarity in [0, 1] between two candidates."""
    weights_sum = 0.0
    sim_sum = 0.0

    # 1. Perceptual dHash similarity
    if a.dhash is not None and b.dhash is not None:
        hamming_sim = float(np.mean(a.dhash == b.dhash))
        sim_sum += 0.40 * hamming_sim
        weights_sum += 0.40

    # 2. Color histogram intersection similarity
    if a.color_hist is not None and b.color_hist is not None:
        hist_sim = float(np.minimum(a.color_hist, b.color_hist).sum())
        sim_sum += 0.25 * np.clip(hist_sim, 0.0, 1.0)
        weights_sum += 0.25

    # 3. Face descriptor cosine similarity
    fa = a.analysis.face.face_descriptor if a.analysis.face else None
    fb = b.analysis.face.face_descriptor if b.analysis.face else None
    if fa is not None and fb is not None and fa.shape == fb.shape:
        cos_sim = float(np.clip((np.dot(fa, fb) + 1.0) * 0.5, 0.0, 1.0))
        sim_sum += 0.20 * cos_sim
        weights_sum += 0.20

    # 4. Temporal proximity (decays smoothly over ~1.2s)
    dt = abs(a.timestamp_seconds - b.timestamp_seconds)
    time_sim = math.exp(-dt / 1.2)
    sim_sum += 0.15 * time_sim
    weights_sum += 0.15

    return float(np.clip(sim_sum / max(1e-6, weights_sum), 0.0, 1.0))


def _are_near_duplicates(
    a: ScoredCandidate,
    b: ScoredCandidate,
    sim_threshold: float = 0.88,
) -> bool:
    """Decide whether two qualified frames belong to the same near-duplicate cluster."""
    dt = abs(a.timestamp_seconds - b.timestamp_seconds)
    sim = compute_pair_similarity(a, b)

    # Very close in time and visually almost identical
    close_time_threshold = max(0.65, sim_threshold - 0.10)
    if dt <= 0.45 and sim >= close_time_threshold:
        return True
    # Different timestamps but static / nearly identical pose & framing
    if sim >= sim_threshold:
        return True
    if a.dhash is not None and b.dhash is not None:
        dhash_sim = float(np.mean(a.dhash == b.dhash))
        if dhash_sim >= min(0.96, sim_threshold + 0.04) and dt <= 1.2:
            return True
    return False


def deduplicate_candidates(
    qualified: list[ScoredCandidate],
    sim_threshold: float = 0.88,
) -> list[ScoredCandidate]:
    """Cluster near-duplicate frames and retain only the highest-scoring frame per cluster."""
    ranked = sorted(qualified, key=lambda c: c.quality.total_score, reverse=True)
    representatives: list[ScoredCandidate] = []
    for cand in ranked:
        is_dup = any(
            _are_near_duplicates(cand, rep, sim_threshold=sim_threshold)
            for rep in representatives
        )
        if is_dup:
            continue
        representatives.append(cand)
    return representatives


def _min_dissimilarity(cand: ScoredCandidate, chosen: list[ScoredCandidate]) -> float:
    if not chosen:
        return 1.0
    max_sim = max(compute_pair_similarity(cand, other) for other in chosen)
    return float(np.clip(1.0 - max_sim, 0.0, 1.0))


def _weighted_candidate_score(cand: ScoredCandidate, settings: AppSettings) -> float:
    """Combine raw quality score with configurable face-angle and shot-type preference weights."""
    angle_w = settings.angle_weights.for_angle(cand.face_angle.value)
    shot_w = settings.shot_weights.for_shot(cand.shot_type.value)
    # Use geometric blend so shot preference nudges cleanly while angle weight dominates direction
    return cand.quality.total_score * angle_w * (0.7 + 0.3 * shot_w)


def _pick_best_from_pool(
    pool: list[ScoredCandidate],
    chosen: list[ScoredCandidate],
    settings: AppSettings,
    prefer_new_shot_types: bool = True,
) -> ScoredCandidate | None:
    if not pool:
        return None
    chosen_shots = {c.shot_type for c in chosen if c.shot_type != ShotType.UNKNOWN}
    div_w = float(np.clip(settings.selection_tuning.diversity_weight, 0.0, 0.85))
    qual_w = 1.0 - div_w

    def _rank_key(cand: ScoredCandidate) -> float:
        shot_w = settings.shot_weights.for_shot(cand.shot_type.value)
        is_new_shot = (
            prefer_new_shot_types
            and cand.shot_type != ShotType.UNKNOWN
            and cand.shot_type not in chosen_shots
            and shot_w > 0.0
        )
        shot_bonus = (0.12 * shot_w) if is_new_shot else 0.0
        diversity = _min_dissimilarity(cand, chosen)
        weighted_q = _weighted_candidate_score(cand, settings)
        return qual_w * weighted_q + div_w * diversity + shot_bonus

    return max(pool, key=_rank_key)


def select_keyframes(
    scored_candidates: list[ScoredCandidate],
    target_count: int,
    settings: AppSettings,
) -> SelectionResult:
    """Run Stage 5 deduplication and weight-aware diversity slot filling.

    Rules (Section 2.3 & 6.6 + configurable angle/shot weights):
    - Fewer than 3 unique qualified candidates -> fail with insufficient quality message.
    - Angles with weight > 0 fill diversity slots in descending angle-weight order
      (with front face winning ties first); weight == 0 skips that angle slot.
    - Missing shot types with weight > 0 fill next in descending shot-weight order.
    - Remaining slots backfill using weighted quality + diversity; never pad with duplicates.
    """
    min_required = settings.output_rules.min_count
    target = max(min_required, min(settings.output_rules.max_count, target_count))
    sim_threshold = float(
        np.clip(settings.selection_tuning.dedup_similarity_threshold, 0.60, 0.98)
    )

    total_analyzed = len(scored_candidates)
    has_any_person = any(c.analysis.person is not None for c in scored_candidates)
    qualified = [c for c in scored_candidates if c.is_qualified]
    unique_reps = deduplicate_candidates(qualified, sim_threshold=sim_threshold)

    if not has_any_person:
        return SelectionResult(
            success=False,
            selected=[],
            backups=[],
            all_candidates=scored_candidates,
            target_count=target,
            failure_message="未检测到可识别主体人物，请检查视频内容后重试。",
            total_frames_analyzed=total_analyzed,
            qualified_count=0,
            unique_cluster_count=0,
        )

    if len(unique_reps) < min_required:
        return SelectionResult(
            success=False,
            selected=[],
            backups=unique_reps,
            all_candidates=scored_candidates,
            target_count=target,
            failure_message=(
                f"视频质量不足，无法生成可靠人物参考图"
                f"（仅找到 {len(unique_reps)} 张合格且不重复的画面，至少需要 {min_required} 张）。"
            ),
            total_frames_analyzed=total_analyzed,
            qualified_count=len(qualified),
            unique_cluster_count=len(unique_reps),
        )

    remaining = list(unique_reps)
    selected: list[ScoredCandidate] = []

    def _take(cand: ScoredCandidate) -> None:
        selected.append(cand)
        remaining.remove(cand)

    # Step 1 & 2: Angle diversity slots ordered by configurable angle_weights descending
    # (tie-breaker preserves default order: front -> left_45 -> right_45 -> profiles)
    default_angle_order = (
        FaceAngle.FRONT,
        FaceAngle.LEFT_45,
        FaceAngle.RIGHT_45,
        FaceAngle.LEFT_PROFILE,
        FaceAngle.RIGHT_PROFILE,
    )
    active_angles = sorted(
        [a for a in default_angle_order if settings.angle_weights.for_angle(a.value) > 0.0],
        key=lambda a: (
            -settings.angle_weights.for_angle(a.value),
            default_angle_order.index(a),
        ),
    )

    for angle in active_angles:
        if len(selected) >= target:
            break
        pool = [c for c in remaining if c.face_angle == angle]
        if not pool:
            continue
        if not selected:
            pick = max(pool, key=lambda c: _weighted_candidate_score(c, settings))
        else:
            pick = _pick_best_from_pool(pool, selected, settings, prefer_new_shot_types=True)
        if pick is not None:
            _take(pick)

    # Step 3: Shot-type diversity slots ordered by configurable shot_weights descending
    default_shot_order = (ShotType.FULL, ShotType.MEDIUM, ShotType.CLOSE)
    active_shots = sorted(
        [s for s in default_shot_order if settings.shot_weights.for_shot(s.value) > 0.0],
        key=lambda s: (
            -settings.shot_weights.for_shot(s.value),
            default_shot_order.index(s),
        ),
    )
    for shot in active_shots:
        if len(selected) >= target:
            break
        if any(c.shot_type == shot for c in selected):
            continue
        pool = [
            c
            for c in remaining
            if c.shot_type == shot and settings.angle_weights.for_angle(c.face_angle.value) > 0.0
        ]
        pick = _pick_best_from_pool(pool, selected, settings, prefer_new_shot_types=False)
        if pick is not None:
            _take(pick)

    # Step 4: Backfill remaining slots using weighted quality + diversity
    div_w = float(np.clip(settings.selection_tuning.diversity_weight, 0.0, 0.85))
    qual_w = 1.0 - div_w
    while len(selected) < target and remaining:
        # Prefer angles with positive weight; only fall back to zero-weight angles if needed
        positive_pool = [
            c for c in remaining if settings.angle_weights.for_angle(c.face_angle.value) > 0.0
        ]
        search_pool = positive_pool if positive_pool else remaining

        pick = max(
            search_pool,
            key=lambda c: (
                qual_w * _weighted_candidate_score(c, settings)
                + div_w * _min_dissimilarity(c, selected)
            ),
        )
        # Never pad with near-duplicates if similarity is still too high
        if _min_dissimilarity(pick, selected) < 0.14 and len(selected) >= min_required:
            break
        _take(pick)

    # Keep final selected list ordered cleanly by timestamp for intuitive user review
    selected.sort(key=lambda c: c.timestamp_seconds)
    backups = sorted(
        remaining,
        key=lambda c: _weighted_candidate_score(c, settings),
        reverse=True,
    )

    # Build informative notices for Page 3
    notices: list[str] = []
    present_angles = {c.face_angle for c in selected}
    present_shots = {c.shot_type for c in selected}

    if FaceAngle.FRONT not in present_angles and settings.angle_weights.front > 0:
        notices.append("未检测到清晰正脸画面，已按最高质量角度自动补足。")
    has_profile = (
        FaceAngle.LEFT_PROFILE in present_angles
        or FaceAngle.RIGHT_PROFILE in present_angles
    )
    wants_profile = (
        settings.angle_weights.left_profile > 0 or settings.angle_weights.right_profile > 0
    )
    if not has_profile and wants_profile:
        notices.append("未检测到合格侧脸画面，已使用其他清晰且差异较大的角度补足。")
    if ShotType.FULL not in present_shots and settings.shot_weights.full > 0:
        notices.append("未检测到完整全身画面，已保留当前可用的最优景别。")
    if len(selected) < target:
        notices.append(
            f"仅找到 {len(selected)} 张高质量且差异明显的画面"
            f"（少于目标 {target} 张），未用重复或模糊帧凑数。"
        )

    return SelectionResult(
        success=True,
        selected=selected,
        backups=backups,
        all_candidates=scored_candidates,
        target_count=target,
        notices=notices,
        total_frames_analyzed=total_analyzed,
        qualified_count=len(qualified),
        unique_cluster_count=len(unique_reps),
    )
