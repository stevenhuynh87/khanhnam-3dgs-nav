# -*- coding: utf-8 -*-
"""
evaluator.py
Bộ đánh giá định lượng điều hướng cho Sprint S03–S26 theo Brief Roadmap (Tier B10):
- SR (Success Rate)
- SPL (Success weighted by Path Length — Anderson et al., arXiv:1807.06757)
- CR (Collision Rate)
- SSV (Semantic Safety Violation rate — vi phạm biên an toàn theo lớp trong docs/taxonomy.yaml)
- Min Clearance (khoảng cách tối thiểu tới vật cản GT)
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class EpisodeEvalResult:
    episode_id: str
    success: bool
    collided: bool
    ssv_violated: bool
    path_length_m: float
    shortest_path_m: float
    spl: float
    min_clearance_m: float
    steps: int


def compute_path_length(trajectory_xy: Sequence[Tuple[float, float]]) -> float:
    """Tính tổng chiều dài quỹ đạo thực tế p_i (mét)."""
    if len(trajectory_xy) < 2:
        return 0.0
    pts = np.asarray(trajectory_xy, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def compute_spl(success: bool, shortest_path_m: float, actual_path_m: float) -> float:
    """
    SPL theo Anderson et al. (2018), 'On Evaluation of Embodied Navigation Agents':
        SPL_i = S_i * l_i / max(p_i, l_i)
    """
    if not success:
        return 0.0
    if shortest_path_m <= 1e-9:
        return 1.0
    denom = max(float(actual_path_m), float(shortest_path_m))
    return float(shortest_path_m / denom)


def evaluate_trajectory(
    episode: Dict,
    trajectory_xy: Sequence[Tuple[float, float]],
    collision_gt,
    ssv_margin_m: float = 0.15,
) -> EpisodeEvalResult:
    """Đánh giá một quỹ đạo đã chạy trên bộ kiểm tra va chạm GT."""
    gx, gy = float(episode["goal"][0]), float(episode["goal"][1])
    tol = float(episode.get("goal_tolerance_m", 0.25))
    shortest = float(episode.get("shortest_path_m", episode.get("euclidean_dist_m", 0.0)))

    collided = False
    ssv_violated = False
    min_clear = float("inf")

    for x, y in trajectory_xy:
        is_col, clear_m, _, cls_id = collision_gt.query_clearance(float(x), float(y))
        if clear_m < min_clear:
            min_clear = clear_m
        if is_col:
            collided = True
        if cls_id >= 2 and clear_m < ssv_margin_m:
            ssv_violated = True

    if len(trajectory_xy) == 0:
        min_clear = -collision_gt.robot_radius
        reached = False
    else:
        ex, ey = float(trajectory_xy[-1][0]), float(trajectory_xy[-1][1])
        reached = math.hypot(gx - ex, gy - ey) <= tol

    success = bool(reached and not collided)
    path_len = compute_path_length(trajectory_xy)
    spl = compute_spl(success, shortest, path_len)

    return EpisodeEvalResult(
        episode_id=str(episode.get("episode_id", "unknown")),
        success=success,
        collided=collided,
        ssv_violated=ssv_violated,
        path_length_m=round(path_len, 4),
        shortest_path_m=round(shortest, 4),
        spl=round(spl, 4),
        min_clearance_m=round(float(min_clear), 4),
        steps=len(trajectory_xy),
    )


def aggregate_metrics(results: List[EpisodeEvalResult]) -> Dict[str, float]:
    """Tổng hợp các chỉ số SR, SPL, CR, SSV, Mean/P05 Min Clearance trên toàn bộ tập episode."""
    n = max(1, len(results))
    clears = [r.min_clearance_m for r in results] or [0.0]
    return {
        "num_episodes": len(results),
        "SR": round(sum(1 for r in results if r.success) / n, 4),
        "SPL": round(sum(r.spl for r in results) / n, 4),
        "CR": round(sum(1 for r in results if r.collided) / n, 4),
        "SSV": round(sum(1 for r in results if r.ssv_violated) / n, 4),
        "mean_min_clearance_m": round(float(np.mean(clears)), 4),
        "p05_min_clearance_m": round(float(np.percentile(clears, 5)), 4),
    }
