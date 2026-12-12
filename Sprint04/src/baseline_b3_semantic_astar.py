# -*- coding: utf-8 -*-
"""
baseline_b3_semantic_astar.py
Task 2 — Baseline B3: A* trên lưới ngữ nghĩa gán nhãn cứng (Hard-Label Semantic Grid).
Dùng trực tiếp nhãn phân lớp rời rạc sem_labels mà không có phân bố xác suất hay hiệu chuẩn SemCal.
"""

import time
from typing import Dict

import numpy as np

from Sprint04.src.common import (
    EpisodeResult,
    Grid2D,
    CollisionGT,
    UnicycleSim,
    WaypointTracker,
    rasterize_gaussians_to_mask,
    run_closed_loop_episode,
    slice_gaussians_for_navigation,
)
from Sprint03.src.replica_loader import GaussianMap3D


class HardSemanticAStarPlanner:
    """Baseline B3: A* lưới ngữ nghĩa nhãn cứng (floor/rug đi được, curtain_plant chi phí cao, vật cứng chặn)."""

    baseline_id = "B3"
    baseline_name = "HardSemantic-AStar"

    def __init__(
        self,
        gmap: GaussianMap3D,
        resolution: float = 0.05,
        robot_radius: float = 0.25,
        inflation_margin: float = 0.05,
        z_min: float = 0.05,
        z_max: float = 1.30,
        opacity_threshold: float = 0.05,
        label_noise_rate: float = 0.0,
        seed: int = 42,
    ):
        self.grid = Grid2D(gmap.bounds, resolution=resolution)
        xy, radii, sem = slice_gaussians_for_navigation(
            gmap, z_min=z_min, z_max=z_max, opacity_threshold=opacity_threshold
        )

        if label_noise_rate > 0.0 and len(sem) > 0:
            rng = np.random.default_rng(seed)
            sem = sem.copy()
            flip = rng.random(len(sem)) < label_noise_rate
            # Mô phỏng lỗi gán nhãn cứng: nhầm vật cản cứng (2,3,5) thành floor/rug (0,1)
            sem[flip] = rng.integers(0, 2, size=int(np.sum(flip)), dtype=np.int32)

        # Vật cản cứng: 2 (wall), 3 (furniture), 5 (fragile_electronic)
        hard_mask = np.isin(sem, [2, 3, 5])
        # Vật cản mềm: 4 (curtain_plant) - vẫn tránh nhưng cho phép đi sát hơn
        soft_mask = sem == 4

        raw_hard = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=hard_mask)
        raw_soft = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=soft_mask)

        blocked_hard = self.grid.inflate_mask(raw_hard, radius_m=robot_radius + inflation_margin)
        blocked_soft = self.grid.inflate_mask(raw_soft, radius_m=robot_radius)
        self.blocked = blocked_hard | blocked_soft

        # Thêm trường chi phí mềm xung quanh vật thể dễ vỡ (class 5) & rèm/cây (class 4)
        fragile_mask = sem == 5
        raw_fragile = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=fragile_mask)
        fragile_halo = self.grid.inflate_mask(raw_fragile, radius_m=robot_radius + 0.25)
        soft_halo = self.grid.inflate_mask(raw_soft, radius_m=robot_radius + 0.15)

        self.cell_cost = np.zeros((self.grid.height, self.grid.width), dtype=np.float64)
        self.cell_cost[soft_halo] = 1.5
        self.cell_cost[fragile_halo] = 4.0

    def run_episode(self, episode: Dict, col_gt: CollisionGT, sim: UnicycleSim) -> EpisodeResult:
        sx, sy, _ = episode["start"]
        gx, gy = episode["goal"]

        t0 = time.perf_counter()
        waypoints = self.grid.astar_search(self.blocked, (sx, sy), (gx, gy), cell_cost=self.cell_cost)
        plan_ms = (time.perf_counter() - t0) * 1000.0

        if waypoints is None:
            return run_closed_loop_episode(
                self.baseline_id,
                self.baseline_name,
                episode,
                col_gt,
                sim,
                control_fn=lambda _sim, _step: (0.0, 0.0),
                setup_time_ms=plan_ms,
                planner_status="no_path",
            )

        tracker = WaypointTracker(waypoints, lookahead_m=0.35)
        return run_closed_loop_episode(
            self.baseline_id,
            self.baseline_name,
            episode,
            col_gt,
            sim,
            control_fn=lambda s, _step: tracker.get_target_and_control(s),
            setup_time_ms=plan_ms,
            planner_status="ok",
        )
