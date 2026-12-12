# -*- coding: utf-8 -*-
"""
baseline_b1_occupancy_astar.py
Task 1 — Baseline B1: A* trên lưới chiếm chỗ 2D (Occupancy Grid) thuần hình học.
Không sử dụng nhãn ngữ nghĩa; chỉ lọc các hạt Gaussian trong lát cắt chiều cao thân robot.
"""

import time
from typing import Dict

import numpy as np

from Sprint04.src.common import (
    EpisodeResult,
    Grid2D,
    ReplicaGSLoader,
    CollisionGT,
    UnicycleSim,
    WaypointTracker,
    rasterize_gaussians_to_mask,
    run_closed_loop_episode,
    slice_gaussians_for_navigation,
)
from Sprint03.src.replica_loader import GaussianMap3D


class OccupancyAStarPlanner:
    """Baseline B1: Lưới chiếm chỗ 2D thuần hình học + A* 8 hướng + WaypointTracker."""

    baseline_id = "B1"
    baseline_name = "Occupancy-AStar"

    def __init__(
        self,
        gmap: GaussianMap3D,
        resolution: float = 0.05,
        robot_radius: float = 0.25,
        inflation_margin: float = 0.05,
        z_min: float = 0.05,
        z_max: float = 1.30,
        opacity_threshold: float = 0.05,
    ):
        self.grid = Grid2D(gmap.bounds, resolution=resolution)
        xy, radii, _ = slice_gaussians_for_navigation(
            gmap, z_min=z_min, z_max=z_max, opacity_threshold=opacity_threshold
        )
        raw_occ = rasterize_gaussians_to_mask(self.grid, xy, radii)
        self.blocked = self.grid.inflate_mask(raw_occ, radius_m=robot_radius + inflation_margin)

    def run_episode(self, episode: Dict, col_gt: CollisionGT, sim: UnicycleSim) -> EpisodeResult:
        sx, sy, _ = episode["start"]
        gx, gy = episode["goal"]

        t0 = time.perf_counter()
        waypoints = self.grid.astar_search(self.blocked, (sx, sy), (gx, gy))
        plan_ms = (time.perf_counter() - t0) * 1000.0

        if waypoints is None:
            # Không tìm được đường trên lưới chiếm chỗ -> đứng yên và ghi nhận thất bại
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
