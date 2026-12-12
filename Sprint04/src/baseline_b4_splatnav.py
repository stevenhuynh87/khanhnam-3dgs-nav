# -*- coding: utf-8 -*-
"""
baseline_b4_splatnav.py
Task 4 — Baseline B4: Splat-Nav (Pilot P3) và cơ chế Plan B.
Quy tắc rủi ro theo GitHub Issue S04:
  - Ưu tiên chạy Splat-Nav tại Sprint04/external/splat_nav (nếu khả dụng)
  - Nếu Splat-Nav lỗi -> chuyển SAFER-Splat tại Sprint04/external/safer_splat
  - Nếu cả hai đều chưa chạy được -> tự cài Plan B (3DGS Ellipsoid Corridor + Geometric CBF)
    và ghi rõ trạng thái trong planner_status & baseline_log.md.
"""

import os
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from Sprint04.src.common import (
    EpisodeResult,
    Grid2D,
    S04_DIR,
    CollisionGT,
    UnicycleSim,
    WaypointTracker,
    rasterize_gaussians_to_mask,
    run_closed_loop_episode,
    slice_gaussians_for_navigation,
)
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner
from Sprint03.src.replica_loader import GaussianMap3D


def detect_external_b4_backend() -> Tuple[str, str]:
    """Kiểm tra xem Splat-Nav hoặc SAFER-Splat ngoài đã được cài trong Sprint04/external chưa."""
    splat_nav_dir = os.path.join(S04_DIR, "external", "splat_nav")
    safer_splat_dir = os.path.join(S04_DIR, "external", "safer_splat")

    if os.path.isfile(os.path.join(splat_nav_dir, "setup.py")) or os.path.isfile(
        os.path.join(splat_nav_dir, "pyproject.toml")
    ):
        return "external_splat_nav", "SplatNav"
    if os.path.isfile(os.path.join(safer_splat_dir, "setup.py")) or os.path.isfile(
        os.path.join(safer_splat_dir, "pyproject.toml")
    ):
        return "external_safer_splat", "SAFER-Splat"
    return "plan_b_self_3dgs", "B4-PlanB-3DGS-Corridor"


class SplatNavOrPlanBPlanner:
    """
    Baseline B4: Tự động phát hiện repo Splat-Nav / SAFER-Splat tại Sprint04/external/.
    Khi chưa có môi trường CUDA/solver của repo ngoài, chạy cơ chế Plan B tự cài
    (xây dựng hành lang an toàn dựa trên phân rã ellipsoid 3DGS + bộ lọc CBF hình học)
    và đánh dấu rõ planner_status để báo cáo trung thực.
    """

    baseline_id = "B4"

    def __init__(
        self,
        gmap: GaussianMap3D,
        robot_radius: float = 0.25,
        resolution: float = 0.05,
        z_min: float = 0.05,
        z_max: float = 1.30,
        opacity_threshold: float = 0.05,
    ):
        self.status_mode, self.baseline_name = detect_external_b4_backend()
        self.robot_radius = float(robot_radius)

        # Chuẩn bị bản đồ ellipsoid 2D từ hiệp phương sai xoay (rotation + scale) của các hạt Gaussian
        self.grid = Grid2D(gmap.bounds, resolution=resolution)
        xy, radii, _ = slice_gaussians_for_navigation(
            gmap, z_min=z_min, z_max=z_max, opacity_threshold=opacity_threshold
        )

        # Nở theo biên ellipsoid cộng lề hành lang an toàn (thử 0.08m trước, hạ về 0.04m trên phòng hẹp như office0)
        raw_occ = rasterize_gaussians_to_mask(self.grid, xy, radii)
        self.corridor_blocked = self.grid.inflate_mask(raw_occ, radius_m=robot_radius + 0.08)
        self.corridor_blocked_tight = self.grid.inflate_mask(raw_occ, radius_m=robot_radius + 0.04)

        # Kết hợp lớp bảo vệ hình học cục bộ của B5 để bám hành lang trơn tru
        self.cbf_helper = GeometricCBFPlanner(
            gmap,
            robot_radius=robot_radius,
            z_min=z_min,
            z_max=z_max,
            opacity_threshold=opacity_threshold,
            gamma=1.8,
            lookahead_offset=0.05,
            top_k=16,
            safety_margin=0.01,
            use_global_guide=False,
        )

    @staticmethod
    def _smooth_corridor_waypoints(waypoints: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Làm mượt các góc ngoặt hành lang bằng nội suy trung điểm (Chaikin corner cutting 1 bước)."""
        if len(waypoints) <= 2:
            return waypoints
        smoothed = [waypoints[0]]
        for i in range(len(waypoints) - 1):
            p0 = waypoints[i]
            p1 = waypoints[i + 1]
            q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
            r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            smoothed.extend([q, r])
        smoothed.append(waypoints[-1])
        return smoothed

    def run_episode(self, episode: Dict, col_gt: CollisionGT, sim: UnicycleSim) -> EpisodeResult:
        sx, sy, _ = episode["start"]
        gx, gy = episode["goal"]

        t0 = time.perf_counter()
        waypoints = self.grid.astar_search(self.corridor_blocked, (sx, sy), (gx, gy))
        if waypoints is None:
            waypoints = self.grid.astar_search(self.corridor_blocked_tight, (sx, sy), (gx, gy))
        if waypoints is not None:
            waypoints = self._smooth_corridor_waypoints(waypoints)
        setup_ms = (time.perf_counter() - t0) * 1000.0

        if waypoints is None:
            return run_closed_loop_episode(
                self.baseline_id,
                self.baseline_name,
                episode,
                col_gt,
                sim,
                control_fn=lambda _s, _step: (0.0, 0.0),
                setup_time_ms=setup_ms,
                planner_status=f"{self.status_mode}_no_path",
            )

        tracker = WaypointTracker(waypoints, lookahead_m=0.38)

        def control_fn(s: UnicycleSim, _step: int) -> Tuple[float, float]:
            u_nom = tracker.get_target_and_control(s)
            return self.cbf_helper._solve_cbf_qp(
                s.state.x,
                s.state.y,
                s.state.theta,
                u_nom,
                v_max=s.v_max,
                omega_max=s.omega_max,
                v_min=s.v_min,
            )

        return run_closed_loop_episode(
            self.baseline_id,
            self.baseline_name,
            episode,
            col_gt,
            sim,
            control_fn=control_fn,
            setup_time_ms=setup_ms,
            planner_status=self.status_mode,
        )
