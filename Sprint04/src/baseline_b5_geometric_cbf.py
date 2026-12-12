# -*- coding: utf-8 -*-
"""
baseline_b5_geometric_cbf.py
Task 3 — Baseline B5: Bộ lọc an toàn Control Barrier Function (CBF-QP) hình học trên 3DGS.
Lấy cảm hứng từ SAFER-Splat (IEEE 2025): sử dụng khoảng cách hình học thuần túy tới
các hạt Gaussian gần nhất (không phân biệt nhãn/rủi ro ngữ nghĩa), tối ưu bằng OSQP.
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree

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
from Sprint03.src.unicycle_sim import wrap_angle

try:
    import osqp
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False


class GeometricCBFPlanner:
    """
    Baseline B5: Geometric CBF-QP trên đám mây 3DGS (không có ngữ nghĩa xác suất).
    Dùng điểm điều khiển tịnh tiến p_ctrl = [x + l*cos(th), y + l*sin(th)]^T để đảm bảo
    cả (v, omega) xuất hiện tuyến tính trong ràng buộc CBF bậc 1.
    """

    baseline_id = "B5"
    baseline_name = "Geom-CBF-QP"

    def __init__(
        self,
        gmap: GaussianMap3D,
        robot_radius: float = 0.25,
        z_min: float = 0.05,
        z_max: float = 1.30,
        opacity_threshold: float = 0.05,
        gamma: float = 1.5,
        lookahead_offset: float = 0.05,
        top_k: int = 16,
        safety_margin: float = 0.01,
        use_global_guide: bool = True,
        guide_resolution: float = 0.05,
    ):
        self.robot_radius = float(robot_radius)
        self.gamma = float(gamma)
        self.lookahead_offset = float(lookahead_offset)
        self.top_k = int(top_k)
        self.safety_margin = float(safety_margin)
        self.use_global_guide = bool(use_global_guide)

        # Trích xuất hạt Gaussian hình học (không đọc sem_labels)
        self.g_xy, self.g_radii, _ = slice_gaussians_for_navigation(
            gmap, z_min=z_min, z_max=z_max, opacity_threshold=opacity_threshold
        )
        self.g_kdtree = cKDTree(self.g_xy) if len(self.g_xy) > 0 else None
        self.max_g_radius = float(np.max(self.g_radii)) if len(self.g_radii) > 0 else 0.0

        # Bản đồ lưới thô sinh hướng dẫn danh định nằm ngoài biên rào CBF để tránh kẹt waypoint góc
        self.guide_grid = Grid2D(gmap.bounds, resolution=guide_resolution)
        raw_occ = rasterize_gaussians_to_mask(self.guide_grid, self.g_xy, self.g_radii)
        self.guide_blocked = self.guide_grid.inflate_mask(
            raw_occ, radius_m=robot_radius + self.lookahead_offset + self.safety_margin + 0.05
        )

    def _solve_cbf_qp(
        self,
        x: float,
        y: float,
        theta: float,
        u_nom: Tuple[float, float],
        v_max: float,
        omega_max: float,
        v_min: float = -0.3,
    ) -> Tuple[float, float]:
        """Giải bài toán tối ưu bậc hai CBF-QP với biến [v, omega, slack]."""
        v_nom, w_nom = float(u_nom[0]), float(u_nom[1])
        if len(self.g_xy) == 0:
            return v_nom, w_nom

        l_off = self.lookahead_offset
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        px = x + l_off * c_th
        py = y + l_off * s_th

        # Lọc Top-K Gaussian gần nhất bằng cKDTree O(log N)
        k = min(self.top_k, len(self.g_xy))
        dists, nearest_idx = self.g_kdtree.query([px, py], k=k)
        if k == 1:
            dists = np.array([dists], dtype=np.float64)
            nearest_idx = np.array([nearest_idx], dtype=np.int64)

        diffs = np.array([px, py], dtype=np.float64) - self.g_xy[nearest_idx]
        safe_radii = self.robot_radius + l_off + self.g_radii[nearest_idx] + self.safety_margin
        clearances = dists - safe_radii

        # Chỉ áp dụng ràng buộc cho các hạt nằm trong phạm vi ảnh hưởng (< 0.8 m)
        active = clearances < 0.8
        if not np.any(active):
            return v_nom, w_nom

        idx = nearest_idx[active]
        diffs_act = diffs[active]
        dists_act = dists[active]
        h_vals = clearances[active]

        # Jacobian của p_ctrl theo u = [v, omega]: J = [[cos, -l*sin], [sin, l*cos]]
        J = np.array([[c_th, -l_off * s_th], [s_th, l_off * c_th]], dtype=np.float64)
        g_vecs = diffs_act / np.maximum(dists_act[:, None], 1e-6)  # (K_act, 2)

        # Ràng buộc CBF: (g_j^T J) u + gamma * h_j + slack >= 0
        A_cbf = g_vecs @ J  # (K_act, 2)

        # Nghiệm tối ưu giải tích tức thì: nếu u_nom đã thỏa tất cả ràng buộc CBF thì giá trị mục tiêu = 0
        if np.all(A_cbf @ np.array([v_nom, w_nom], dtype=np.float64) + self.gamma * h_vals >= 0.0):
            return v_nom, w_nom

        w_omega = 0.35
        rho_slack = 1e4

        if HAS_OSQP:
            n_c = len(idx)
            P = sparse.diags([1.0, w_omega, rho_slack], format="csc")
            q = np.array([-v_nom, -w_omega * w_nom, 0.0], dtype=np.float64)

            # Hàng 0..n_c-1: A_cbf * [v, w] + slack >= -gamma * h_vals
            # Hàng n_c: -v_max <= v <= v_max
            # Hàng n_c+1: -omega_max <= w <= omega_max
            # Hàng n_c+2: 0 <= slack <= inf
            A_top = np.hstack([A_cbf, np.ones((n_c, 1), dtype=np.float64)])
            A_box = np.eye(3, dtype=np.float64)
            A_mat = sparse.csc_matrix(np.vstack([A_top, A_box]))

            l_bound = np.concatenate([-self.gamma * h_vals, [v_min, -omega_max, 0.0]])
            u_bound = np.concatenate([np.full(n_c, np.inf), [v_max, omega_max, np.inf]])

            prob = osqp.OSQP()
            prob.setup(
                P=P, q=q, A=A_mat, l=l_bound, u=u_bound,
                verbose=False, eps_abs=1e-3, eps_rel=1e-3, max_iter=500, polish=False
            )
            res = prob.solve()
            if res.x is not None and not np.any(np.isnan(res.x)):
                return float(np.clip(res.x[0], v_min, v_max)), float(np.clip(res.x[1], -omega_max, omega_max))

        # Fallback sang SciPy SLSQP nếu không dùng OSQP hoặc OSQP không hội tụ
        def obj(z):
            return 0.5 * ((z[0] - v_nom) ** 2 + w_omega * (z[1] - w_nom) ** 2 + rho_slack * (z[2] ** 2))

        cons = {"type": "ineq", "fun": lambda z: A_cbf @ z[:2] + z[2] + self.gamma * h_vals}
        bounds = [(v_min, v_max), (-omega_max, omega_max), (0.0, None)]
        res = minimize(obj, x0=np.array([v_nom, w_nom, 0.0]), method="SLSQP", bounds=bounds, constraints=cons)
        if res.success:
            return float(np.clip(res.x[0], v_min, v_max)), float(np.clip(res.x[1], -omega_max, omega_max))
        return 0.0, float(np.clip(w_nom, -omega_max, omega_max))

    def run_episode(self, episode: Dict, col_gt: CollisionGT, sim: UnicycleSim) -> EpisodeResult:
        sx, sy, _ = episode["start"]
        gx, gy = episode["goal"]

        setup_ms = 0.0
        tracker: Optional[WaypointTracker] = None
        if self.use_global_guide:
            t0 = time.perf_counter()
            waypoints = self.guide_grid.astar_search(self.guide_blocked, (sx, sy), (gx, gy))
            setup_ms = (time.perf_counter() - t0) * 1000.0
            if waypoints is not None:
                tracker = WaypointTracker(waypoints, lookahead_m=0.40)

        def control_fn(s: UnicycleSim, _step: int) -> Tuple[float, float]:
            if tracker is not None:
                u_nom = tracker.get_target_and_control(s)
            else:
                u_nom = s.nominal_controller(gx, gy)
            return self._solve_cbf_qp(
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
            planner_status="ok" if (tracker is not None or not self.use_global_guide) else "fallback_local_cbf",
        )
