# -*- coding: utf-8 -*-
"""
pilot_e1_nav.py
Sprint S06 — E1-pilot: Đánh giá điều hướng khép kín với SR, SPL, CR, violation_rate_pct & SSV
so sánh:
  - B1 (`Occupancy-AStar`)
  - B3 (`HardSemantic-AStar`)
  - B5 (`Geom-CBF-QP` — local CBF không global guide)
  - PSSF-E v0 (`A* Guide + SemCal v0 + PSSF + CBF-QP`)
trên 4 scene có nhãn ngữ nghĩa thật 5-6 lớp:
  - Replica-Dataset v1.0 (6 lớp thật): `room0`, `office0`
  - HM3D-Semantics (5-6 lớp thật): `hm3d_GLAQ4DNUx5U_f0`, `hm3d_GLAQ4DNUx5U_f1`
Xuất bảng: results/S06/e1_pilot.parquet và Sprint06/logs/e1_pilot_summary.json
"""

import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.collision_gt import CollisionGT
from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint03.src.unicycle_sim import UnicycleSim
from Sprint04.src.baseline_b1_occupancy_astar import OccupancyAStarPlanner
from Sprint04.src.baseline_b3_semantic_astar import HardSemanticAStarPlanner
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner
from Sprint04.src.common import (
    Grid2D,
    WaypointTracker,
    compute_continuous_geodesic_to_goal_zone,
    load_s04_config,
    load_scene_episodes,
    rasterize_gaussians_to_mask,
    slice_gaussians_for_navigation,
)
from Sprint05.src.lift import (
    generate_orbit_cameras,
    lift_multiview_semantics,
    render_multiview_semantic_observations,
)
from Sprint05.src.pssf import PSSFField
from Sprint06.src.cbf_qp import CBFQPFilter
from Sprint06.src.metrics import (
    SemanticSafetyEvaluator,
    aggregate_navigation_metrics,
    compute_spl,
)
from Sprint06.src.semcal_v0 import extract_semcal_features, load_semcal_v0

SCENES = ["room0", "office0", "hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"]


class PSSFEv0Planner:
    """PSSF-E v0: A* hướng dẫn toàn cục + SemCal v0 (MLP+CE) + PSSF v1 + CBF-QP (cbf_qp.py)."""

    baseline_id = "PSSF-E"
    baseline_name = "PSSF-E-v0-SemCal"

    def __init__(self, gmap, semcal_model, robot_radius: float = 0.25, seed: int = 2026):
        self.robot_radius = float(robot_radius)
        # 1. Lifting 24 views (nhiễu 20%) + hiệu chuẩn xác suất bằng SemCal v0
        cams = generate_orbit_cameras(gmap.bounds, gmap.z_floor, num_views=24, width=160, height=120)
        views = render_multiview_semantic_observations(
            gmap.means, gmap.sem_labels, cams, noise_rate=0.20, seed=seed
        )
        lifted = lift_multiview_semantics(
            gmap.means, gmap.opacities, views, mode="soft_dirichlet",
            alpha_prior=0.05, fallback_labels=gmap.sem_labels,
        )
        z_rel = gmap.compute_relative_height()
        feats = extract_semcal_features(
            lifted.probs, lifted.uncertainty, lifted.view_counts, z_rel, gmap.scales
        )
        cal_probs = semcal_model.predict_probs(feats)
        # Chỉ áp dụng SemCal cho các Gaussian quan sát được; giữ fallback cho điểm khuất
        probs = np.where((lifted.view_counts > 0)[:, None], cal_probs, lifted.probs)

        # 2. Dựng PSSF v1 với SpatialHash2D + Top-10 Log-Mean-Exp (tránh LSE cộng dồn hàng trăm hạt làm bít hành lang hẹp)
        scaled_margins = np.array([0.00, 0.00, 0.04, 0.03, 0.02, 0.08], dtype=np.float64)
        self.pssf = PSSFField(
            gmap.means, gmap.scales, gmap.rotations, gmap.opacities,
            probs, sem_uncertainty=lifted.uncertainty, z_rel=z_rel,
            robot_radius=robot_radius, kappa=25.0, beta_uncertainty=0.04,
            cell_size=0.50, query_radius=1.00, safety_margins=scaled_margins,
        )
        self.cbf = CBFQPFilter(gamma=2.5, lookahead_offset=0.05, v_min=-0.30, v_max=1.00, omega_max=2.00)

        # 3. Lưới hướng dẫn toàn cục nhận biết ngữ nghĩa (tránh deadlock cục bộ như B5)
        self.grid = Grid2D(gmap.bounds, resolution=0.05)
        xy, radii, sem = slice_gaussians_for_navigation(gmap, z_min=0.15, z_max=1.30, opacity_threshold=0.20)
        hard_mask = np.isin(sem, [2, 3, 5])
        soft_mask = sem == 4
        raw_hard = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=hard_mask, min_count=2)
        raw_soft = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=soft_mask, min_count=2)
        self.blocked_primary = self.grid.inflate_mask(raw_hard, radius_m=robot_radius + 0.08) | self.grid.inflate_mask(raw_soft, radius_m=robot_radius + 0.03)
        self.blocked_fallback = self.grid.inflate_mask(raw_hard, radius_m=robot_radius + 0.04) | self.grid.inflate_mask(raw_soft, radius_m=robot_radius)

        # Trường chi phí mềm tránh đồ dễ vỡ (class 5) & rèm/cây (class 4)
        raw_frag = rasterize_gaussians_to_mask(self.grid, xy, radii, selected_mask=(sem == 5), min_count=2)
        self.cell_cost = np.zeros((self.grid.height, self.grid.width), dtype=np.float64)
        self.cell_cost[self.grid.inflate_mask(raw_soft, radius_m=robot_radius + 0.15)] = 1.5
        self.cell_cost[self.grid.inflate_mask(raw_frag, radius_m=robot_radius + 0.28)] = 5.0

    def _query_pssf_topk(self, x: float, y: float, top_k: int = 10):
        """Truy vấn PSSF trên Top-K hạt gần nhất từ SpatialHash2D (Log-Mean-Exp tránh trừ oan log(N)/kappa)."""
        from Sprint05.src.ellipsoid_dist import ellipsoid_signed_distance_and_grad
        cand = self.pssf.spatial_hash.query_radius(x, y, self.pssf.query_radius)
        if len(cand) == 0:
            return 2.0, np.zeros(2, dtype=np.float64)
        d, grads = ellipsoid_signed_distance_and_grad(
            np.array([x, y], dtype=np.float64),
            self.pssf.centers_xy[cand],
            self.pssf.inv_cov_2d[cand],
        )
        h_i = d - self.pssf.robot_radius - self.pssf.m_bar[cand]
        if len(h_i) > top_k:
            sel = np.argpartition(h_i, top_k)[:top_k]
            h_i = h_i[sel]
            grads = grads[sel]
            w_i = self.pssf.w_bar[cand[sel]]
        else:
            w_i = self.pssf.w_bar[cand]
        k = self.pssf.kappa
        scaled = -k * h_i
        m_max = float(np.max(scaled))
        exps = w_i * np.exp(scaled - m_max)
        w_sum = float(np.sum(w_i)) + 1e-12
        exps_sum = float(np.sum(exps)) + 1e-12
        h_val = -(m_max + math.log(exps_sum / w_sum)) / k
        weights = exps / exps_sum
        grad_h = np.sum(weights[:, None] * grads, axis=0)
        return float(h_val), grad_h

    def run_episode(self, ep: Dict, col_gt: CollisionGT, sim: UnicycleSim, ssv_eval: SemanticSafetyEvaluator) -> Dict:
        sx, sy, stheta = ep["start"]
        gx, gy = ep["goal"]
        max_steps = int(ep.get("max_steps", 400))
        goal_tol = float(ep.get("goal_tolerance_m", 0.25))
        shortest_s03_m = float(ep.get("shortest_path_m", ep["euclidean_dist_m"]))
        shortest_m = compute_continuous_geodesic_to_goal_zone(
            col_gt,
            (float(sx), float(sy)),
            (float(gx), float(gy)),
            robot_radius=sim.robot_radius,
            goal_tolerance_m=goal_tol,
        )

        t_plan0 = time.perf_counter()
        waypoints = self.grid.astar_search(self.blocked_primary, (sx, sy), (gx, gy), cell_cost=self.cell_cost)
        if waypoints is None:
            waypoints = self.grid.astar_search(self.blocked_fallback, (sx, sy), (gx, gy), cell_cost=self.cell_cost)
        setup_ms = (time.perf_counter() - t_plan0) * 1000.0

        tracker = WaypointTracker(waypoints, lookahead_m=0.38) if waypoints is not None else None
        sim.reset(sx, sy, stheta)
        lats: List[float] = []
        goal_reached = False

        for step_idx in range(max_steps):
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True
                break
            t0 = time.perf_counter()
            u_nom = tracker.get_target_and_control(sim) if tracker is not None else sim.nominal_controller(gx, gy)
            px, py = self.cbf.control_point(sim.state.x, sim.state.y, sim.state.theta)
            hv, gh = self._query_pssf_topk(px, py, top_k=10)
            res = self.cbf.filter_from_barrier(
                sim.state.theta, u_nom, hv, gh,
                v_min=sim.v_min, v_max=sim.v_max, omega_max=sim.omega_max,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(dt_ms + setup_ms if step_idx == 0 else dt_ms)
            sim.step(res.v, res.omega)

        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True

        traj_xy = sim.get_trajectory_xy()
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        ssv = ssv_eval.evaluate_ssv(traj_xy)
        is_free = bool(ev["is_collision_free"])
        success = bool(goal_reached and is_free)
        lat_arr = np.asarray(lats, dtype=np.float64) if lats else np.array([setup_ms])

        return {
            "baseline_id": self.baseline_id,
            "baseline_name": self.baseline_name,
            "scene_name": ep["scene_name"],
            "episode_id": ep["episode_id"],
            "success": success,
            "goal_reached": goal_reached,
            "is_collision_free": is_free,
            "spl": round(compute_spl(success, float(ev["path_length_m"]), shortest_m), 4),
            "path_length_m": round(float(ev["path_length_m"]), 4),
            "shortest_path_m": round(shortest_m, 4),
            "shortest_path_s03_grid_m": round(shortest_s03_m, 4),
            "collision_steps": int(ev["collision_steps"]),
            "violation_rate_pct": float(ev["violation_rate_pct"]),
            "min_clearance_m": float(ev["min_clearance_m"]),
            "ssv_rate_pct": ssv["ssv_rate_pct"],
            "ssv_weighted": ssv["ssv_weighted"],
            "ssv_fragile_pct": ssv["ssv_fragile_pct"],
            "min_fragile_dist_m": ssv["min_fragile_dist_m"],
            "num_steps": int(ev["num_steps"]),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        }


def _eval_s04_planner_with_ssv(planner, ep: Dict, col_gt: CollisionGT, sim: UnicycleSim, ssv_eval: SemanticSafetyEvaluator) -> Dict:
    res = planner.run_episode(ep, col_gt, sim)
    traj_xy = sim.get_trajectory_xy()
    ssv = ssv_eval.evaluate_ssv(traj_xy)
    return {
        "baseline_id": res.baseline_id,
        "baseline_name": res.baseline_name,
        "scene_name": res.scene_name,
        "episode_id": res.episode_id,
        "success": res.success,
        "goal_reached": res.goal_reached,
        "is_collision_free": res.is_collision_free,
        "spl": res.spl,
        "path_length_m": res.path_length_m,
        "shortest_path_m": res.shortest_path_m,
        "shortest_path_s03_grid_m": res.shortest_path_s03_grid_m,
        "collision_steps": res.collision_steps,
        "violation_rate_pct": res.violation_rate_pct,
        "min_clearance_m": res.min_clearance_m,
        "ssv_rate_pct": ssv["ssv_rate_pct"],
        "ssv_weighted": ssv["ssv_weighted"],
        "ssv_fragile_pct": ssv["ssv_fragile_pct"],
        "min_fragile_dist_m": ssv["min_fragile_dist_m"],
        "num_steps": res.num_steps,
        "latency_p50_ms": res.plan_latency_p50_ms,
        "latency_p99_ms": res.plan_latency_p99_ms,
    }


def run_pilot_e1(episodes_per_scene: int = 25) -> str:
    cfg = load_s04_config()
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    cbf_cfg = cfg["cbf_geometric"]
    loader = ReplicaGSLoader()

    ckpt_path = os.path.join(ROOT_DIR, "Sprint06", "checkpoints", "semcal_v0.pt")
    semcal_model = load_semcal_v0(ckpt_path)

    all_rows: List[Dict] = []
    summary: List[Dict] = []

    print("=" * 108)
    print(f"  E1-PILOT — SO SANH B1, B3, B5 vs PSSF-E v0 (SR, SPL, Viol, SSV) | {episodes_per_scene} eps/scene")
    print("=" * 108)

    for sc in SCENES:
        gmap = loader.load_scene(sc, use_v1_semantic=True)
        col_gt = CollisionGT(sc, robot_radius=robot_cfg["radius_m"])
        episodes = load_scene_episodes(sc, limit=episodes_per_scene)
        ssv_eval = SemanticSafetyEvaluator(
            gmap.means[:, :2],
            gmap.sem_labels,
            z_rel=gmap.compute_relative_height(),
            opacities=gmap.opacities,
            robot_radius=robot_cfg["radius_m"],
        )
        sim = UnicycleSim(
            dt=robot_cfg["dt_s"],
            v_max=robot_cfg["v_max_mps"],
            omega_max=robot_cfg["omega_max_radps"],
            robot_radius=robot_cfg["radius_m"],
        )

        planners = [
            ("B1", OccupancyAStarPlanner(
                gmap, resolution=grid_cfg["resolution_m"], robot_radius=robot_cfg["radius_m"],
                inflation_margin=grid_cfg["inflation_margin_m"], z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
            )),
            ("B3", HardSemanticAStarPlanner(
                gmap, resolution=grid_cfg["resolution_m"], robot_radius=robot_cfg["radius_m"],
                inflation_margin=grid_cfg["inflation_margin_m"], z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
            )),
            ("B5", GeometricCBFPlanner(
                gmap, robot_radius=robot_cfg["radius_m"], z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
                gamma=cbf_cfg["gamma"], lookahead_offset=cbf_cfg["lookahead_offset_m"],
                top_k=cbf_cfg["top_k_gaussians"], safety_margin=cbf_cfg["safety_margin_m"],
                use_global_guide=False,
            )),
            ("PSSF-E", PSSFEv0Planner(gmap, semcal_model, robot_radius=robot_cfg["radius_m"])),
        ]

        for bid, pl in planners:
            sc_rows: List[Dict] = []
            for ep in episodes:
                if bid == "PSSF-E":
                    r = pl.run_episode(ep, col_gt, sim, ssv_eval)
                else:
                    r = _eval_s04_planner_with_ssv(pl, ep, col_gt, sim, ssv_eval)
                sc_rows.append(r)
                all_rows.append(r)

            agg = aggregate_navigation_metrics(sc_rows)
            agg["baseline_id"] = bid
            agg["baseline_name"] = pl.baseline_name
            agg["scene_name"] = sc
            agg["latency_p50_ms"] = round(float(np.median([x["latency_p50_ms"] for x in sc_rows])), 3)
            agg["latency_p99_ms"] = round(float(np.percentile([x["latency_p99_ms"] for x in sc_rows], 99)), 3)
            summary.append(agg)
            print(
                f" [{bid:<6}] {sc:<20} | SR={agg['sr_pct']:5.1f}% | SPL={agg['spl']:.3f} | "
                f"Viol={agg['violation_rate_pct']:5.2f}% | SSV={agg['ssv_rate_pct']:5.1f}% "
                f"(Frag={agg['ssv_fragile_pct']:5.1f}%, W={agg['ssv_weighted']:.3f}) | "
                f"Lat P50={agg['latency_p50_ms']:5.2f}ms",
                flush=True,
            )

    df = pd.DataFrame(all_rows)
    out_parquet = os.path.join(ROOT_DIR, "results", "S06", "e1_pilot.parquet")
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    df.to_parquet(out_parquet, index=False)

    out_json = os.path.join(ROOT_DIR, "Sprint06", "logs", "e1_pilot_summary.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 108)
    print(f"[V] Da luu {len(df)} dong E1-pilot vao: {out_parquet}")
    print(f"[V] Da luu tom tat E1-pilot vao    : {out_json}")
    return out_parquet


if __name__ == "__main__":
    run_pilot_e1()
