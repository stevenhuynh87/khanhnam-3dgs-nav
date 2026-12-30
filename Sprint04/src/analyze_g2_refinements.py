# -*- coding: utf-8 -*-
"""
analyze_g2_refinements.py
Thí nghiệm chuẩn hóa cho bảng Gate G2 (phản hồi Issue #4 ngày 17/12 & 24/12/2026):
  1. [High] Đọc trực tiếp risk_weight (w_k) và safety_margin_m (m_k) từ docs/taxonomy.yaml
     và chỉ dùng đúng 3 chỉ số SSV chuẩn trong docs/metrics_ssv.md:
       - ssv_rate_pct
       - ssv_weighted
       - ssv_fragile_pct (r_robot + m_5 = 0.50 m)
  2. [High] Bảng G2 cấu hình chung (xuất từng episode tại results/S04/g2_baselines.parquet):
       - B1_CBF: Occupancy-AStar (0.30 m, min_count=2) + Tracker (0.15 m) + Geom-CBF-QP
       - B3_CBF: HardSemantic-AStar (0.30 m, min_count=2) + Tracker (0.15 m) + Geom-CBF-QP
       - B5_LocalCBF: Geom-CBF-QP thuần không global guide (use_global_guide=False)
  3. [High] Đối chứng công bằng B3 vs B1 trên CẢ 2 mức lookahead (0.35 m + CBF và 0.15 m + CBF)
     cùng exact_planned_path:
       - Báo cả tập 50 episode lẫn so sánh theo cặp trên tập con `both_reached` (cả B1 và B3
         cùng tới đích, loại nhiễu do episode kẹt)
       - Báo rõ số episode có ssv_fragile_pct > 0
  4. [Medium] Thử lưới mịn 0.025 m trên room0 (giảm sai số làm tròn ô so với vùng CBF 0.31-0.36 m)
     và phân tách nguyên nhân no_path (0.30 / 0.35 / 0.40 m): start/goal bị chặn gốc, không cứu
     được sau _find_nearest_free, hay lối đi bị bịt; giải thích rõ 34/50 (0.35 m) vs 33/50 (0.40 m).
  5. [Medium] Xuất results/S04/g2_baselines.parquet (300 dòng) & Sprint04/logs/g2_refinements_analysis.json.
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    S04_DIR,
    CollisionGT,
    ReplicaGSLoader,
    UnicycleSim,
    WaypointTracker,
    compute_continuous_geodesic_to_goal_zone,
    compute_spl,
    load_s04_config,
    load_scene_episodes,
    slice_gaussians_for_navigation,
)
from Sprint04.src.baseline_b1_occupancy_astar import OccupancyAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b3_semantic_astar import HardSemanticAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner  # noqa: E402


OBSTACLE_CLASSES = (2, 3, 4, 5)


def load_taxonomy_ssv_params(taxonomy_path: Optional[str] = None) -> Tuple[Dict[int, float], Dict[int, float], float]:
    """Đọc trực tiếp risk_weight (w_k), safety_margin_m (m_k) và robot.radius_m từ docs/taxonomy.yaml."""
    path = taxonomy_path or os.path.join(ROOT_DIR, "docs", "taxonomy.yaml")
    with open(path, "r", encoding="utf-8") as f:
        tax = yaml.safe_load(f)
    robot_radius = float(tax["robot"]["radius_m"])
    classes = tax["classes"]
    weights: Dict[int, float] = {}
    margins: Dict[int, float] = {}
    for cid in OBSTACLE_CLASSES:
        c = classes[cid] if cid in classes else classes[str(cid)]
        weights[cid] = float(c["risk_weight"])
        margins[cid] = float(c["safety_margin_m"])
    return weights, margins, robot_radius


def build_semantic_kdtrees(
    gmap,
    z_min: float,
    z_max: float,
    opacity_threshold: float,
) -> Dict[int, Optional[cKDTree]]:
    """Xây cKDTree cho từng lớp vật cản (2, 3, 4, 5) trong lát cắt chiều cao thân robot."""
    xy, _, sem = slice_gaussians_for_navigation(
        gmap, z_min=z_min, z_max=z_max, opacity_threshold=opacity_threshold
    )
    trees: Dict[int, Optional[cKDTree]] = {}
    for cls_id in OBSTACLE_CLASSES:
        pts = xy[sem == cls_id]
        trees[cls_id] = cKDTree(pts) if len(pts) > 0 else None
    return trees


def compute_official_ssv(
    traj_xy: np.ndarray,
    sem_trees: Dict[int, Optional[cKDTree]],
    weights: Dict[int, float],
    margins: Dict[int, float],
    robot_radius: float = 0.25,
) -> Dict[str, float]:
    """
    Tính chính xác 3 chỉ số SSV định nghĩa trong docs/metrics_ssv.md (tham số đọc từ docs/taxonomy.yaml):
      1. ssv_rate_pct: (100 / T) * sum_t I[exists k in {2,3,4,5}: d_k(p_t) < r_robot + m_k]
      2. ssv_weighted: (1 / T) * sum_t sum_{k in {2,3,4,5}} w_k * max(0, ((r_robot + m_k) - d_k(p_t)) / m_k)
      3. ssv_fragile_pct: (100 / T) * sum_t I[d_5(p_t) < r_robot + m_5]
    """
    n_pts = len(traj_xy)
    if n_pts == 0:
        return {
            "ssv_rate_pct": 0.0,
            "ssv_weighted": 0.0,
            "ssv_fragile_pct": 0.0,
            "fragile_min_clr_m": float("nan"),
        }

    ssv_hit = np.zeros(n_pts, dtype=bool)
    ssv_score = np.zeros(n_pts, dtype=np.float64)
    fragile_hit = np.zeros(n_pts, dtype=bool)
    fragile_min_clr = float("nan")

    for cid in OBSTACLE_CLASSES:
        tree = sem_trees.get(cid)
        if tree is None:
            continue
        m_k = margins[cid]
        w_k = weights[cid]
        if m_k <= 0.0:
            continue
        dists, _ = tree.query(traj_xy, k=1)
        thresh = robot_radius + m_k
        hit = dists < thresh
        ssv_hit |= hit
        ssv_score += w_k * np.maximum(0.0, (thresh - dists) / m_k)
        if cid == 5:
            fragile_hit = hit
            fragile_min_clr = float(np.min(dists) - robot_radius)

    return {
        "ssv_rate_pct": round(100.0 * float(np.mean(ssv_hit)), 4),
        "ssv_weighted": round(float(np.mean(ssv_score)), 4),
        "ssv_fragile_pct": round(100.0 * float(np.mean(fragile_hit)), 4),
        "fragile_min_clr_m": round(fragile_min_clr, 4) if not math.isnan(fragile_min_clr) else float("nan"),
    }


def sample_exact_polyline(
    waypoints: List[Tuple[float, float]],
    goal_xy: Tuple[float, float],
    goal_tol: float = 0.25,
    step_m: float = 0.05,
) -> np.ndarray:
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    pts = [waypoints[0]]
    for i in range(len(waypoints) - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-9:
            continue
        n = max(1, int(math.ceil(seg_len / step_m)))
        for k in range(1, n + 1):
            a = k / n
            px = x0 * (1.0 - a) + x1 * a
            py = y0 * (1.0 - a) + y1 * a
            pts.append((px, py))
            if math.hypot(px - gx, py - gy) <= goal_tol:
                return np.asarray(pts, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def run_planner_episode(
    baseline_id: str,
    baseline_name: str,
    planner,
    cbf_filter: Optional[GeometricCBFPlanner],
    episode: Dict,
    col_gt: CollisionGT,
    sim: UnicycleSim,
    sem_trees: Dict[int, Optional[cKDTree]],
    weights: Dict[int, float],
    margins: Dict[int, float],
    mode: str,
    lookahead_m: float,
    shortest_m: float,
) -> Dict:
    sx, sy, stheta = episode["start"]
    gx, gy = episode["goal"]
    max_steps = int(episode.get("max_steps", 400))
    goal_tol = float(episode.get("goal_tolerance_m", 0.25))

    t0 = time.perf_counter()
    cell_cost = getattr(planner, "cell_cost", None)
    waypoints = planner.grid.astar_search(planner.blocked, (sx, sy), (gx, gy), cell_cost=cell_cost)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    if waypoints is None:
        traj_xy = np.array([[float(sx), float(sy)]], dtype=np.float64)
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        ssv = compute_official_ssv(traj_xy, sem_trees, weights, margins, robot_radius=sim.robot_radius)
        return {
            "baseline_id": baseline_id,
            "baseline_name": baseline_name,
            "scene_name": episode["scene_name"],
            "episode_id": episode["episode_id"],
            "success": False,
            "goal_reached": False,
            "is_collision_free": bool(ev["is_collision_free"]),
            "spl": 0.0,
            "path_length_m": 0.0,
            "shortest_path_m": round(shortest_m, 4),
            "collision_steps": int(ev["collision_steps"]),
            "violation_rate_pct": float(ev["violation_rate_pct"]),
            "min_clearance_m": float(ev["min_clearance_m"]),
            "num_steps": 1,
            "sim_time_s": 0.0,
            "plan_latency_p50_ms": round(plan_ms, 4),
            "plan_latency_p95_ms": round(plan_ms, 4),
            "plan_latency_p99_ms": round(plan_ms, 4),
            "cbf_active_pct": 0.0,
            "cbf_stall_pct": 0.0,
            "planner_status": "no_path",
            **ssv,
        }

    if mode == "exact_path":
        traj_xy = sample_exact_polyline(waypoints, (gx, gy), goal_tol=goal_tol, step_m=0.05)
        goal_reached = bool(math.hypot(traj_xy[-1, 0] - gx, traj_xy[-1, 1] - gy) <= goal_tol + 1e-3)
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        is_cf = bool(ev["is_collision_free"])
        success = bool(goal_reached and is_cf)
        spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)
        ssv = compute_official_ssv(traj_xy, sem_trees, weights, margins, robot_radius=sim.robot_radius)
        return {
            "baseline_id": baseline_id,
            "baseline_name": baseline_name,
            "scene_name": episode["scene_name"],
            "episode_id": episode["episode_id"],
            "success": success,
            "goal_reached": goal_reached,
            "is_collision_free": is_cf,
            "spl": round(spl, 4),
            "path_length_m": round(float(ev["path_length_m"]), 4),
            "shortest_path_m": round(shortest_m, 4),
            "collision_steps": int(ev["collision_steps"]),
            "violation_rate_pct": float(ev["violation_rate_pct"]),
            "min_clearance_m": float(ev["min_clearance_m"]),
            "num_steps": int(len(traj_xy)),
            "sim_time_s": round(len(traj_xy) * sim.dt, 3),
            "plan_latency_p50_ms": round(plan_ms, 4),
            "plan_latency_p95_ms": round(plan_ms, 4),
            "plan_latency_p99_ms": round(plan_ms, 4),
            "cbf_active_pct": 0.0,
            "cbf_stall_pct": 0.0,
            "planner_status": "ok",
            **ssv,
        }

    sim.reset(sx, sy, stheta)
    tracker = WaypointTracker(waypoints, lookahead_m=lookahead_m)
    step_lat_ms: List[float] = []
    cbf_active_steps = 0
    cbf_stall_steps = 0
    goal_reached = False

    for step_idx in range(max_steps):
        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True
            break
        t_s = time.perf_counter()
        u_nom = tracker.get_target_and_control(sim)
        if mode == "tracker_cbf" and cbf_filter is not None:
            v_cmd, w_cmd = cbf_filter._solve_cbf_qp(
                sim.state.x, sim.state.y, sim.state.theta, u_nom,
                v_max=sim.v_max, omega_max=sim.omega_max, v_min=sim.v_min,
            )
            if math.hypot(v_cmd - u_nom[0], w_cmd - u_nom[1]) > 1e-3:
                cbf_active_steps += 1
            if abs(v_cmd) < 0.02:
                cbf_stall_steps += 1
        else:
            v_cmd, w_cmd = u_nom
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        step_lat_ms.append(dt_ms + plan_ms if step_idx == 0 else dt_ms)
        sim.step(v_cmd, w_cmd)

    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
        goal_reached = True

    traj_xy = sim.get_trajectory_xy()
    ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
    is_cf = bool(ev["is_collision_free"])
    success = bool(goal_reached and is_cf)
    spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)
    ssv = compute_official_ssv(traj_xy, sem_trees, weights, margins, robot_radius=sim.robot_radius)
    n_ctrl = max(1, len(step_lat_ms))
    lat_arr = np.asarray(step_lat_ms, dtype=np.float64) if step_lat_ms else np.array([plan_ms])

    return {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "scene_name": episode["scene_name"],
        "episode_id": episode["episode_id"],
        "success": success,
        "goal_reached": goal_reached,
        "is_collision_free": is_cf,
        "spl": round(spl, 4),
        "path_length_m": round(float(ev["path_length_m"]), 4),
        "shortest_path_m": round(shortest_m, 4),
        "collision_steps": int(ev["collision_steps"]),
        "violation_rate_pct": float(ev["violation_rate_pct"]),
        "min_clearance_m": float(ev["min_clearance_m"]),
        "num_steps": int(ev["num_steps"]),
        "sim_time_s": round(float(sim.state.t), 3),
        "plan_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "plan_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "plan_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "cbf_active_pct": round(100.0 * cbf_active_steps / n_ctrl, 2),
        "cbf_stall_pct": round(100.0 * cbf_stall_steps / n_ctrl, 2),
        "planner_status": "ok",
        **ssv,
    }


def run_b5_pure_local_episode(
    b5_local: GeometricCBFPlanner,
    episode: Dict,
    col_gt: CollisionGT,
    sim: UnicycleSim,
    sem_trees: Dict[int, Optional[cKDTree]],
    weights: Dict[int, float],
    margins: Dict[int, float],
    shortest_m: float,
) -> Dict:
    """Chạy B5 thuần cục bộ (use_global_guide=False) — không dùng A* guide, chỉ nominal_controller + Geom-CBF-QP."""
    sx, sy, stheta = episode["start"]
    gx, gy = episode["goal"]
    max_steps = int(episode.get("max_steps", 400))
    goal_tol = float(episode.get("goal_tolerance_m", 0.25))

    sim.reset(sx, sy, stheta)
    step_lat_ms: List[float] = []
    cbf_active_steps = 0
    cbf_stall_steps = 0
    goal_reached = False

    for _ in range(max_steps):
        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True
            break
        t_s = time.perf_counter()
        u_nom = sim.nominal_controller(gx, gy)
        v_cmd, w_cmd = b5_local._solve_cbf_qp(
            sim.state.x, sim.state.y, sim.state.theta, u_nom,
            v_max=sim.v_max, omega_max=sim.omega_max, v_min=sim.v_min,
        )
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        step_lat_ms.append(dt_ms)
        if math.hypot(v_cmd - u_nom[0], w_cmd - u_nom[1]) > 1e-3:
            cbf_active_steps += 1
        if abs(v_cmd) < 0.02:
            cbf_stall_steps += 1
        sim.step(v_cmd, w_cmd)

    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
        goal_reached = True

    traj_xy = sim.get_trajectory_xy()
    ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
    is_cf = bool(ev["is_collision_free"])
    success = bool(goal_reached and is_cf)
    spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)
    ssv = compute_official_ssv(traj_xy, sem_trees, weights, margins, robot_radius=sim.robot_radius)
    n_ctrl = max(1, len(step_lat_ms))
    lat_arr = np.asarray(step_lat_ms, dtype=np.float64) if step_lat_ms else np.array([0.0])

    return {
        "baseline_id": "B5_LocalCBF",
        "baseline_name": "Geom-CBF-QP (Local, no guide)",
        "scene_name": episode["scene_name"],
        "episode_id": episode["episode_id"],
        "success": success,
        "goal_reached": goal_reached,
        "is_collision_free": is_cf,
        "spl": round(spl, 4),
        "path_length_m": round(float(ev["path_length_m"]), 4),
        "shortest_path_m": round(shortest_m, 4),
        "collision_steps": int(ev["collision_steps"]),
        "violation_rate_pct": float(ev["violation_rate_pct"]),
        "min_clearance_m": float(ev["min_clearance_m"]),
        "num_steps": int(ev["num_steps"]),
        "sim_time_s": round(float(sim.state.t), 3),
        "plan_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "plan_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "plan_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "cbf_active_pct": round(100.0 * cbf_active_steps / n_ctrl, 2),
        "cbf_stall_pct": round(100.0 * cbf_stall_steps / n_ctrl, 2),
        "planner_status": "local_cbf_only",
        **ssv,
    }


def summarize_rows(rows: List[Dict]) -> Dict:
    return {
        "num_episodes": len(rows),
        "no_path_count": sum(1 for r in rows if r["planner_status"] == "no_path"),
        "sr_pct": round(100.0 * float(np.mean([r["success"] for r in rows])), 2),
        "goal_reached_pct": round(100.0 * float(np.mean([r["goal_reached"] for r in rows])), 2),
        "collision_free_pct": round(100.0 * float(np.mean([r["is_collision_free"] for r in rows])), 2),
        "spl": round(float(np.mean([r["spl"] for r in rows])), 4),
        "violation_rate_pct": round(float(np.mean([r["violation_rate_pct"] for r in rows])), 2),
        "avg_min_clearance_m": round(float(np.mean([r["min_clearance_m"] for r in rows])), 4),
        "avg_path_length_m": round(float(np.mean([r["path_length_m"] for r in rows])), 4),
        "ssv_rate_pct": round(float(np.mean([r["ssv_rate_pct"] for r in rows])), 2),
        "ssv_weighted": round(float(np.mean([r["ssv_weighted"] for r in rows])), 4),
        "ssv_fragile_pct": round(float(np.mean([r["ssv_fragile_pct"] for r in rows])), 2),
        "episodes_with_ssv_fragile_gt0": sum(1 for r in rows if r["ssv_fragile_pct"] > 0.0),
        "fragile_min_clr_m": round(float(np.nanmean([r["fragile_min_clr_m"] for r in rows])), 4),
        "cbf_active_pct": round(float(np.mean([r["cbf_active_pct"] for r in rows])), 2),
        "cbf_stall_pct": round(float(np.mean([r["cbf_stall_pct"] for r in rows])), 2),
        "p50_ms": round(float(np.median([r["plan_latency_p50_ms"] for r in rows])), 3),
        "p99_ms": round(float(np.percentile([r["plan_latency_p99_ms"] for r in rows], 99)), 3),
    }


def paired_b1_vs_b3(rows_b1: List[Dict], rows_b3: List[Dict]) -> Dict:
    """So sánh theo cặp B3 vs B1 chỉ trên các episode mà CẢ B1 và B3 đều tới đích."""
    map1 = {r["episode_id"]: r for r in rows_b1}
    map3 = {r["episode_id"]: r for r in rows_b3}
    paired_ids = [eid for eid in map1 if map1[eid]["goal_reached"] and map3[eid]["goal_reached"]]
    if not paired_ids:
        return {"n_paired": 0}
    p1 = [map1[e] for e in paired_ids]
    p3 = [map3[e] for e in paired_ids]
    b3_better_frag = sum(1 for a, b in zip(p1, p3) if b["ssv_fragile_pct"] < a["ssv_fragile_pct"] - 1e-6)
    b1_better_frag = sum(1 for a, b in zip(p1, p3) if a["ssv_fragile_pct"] < b["ssv_fragile_pct"] - 1e-6)
    tie_frag = len(paired_ids) - b3_better_frag - b1_better_frag

    b3_better_w = sum(1 for a, b in zip(p1, p3) if b["ssv_weighted"] < a["ssv_weighted"] - 1e-6)
    b1_better_w = sum(1 for a, b in zip(p1, p3) if a["ssv_weighted"] < b["ssv_weighted"] - 1e-6)
    tie_w = len(paired_ids) - b3_better_w - b1_better_w
    return {
        "n_paired": len(paired_ids),
        "b1_only_reached": sum(1 for eid in map1 if map1[eid]["goal_reached"] and not map3[eid]["goal_reached"]),
        "b3_only_reached": sum(1 for eid in map1 if map3[eid]["goal_reached"] and not map1[eid]["goal_reached"]),
        "b1_ssv_rate_pct": round(float(np.mean([r["ssv_rate_pct"] for r in p1])), 2),
        "b3_ssv_rate_pct": round(float(np.mean([r["ssv_rate_pct"] for r in p3])), 2),
        "b1_ssv_weighted": round(float(np.mean([r["ssv_weighted"] for r in p1])), 4),
        "b3_ssv_weighted": round(float(np.mean([r["ssv_weighted"] for r in p3])), 4),
        "b1_ssv_fragile_pct": round(float(np.mean([r["ssv_fragile_pct"] for r in p1])), 2),
        "b3_ssv_fragile_pct": round(float(np.mean([r["ssv_fragile_pct"] for r in p3])), 2),
        "b1_episodes_fragile_gt0": sum(1 for r in p1 if r["ssv_fragile_pct"] > 0.0),
        "b3_episodes_fragile_gt0": sum(1 for r in p3 if r["ssv_fragile_pct"] > 0.0),
        "fragile_win_tie_loss_b3": {"b3_better": b3_better_frag, "tie": tie_frag, "b1_better": b1_better_frag},
        "ssv_weighted_win_tie_loss_b3": {"b3_better": b3_better_w, "tie": tie_w, "b1_better": b1_better_w},
    }


def analyze_no_path_breakdown(planner, episodes: List[Dict]) -> Dict:
    """
    Phân tách chính xác nguyên nhân no_path:
      - raw_start_blocked_count / raw_goal_blocked_count: ô gốc của start/goal nằm trong vùng blocked
      - unrescuable_start_or_goal_count: sau _find_nearest_free(max_r=8) vẫn bị chặn
      - corridor_sealed_count: cả start và goal sau snap đều trống nhưng A* không có đường nối
    """
    grid = planner.grid
    blocked = planner.blocked
    raw_start_blk = 0
    raw_goal_blk = 0
    unrescuable = 0
    corridor_sealed = 0
    no_path_eps: Dict[str, Dict] = {}

    for ep in episodes:
        sx, sy, _ = ep["start"]
        gx, gy = ep["goal"]
        s0 = grid.world_to_grid(sx, sy)
        g0 = grid.world_to_grid(gx, gy)
        s_raw = bool(blocked[s0[1], s0[0]])
        g_raw = bool(blocked[g0[1], g0[0]])
        if s_raw:
            raw_start_blk += 1
        if g_raw:
            raw_goal_blk += 1

        s_snap = grid._find_nearest_free(blocked, s0[0], s0[1], max_r=8)
        g_snap = grid._find_nearest_free(blocked, g0[0], g0[1], max_r=8)
        s_unresc = bool(blocked[s_snap[1], s_snap[0]])
        g_unresc = bool(blocked[g_snap[1], g_snap[0]])

        cell_cost = getattr(planner, "cell_cost", None)
        wp = grid.astar_search(blocked, (sx, sy), (gx, gy), cell_cost=cell_cost)
        if wp is None:
            if s_unresc or g_unresc:
                unrescuable += 1
                cause = "start_or_goal_unrescuable"
            else:
                corridor_sealed += 1
                cause = "corridor_sealed"
            no_path_eps[ep["episode_id"]] = {
                "cause": cause,
                "raw_start_blocked": s_raw,
                "raw_goal_blocked": g_raw,
                "start_cell": list(s0),
                "start_snapped": list(s_snap),
                "goal_cell": list(g0),
                "goal_snapped": list(g_snap),
            }

    return {
        "no_path_total": len(no_path_eps),
        "raw_start_blocked_count": raw_start_blk,
        "raw_goal_blocked_count": raw_goal_blk,
        "unrescuable_start_or_goal_count": unrescuable,
        "corridor_sealed_count": corridor_sealed,
        "no_path_episode_ids": sorted(no_path_eps.keys()),
        "no_path_details": no_path_eps,
    }


def run_scene(scene_name: str, cfg: Dict, weights: Dict[int, float], margins: Dict[int, float]) -> Tuple[str, Dict, List[Dict]]:
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    cbf_cfg = cfg["cbf_geometric"]
    loader = ReplicaGSLoader()

    print(f"\n==================== SCENE: {scene_name} ====================", flush=True)
    gmap = loader.load_scene(scene_name, use_v1_semantic=True)
    col_gt = CollisionGT(scene_name, robot_radius=robot_cfg["radius_m"])
    episodes = load_scene_episodes(scene_name, limit=cfg["episodes_per_scene"])
    sim = UnicycleSim(
        dt=robot_cfg["dt_s"],
        v_max=robot_cfg["v_max_mps"],
        omega_max=robot_cfg["omega_max_radps"],
        robot_radius=robot_cfg["radius_m"],
    )
    sem_trees = build_semantic_kdtrees(
        gmap, robot_cfg["z_min_m"], robot_cfg["z_max_m"], grid_cfg["opacity_threshold"]
    )
    shortest_cache = {
        ep["episode_id"]: compute_continuous_geodesic_to_goal_zone(
            col_gt,
            (float(ep["start"][0]), float(ep["start"][1])),
            (float(ep["goal"][0]), float(ep["goal"][1])),
            robot_radius=sim.robot_radius,
            goal_tolerance_m=float(ep.get("goal_tolerance_m", 0.25)),
        )
        for ep in episodes
    }

    # Bộ lọc Geom-CBF-QP thuần (use_global_guide=False) cho bảng G2
    b5_local = GeometricCBFPlanner(
        gmap,
        robot_radius=robot_cfg["radius_m"],
        z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"],
        opacity_threshold=grid_cfg["opacity_threshold"],
        gamma=cbf_cfg["gamma"],
        lookahead_offset=cbf_cfg["lookahead_offset_m"],
        top_k=cbf_cfg["top_k_gaussians"],
        safety_margin=cbf_cfg["safety_margin_m"],
        use_global_guide=False,
    )

    # 1. B5 thuần cục bộ (G2)
    b5_rows = [
        run_b5_pure_local_episode(
            b5_local, ep, col_gt, sim, sem_trees, weights, margins, shortest_cache[ep["episode_id"]]
        )
        for ep in episodes
    ]
    b5_sum = summarize_rows(b5_rows)
    print(
        f"  [{scene_name}] B5_LocalCBF (no guide) | SR={b5_sum['sr_pct']:5.1f}% | Viol={b5_sum['violation_rate_pct']:5.2f}% | "
        f"SPL={b5_sum['spl']:.4f} | SSV_rate={b5_sum['ssv_rate_pct']:5.2f}% | SSV_w={b5_sum['ssv_weighted']:.4f} | "
        f"SSV_frag={b5_sum['ssv_fragile_pct']:5.2f}% ({b5_sum['episodes_with_ssv_fragile_gt0']}/50 ep)",
        flush=True,
    )

    # 2. B1 & B3 trên cấu hình chung G2 (0.15 + CBF), đối chứng 0.35 + CBF, và exact_planned_path
    b1 = OccupancyAStarPlanner(
        gmap, resolution=grid_cfg["resolution_m"], robot_radius=robot_cfg["radius_m"],
        inflation_margin=grid_cfg["inflation_margin_m"], z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
    )
    b3 = HardSemanticAStarPlanner(
        gmap, resolution=grid_cfg["resolution_m"], robot_radius=robot_cfg["radius_m"],
        inflation_margin=grid_cfg["inflation_margin_m"], z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
    )

    modes_out: Dict = {}
    g2_parquet_rows: List[Dict] = []

    for mode_key, sim_mode, la in (
        ("tracker_0.15_plus_cbf", "tracker_cbf", 0.15),
        ("tracker_0.35_plus_cbf", "tracker_cbf", 0.35),
        ("exact_planned_path", "exact_path", 0.35),
    ):
        r_b1 = [
            run_planner_episode(
                "B1_CBF" if mode_key == "tracker_0.15_plus_cbf" else "B1",
                "Occupancy-AStar+CBF" if mode_key == "tracker_0.15_plus_cbf" else "Occupancy-AStar",
                b1, b5_local, ep, col_gt, sim, sem_trees, weights, margins, sim_mode, la, shortest_cache[ep["episode_id"]]
            )
            for ep in episodes
        ]
        r_b3 = [
            run_planner_episode(
                "B3_CBF" if mode_key == "tracker_0.15_plus_cbf" else "B3",
                "HardSemantic-AStar+CBF" if mode_key == "tracker_0.15_plus_cbf" else "HardSemantic-AStar",
                b3, b5_local, ep, col_gt, sim, sem_trees, weights, margins, sim_mode, la, shortest_cache[ep["episode_id"]]
            )
            for ep in episodes
        ]
        if mode_key == "tracker_0.15_plus_cbf":
            g2_parquet_rows.extend(r_b1)
            g2_parquet_rows.extend(r_b3)
            g2_parquet_rows.extend(b5_rows)

        s1 = summarize_rows(r_b1)
        s3 = summarize_rows(r_b3)
        paired = paired_b1_vs_b3(r_b1, r_b3)
        modes_out[mode_key] = {"B1": s1, "B3": s3, "paired_both_reached": paired}
        print(
            f"  [{scene_name}] {mode_key:<21} | B1 SR={s1['sr_pct']:5.1f}% SSV_frag={s1['ssv_fragile_pct']:5.2f}% ({s1['episodes_with_ssv_fragile_gt0']}/50) SSV_w={s1['ssv_weighted']:.4f} | "
            f"B3 SR={s3['sr_pct']:5.1f}% SSV_frag={s3['ssv_fragile_pct']:5.2f}% ({s3['episodes_with_ssv_fragile_gt0']}/50) SSV_w={s3['ssv_weighted']:.4f} | "
            f"Paired(n={paired['n_paired']}): frag {paired.get('b1_ssv_fragile_pct','-')}%->{paired.get('b3_ssv_fragile_pct','-')}%",
            flush=True,
        )

    # 3. Phân tách no_path cho inflation 0.30 / 0.35 / 0.40 m (lưới 0.05 m)
    no_path_breakdown: Dict = {}
    for infl_r in (0.30, 0.35, 0.40):
        margin = round(infl_r - robot_cfg["radius_m"], 4)
        p_b1 = OccupancyAStarPlanner(
            gmap, resolution=0.05, robot_radius=robot_cfg["radius_m"],
            inflation_margin=margin, z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
        )
        no_path_breakdown[f"{infl_r:.2f}m"] = analyze_no_path_breakdown(p_b1, episodes)

    # So sánh chính xác sự khác biệt tập no_path giữa 0.35m và 0.40m
    set_35 = set(no_path_breakdown["0.35m"]["no_path_episode_ids"])
    set_40 = set(no_path_breakdown["0.40m"]["no_path_episode_ids"])
    diff_35_vs_40 = {
        "only_in_0.35m_not_0.40m": sorted(set_35 - set_40),
        "only_in_0.40m_not_0.35m": sorted(set_40 - set_35),
        "details_only_in_0.35m": {e: no_path_breakdown["0.35m"]["no_path_details"][e] for e in sorted(set_35 - set_40)},
        "details_only_in_0.40m": {e: no_path_breakdown["0.40m"]["no_path_details"][e] for e in sorted(set_40 - set_35)},
    }
    print(
        f"  [{scene_name}] no_path breakdown | 0.30m={no_path_breakdown['0.30m']['no_path_total']} | "
        f"0.35m={no_path_breakdown['0.35m']['no_path_total']} (unresc={no_path_breakdown['0.35m']['unrescuable_start_or_goal_count']}, sealed={no_path_breakdown['0.35m']['corridor_sealed_count']}) | "
        f"0.40m={no_path_breakdown['0.40m']['no_path_total']} (unresc={no_path_breakdown['0.40m']['unrescuable_start_or_goal_count']}, sealed={no_path_breakdown['0.40m']['corridor_sealed_count']}) | "
        f"diff(35-40)={diff_35_vs_40['only_in_0.35m_not_0.40m']}",
        flush=True,
    )

    # 4. Riêng room0: thử lưới mịn 0.025 m (giảm sai số làm tròn ô) với inflation 0.30 m & 0.325 m
    fine_grid_out: Dict = {}
    if scene_name == "room0":
        for infl_r in (0.30, 0.325, 0.35):
            margin = round(infl_r - robot_cfg["radius_m"], 4)
            key = f"{infl_r:.3f}m"
            fb1 = OccupancyAStarPlanner(
                gmap, resolution=0.025, robot_radius=robot_cfg["radius_m"],
                inflation_margin=margin, z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
            )
            fb3 = HardSemanticAStarPlanner(
                gmap, resolution=0.025, robot_radius=robot_cfg["radius_m"],
                inflation_margin=margin, z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"], opacity_threshold=grid_cfg["opacity_threshold"],
            )
            fr1_cbf = [
                run_planner_episode("B1_0025", "B1_0.025m+CBF", fb1, b5_local, ep, col_gt, sim, sem_trees, weights, margins, "tracker_cbf", 0.15, shortest_cache[ep["episode_id"]])
                for ep in episodes
            ]
            fr3_cbf = [
                run_planner_episode("B3_0025", "B3_0.025m+CBF", fb3, b5_local, ep, col_gt, sim, sem_trees, weights, margins, "tracker_cbf", 0.15, shortest_cache[ep["episode_id"]])
                for ep in episodes
            ]
            fr1_ex = [
                run_planner_episode("B1_0025", "B1_0.025m_exact", fb1, None, ep, col_gt, sim, sem_trees, weights, margins, "exact_path", 0.35, shortest_cache[ep["episode_id"]])
                for ep in episodes
            ]
            s_fb1 = summarize_rows(fr1_cbf)
            s_fb3 = summarize_rows(fr3_cbf)
            s_ex = summarize_rows(fr1_ex)
            fine_grid_out[key] = {
                "resolution_m": 0.025,
                "inflation_radius_m": infl_r,
                "r_cells": int(math.ceil(infl_r / 0.025)),
                "B1_tracker_0.15_plus_cbf": s_fb1,
                "B3_tracker_0.15_plus_cbf": s_fb3,
                "B1_exact_planned_path": s_ex,
            }
            print(
                f"  [room0] fine_grid 0.025m infl={key} | B1+CBF SR={s_fb1['sr_pct']:5.1f}% Viol={s_fb1['violation_rate_pct']:5.2f}% NoPath={s_fb1['no_path_count']} | "
                f"B3+CBF SR={s_fb3['sr_pct']:5.1f}% Viol={s_fb3['violation_rate_pct']:5.2f}% NoPath={s_fb3['no_path_count']} | Exact SR={s_ex['sr_pct']:5.1f}%",
                flush=True,
            )

    # Xóa no_path_details dài trong summary chính để JSON gọn, giữ details của diff
    np_compact = {
        k: {kk: vv for kk, vv in v.items() if kk != "no_path_details"}
        for k, v in no_path_breakdown.items()
    }
    scene_payload = {
        "b5_local_cbf": b5_sum,
        "b1_b3_modes": modes_out,
        "no_path_breakdown_0.05m": np_compact,
        "no_path_diff_0.35m_vs_0.40m": diff_35_vs_40,
        "fine_grid_0.025m": fine_grid_out,
    }
    return scene_name, scene_payload, g2_parquet_rows


def main():
    cfg = load_s04_config()
    weights, margins, tax_r = load_taxonomy_ssv_params()
    assert abs(tax_r - float(cfg["robot"]["radius_m"])) < 1e-6, "Robot radius mismatch with taxonomy.yaml"

    all_parquet_rows: List[Dict] = []
    out = {
        "taxonomy_source": "docs/taxonomy.yaml",
        "metrics_spec": "docs/metrics_ssv.md",
        "ssv_params_from_taxonomy": {
            "robot_radius_m": tax_r,
            "risk_weights": {str(k): v for k, v in weights.items()},
            "safety_margins_m": {str(k): v for k, v in margins.items()},
        },
        "g2_common_config": {
            "dynamics": "unicycle_20hz",
            "B1_CBF": "Occupancy-AStar (0.30 m, min_count=2) + WaypointTracker (0.15 m) + Geom-CBF-QP",
            "B3_CBF": "HardSemantic-AStar (0.30 m, min_count=2) + WaypointTracker (0.15 m) + Geom-CBF-QP",
            "B5_LocalCBF": "Geom-CBF-QP (use_global_guide=False, pure local CBF)",
            "cbf_params": cfg["cbf_geometric"],
        },
        "scenes": {},
    }

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_scene, s, cfg, weights, margins) for s in cfg["benchmark_scenes"]]
        for fut in futs:
            sname, payload, prows = fut.result()
            out["scenes"][sname] = payload
            all_parquet_rows.extend(prows)

    # Xuất results/S04/g2_baselines.parquet (300 dòng: B1_CBF, B3_CBF, B5_LocalCBF x 2 scenes x 50 eps)
    parquet_path = os.path.join(ROOT_DIR, "results", "S04", "g2_baselines.parquet")
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    df_g2 = pd.DataFrame(all_parquet_rows)
    df_g2.to_parquet(parquet_path, index=False)

    json_path = os.path.join(S04_DIR, "logs", "g2_refinements_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n[V] Da xuat {len(df_g2)} dong G2 per-episode tai: {parquet_path}")
    print(f"[V] Da xuat tong hop SSV/G2/0.025m/no_path tai: {json_path}")


if __name__ == "__main__":
    main()
