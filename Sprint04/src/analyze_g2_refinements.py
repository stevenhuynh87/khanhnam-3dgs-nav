# -*- coding: utf-8 -*-
"""
analyze_g2_refinements.py
Chạy 4 thí nghiệm bổ sung theo phản hồi ngày 17/12/2026 trên Issue #4 trước khi chốt bảng G2:
  1. [High] Chạy B1 & B3 với cùng bộ lọc an toàn Geom-CBF-QP như B5 (động lực học unicycle chung)
     để so sánh công bằng trên một cấu hình chung cho bảng G2.
  2. [Medium] Ablation inflation radius: 0.30 m (margin 0.05 m), 0.35 m (margin 0.10 m),
     0.40 m (margin 0.15 m) cho B1 & B3 (báo SR, Goal Reached, Viol, no_path).
  3. [Medium] Phân tích nguyên nhân gốc B5 (Geom-CBF-QP) dừng sớm (kẹt CBF, fallback không có guide,
     cực tiểu cục bộ, hay hết 400 bước).
  4. [Medium] Đề xuất và đo các chỉ số ngữ nghĩa phân biệt B3 vs B1 (FZER, HRER, SemRisk,
     FragileMinClr) trên cả exact_planned_path lẫn unicycle + Geom-CBF-QP.

Xuất kết quả thật 100% tại: Sprint04/logs/g2_refinements_analysis.json
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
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


# Trọng số w_k và biên an toàn m_k khớp docs/taxonomy.yaml & docs/taxonomy_criteria.md
SEM_WEIGHTS = {2: 5.0, 3: 3.0, 4: 1.0, 5: 10.0}
SEM_MARGINS = {2: 0.05, 3: 0.05, 4: 0.02, 5: 0.15}
FRAGILE_HALO_M = 0.25  # Biên vùng đệm fragile_halo của B3 (r_robot + 0.25 = 0.50 m)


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
    for cls_id in (2, 3, 4, 5):
        pts = xy[sem == cls_id]
        trees[cls_id] = cKDTree(pts) if len(pts) > 0 else None
    return trees


def compute_semantic_exposure(
    traj_xy: np.ndarray,
    sem_trees: Dict[int, Optional[cKDTree]],
    robot_radius: float = 0.25,
    dt_s: float = 0.05,
) -> Dict:
    """
    Tính bộ chỉ số ngữ nghĩa trên quỹ đạo 2D (N, 2):
      - fzer_margin_pct / fzer_margin_s: % bước (và thời gian giây) có khoảng cách tới
        class 5 (fragile_electronic) < r_robot + m_5 (= 0.40 m).
      - fzer_halo_pct / fzer_halo_s: % bước (và giây) đi vào vùng đệm fragile < r_robot + 0.25 (= 0.50 m).
      - hrer_pct / hrer_s: % bước (và giây) vi phạm biên ngữ nghĩa r_robot + m_k của bất kỳ lớp
        rủi ro cao nào (w_k >= 3.0: class 2 wall, class 3 furniture, class 5 fragile).
      - sem_risk_mean: trung bình theo bước của sum_{k in {2,3,4,5}} w_k * max(0, (r_robot + m_k) - d_k(x_t)).
      - fragile_min_clr_m: khoảng cách nhỏ nhất (đã trừ r_robot) tới lớp 5 (fragile_electronic).
    """
    n_pts = len(traj_xy)
    if n_pts == 0:
        return {
            "fzer_margin_pct": 0.0,
            "fzer_margin_s": 0.0,
            "fzer_halo_pct": 0.0,
            "fzer_halo_s": 0.0,
            "hrer_pct": 0.0,
            "hrer_s": 0.0,
            "sem_risk_mean": 0.0,
            "fragile_min_clr_m": float("nan"),
        }

    sem_risk_per_step = np.zeros(n_pts, dtype=np.float64)
    high_risk_hit = np.zeros(n_pts, dtype=bool)

    fzer_margin_steps = 0
    fzer_halo_steps = 0
    fragile_min_clr = float("nan")

    for cls_id in (2, 3, 4, 5):
        tree = sem_trees.get(cls_id)
        if tree is None:
            continue
        dists, _ = tree.query(traj_xy, k=1)
        thresh = robot_radius + SEM_MARGINS[cls_id]
        intrusion = np.maximum(0.0, thresh - dists)
        sem_risk_per_step += SEM_WEIGHTS[cls_id] * intrusion
        if SEM_WEIGHTS[cls_id] >= 3.0:
            high_risk_hit |= dists < thresh
        if cls_id == 5:
            fzer_margin_steps = int(np.sum(dists < thresh))
            fzer_halo_steps = int(np.sum(dists < (robot_radius + FRAGILE_HALO_M)))
            fragile_min_clr = float(np.min(dists) - robot_radius)

    hrer_steps = int(np.sum(high_risk_hit))
    return {
        "fzer_margin_pct": 100.0 * fzer_margin_steps / n_pts,
        "fzer_margin_s": fzer_margin_steps * dt_s,
        "fzer_halo_pct": 100.0 * fzer_halo_steps / n_pts,
        "fzer_halo_s": fzer_halo_steps * dt_s,
        "hrer_pct": 100.0 * hrer_steps / n_pts,
        "hrer_s": hrer_steps * dt_s,
        "sem_risk_mean": float(np.mean(sem_risk_per_step)),
        "fragile_min_clr_m": fragile_min_clr,
    }


def sample_exact_polyline(
    waypoints: List[Tuple[float, float]],
    goal_xy: Tuple[float, float],
    goal_tol: float = 0.25,
    step_m: float = 0.05,
) -> np.ndarray:
    """Lấy mẫu đều trên đường A* đã rút gọn, dừng tại biên vùng đích goal_tol."""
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


def run_planner_episode_with_mode(
    planner,
    cbf_filter: Optional[GeometricCBFPlanner],
    episode: Dict,
    col_gt: CollisionGT,
    sim: UnicycleSim,
    sem_trees: Dict[int, Optional[cKDTree]],
    mode: str,
    lookahead_m: float = 0.35,
    shortest_m_override: Optional[float] = None,
) -> Dict:
    """
    Chạy 1 episode cho B1 hoặc B3 theo 1 trong 3 chế độ:
      - 'tracker': WaypointTracker thuần (không CBF)
      - 'tracker_cbf': WaypointTracker + cùng bộ lọc Geom-CBF-QP như B5
      - 'exact_path': Cận trên hình học (lấy mẫu đúng đường A*)
    """
    sx, sy, stheta = episode["start"]
    gx, gy = episode["goal"]
    max_steps = int(episode.get("max_steps", 400))
    goal_tol = float(episode.get("goal_tolerance_m", 0.25))

    shortest_m = (
        float(shortest_m_override)
        if shortest_m_override is not None
        else compute_continuous_geodesic_to_goal_zone(
            col_gt, (float(sx), float(sy)), (float(gx), float(gy)),
            robot_radius=sim.robot_radius, goal_tolerance_m=goal_tol,
        )
    )

    t0 = time.perf_counter()
    cell_cost = getattr(planner, "cell_cost", None)
    waypoints = planner.grid.astar_search(planner.blocked, (sx, sy), (gx, gy), cell_cost=cell_cost)
    plan_ms = (time.perf_counter() - t0) * 1000.0

    if waypoints is None:
        traj_xy = np.array([[float(sx), float(sy)]], dtype=np.float64)
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        sem_m = compute_semantic_exposure(traj_xy, sem_trees, robot_radius=sim.robot_radius, dt_s=sim.dt)
        return {
            "episode_id": episode["episode_id"],
            "planner_status": "no_path",
            "success": False,
            "goal_reached": False,
            "is_collision_free": bool(ev["is_collision_free"]),
            "spl": 0.0,
            "violation_rate_pct": float(ev["violation_rate_pct"]),
            "min_clearance_m": float(ev["min_clearance_m"]),
            "path_length_m": 0.0,
            "num_steps": 1,
            "p50_ms": plan_ms,
            "p99_ms": plan_ms,
            "cbf_active_pct": 0.0,
            "cbf_stall_pct": 0.0,
            **sem_m,
        }

    if mode == "exact_path":
        traj_xy = sample_exact_polyline(waypoints, (gx, gy), goal_tol=goal_tol, step_m=0.05)
        goal_reached = bool(math.hypot(traj_xy[-1, 0] - gx, traj_xy[-1, 1] - gy) <= goal_tol + 1e-3)
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        is_cf = bool(ev["is_collision_free"])
        success = bool(goal_reached and is_cf)
        spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)
        sem_m = compute_semantic_exposure(traj_xy, sem_trees, robot_radius=sim.robot_radius, dt_s=sim.dt)
        return {
            "episode_id": episode["episode_id"],
            "planner_status": "ok",
            "success": success,
            "goal_reached": goal_reached,
            "is_collision_free": is_cf,
            "spl": spl,
            "violation_rate_pct": float(ev["violation_rate_pct"]),
            "min_clearance_m": float(ev["min_clearance_m"]),
            "path_length_m": float(ev["path_length_m"]),
            "num_steps": int(len(traj_xy)),
            "p50_ms": plan_ms,
            "p99_ms": plan_ms,
            "cbf_active_pct": 0.0,
            "cbf_stall_pct": 0.0,
            **sem_m,
        }

    # Chạy UnicycleSim khép kín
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
    sem_m = compute_semantic_exposure(traj_xy, sem_trees, robot_radius=sim.robot_radius, dt_s=sim.dt)
    n_ctrl = max(1, len(step_lat_ms))
    lat_arr = np.asarray(step_lat_ms, dtype=np.float64) if step_lat_ms else np.array([plan_ms])

    return {
        "episode_id": episode["episode_id"],
        "planner_status": "ok",
        "success": success,
        "goal_reached": goal_reached,
        "is_collision_free": is_cf,
        "spl": spl,
        "violation_rate_pct": float(ev["violation_rate_pct"]),
        "min_clearance_m": float(ev["min_clearance_m"]),
        "path_length_m": float(ev["path_length_m"]),
        "num_steps": int(ev["num_steps"]),
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
        "cbf_active_pct": 100.0 * cbf_active_steps / n_ctrl,
        "cbf_stall_pct": 100.0 * cbf_stall_steps / n_ctrl,
        **sem_m,
    }


def diagnose_b5_episodes(
    b5: GeometricCBFPlanner,
    episodes: List[Dict],
    col_gt: CollisionGT,
    sim: UnicycleSim,
    sem_trees: Dict[int, Optional[cKDTree]],
) -> Dict:
    """Phân tích định lượng chi tiết từng episode của B5 để tìm nguyên nhân dừng sớm."""
    ep_logs = []
    reason_counts = {
        "success": 0,
        "cbf_deadlock_with_guide": 0,
        "cbf_deadlock_fallback_no_guide": 0,
        "cbf_oscillation_or_slow_with_guide": 0,
        "cbf_oscillation_or_slow_fallback_no_guide": 0,
        "collision": 0,
    }

    for ep in episodes:
        sx, sy, stheta = ep["start"]
        gx, gy = ep["goal"]
        max_steps = int(ep.get("max_steps", 400))
        goal_tol = float(ep.get("goal_tolerance_m", 0.25))
        shortest_m = compute_continuous_geodesic_to_goal_zone(
            col_gt, (float(sx), float(sy)), (float(gx), float(gy)),
            robot_radius=sim.robot_radius, goal_tolerance_m=goal_tol,
        )

        t0 = time.perf_counter()
        waypoints = b5.guide_grid.astar_search(b5.guide_blocked, (sx, sy), (gx, gy))
        setup_ms = (time.perf_counter() - t0) * 1000.0
        has_guide = waypoints is not None
        tracker = WaypointTracker(waypoints, lookahead_m=0.40) if has_guide else None

        sim.reset(sx, sy, stheta)
        step_lat_ms: List[float] = []
        cbf_active = 0
        cbf_v_stall = 0
        cbf_v_neg = 0
        v_safe_hist: List[float] = []
        dist_goal_hist: List[float] = []
        goal_reached = False

        for step_idx in range(max_steps):
            d_goal = math.hypot(gx - sim.state.x, gy - sim.state.y)
            dist_goal_hist.append(d_goal)
            if d_goal <= goal_tol:
                goal_reached = True
                break
            t_s = time.perf_counter()
            u_nom = tracker.get_target_and_control(sim) if tracker is not None else sim.nominal_controller(gx, gy)
            v_cmd, w_cmd = b5._solve_cbf_qp(
                sim.state.x, sim.state.y, sim.state.theta, u_nom,
                v_max=sim.v_max, omega_max=sim.omega_max, v_min=sim.v_min,
            )
            dt_ms = (time.perf_counter() - t_s) * 1000.0
            step_lat_ms.append(dt_ms + setup_ms if step_idx == 0 else dt_ms)

            if math.hypot(v_cmd - u_nom[0], w_cmd - u_nom[1]) > 1e-3:
                cbf_active += 1
            if abs(v_cmd) < 0.02:
                cbf_v_stall += 1
            if v_cmd < -0.02:
                cbf_v_neg += 1
            v_safe_hist.append(v_cmd)
            sim.step(v_cmd, w_cmd)

        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True

        traj_xy = sim.get_trajectory_xy()
        ev = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
        is_cf = bool(ev["is_collision_free"])
        success = bool(goal_reached and is_cf)
        spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)
        sem_m = compute_semantic_exposure(traj_xy, sem_trees, robot_radius=sim.robot_radius, dt_s=sim.dt)

        # Kiểm tra robot có bị kẹt đứng yên (deadlock) ở nửa sau episode hay không
        # Đo độ dịch chuyển ròng trong 100 bước cuối (5 giây cuối)
        if len(traj_xy) >= 100:
            net_disp_last_100 = float(np.linalg.norm(traj_xy[-1] - traj_xy[-100]))
            path_last_100 = float(np.sum(np.linalg.norm(np.diff(traj_xy[-100:], axis=0), axis=1)))
        else:
            net_disp_last_100 = float(np.linalg.norm(traj_xy[-1] - traj_xy[0]))
            path_last_100 = float(ev["path_length_m"])

        # Tính thời điểm (bước) robot bắt đầu kẹt (sau bước đó không đi thêm quá 0.05 m bán kính)
        final_xy = traj_xy[-1]
        dists_to_final = np.linalg.norm(traj_xy - final_xy, axis=1)
        outside = np.where(dists_to_final > 0.08)[0]
        stall_start_step = int(outside[-1] + 1) if len(outside) > 0 else 0

        if not is_cf:
            reason = "collision"
        elif success:
            reason = "success"
        else:
            is_deadlocked = (net_disp_last_100 < 0.10) and (path_last_100 < 0.30)
            if has_guide:
                reason = "cbf_deadlock_with_guide" if is_deadlocked else "cbf_oscillation_or_slow_with_guide"
            else:
                reason = "cbf_deadlock_fallback_no_guide" if is_deadlocked else "cbf_oscillation_or_slow_fallback_no_guide"
        reason_counts[reason] += 1

        n_ctrl = max(1, len(step_lat_ms))
        ep_logs.append({
            "episode_id": ep["episode_id"],
            "has_guide": has_guide,
            "success": success,
            "goal_reached": goal_reached,
            "is_collision_free": is_cf,
            "spl": round(spl, 4),
            "path_length_m": round(float(ev["path_length_m"]), 4),
            "shortest_path_m": round(shortest_m, 4),
            "start_dist_m": round(math.hypot(gx - sx, gy - sy), 4),
            "end_dist_m": round(math.hypot(gx - traj_xy[-1, 0], gy - traj_xy[-1, 1]), 4),
            "num_steps": int(ev["num_steps"]),
            "hit_max_steps": bool(ev["num_steps"] >= max_steps),
            "cbf_active_pct": round(100.0 * cbf_active / n_ctrl, 2),
            "cbf_v_stall_pct": round(100.0 * cbf_v_stall / n_ctrl, 2),
            "cbf_v_neg_pct": round(100.0 * cbf_v_neg / n_ctrl, 2),
            "net_disp_last_100_m": round(net_disp_last_100, 4),
            "path_last_100_m": round(path_last_100, 4),
            "stall_start_step": stall_start_step,
            "reason": reason,
            "sem_metrics": sem_m,
            "p50_ms": float(np.percentile(step_lat_ms, 50)) if step_lat_ms else setup_ms,
            "p99_ms": float(np.percentile(step_lat_ms, 99)) if step_lat_ms else setup_ms,
            "min_clearance_m": float(ev["min_clearance_m"]),
        })

    failed = [e for e in ep_logs if not e["success"]]
    return {
        "num_episodes": len(ep_logs),
        "guide_found_count": sum(1 for e in ep_logs if e["has_guide"]),
        "guide_failed_fallback_count": sum(1 for e in ep_logs if not e["has_guide"]),
        "reason_counts": reason_counts,
        "summary_all": {
            "sr_pct": round(100.0 * np.mean([e["success"] for e in ep_logs]), 2),
            "goal_reached_pct": round(100.0 * np.mean([e["goal_reached"] for e in ep_logs]), 2),
            "collision_free_pct": round(100.0 * np.mean([e["is_collision_free"] for e in ep_logs]), 2),
            "spl": round(float(np.mean([e["spl"] for e in ep_logs])), 4),
            "avg_path_m": round(float(np.mean([e["path_length_m"] for e in ep_logs])), 4),
            "avg_min_clr_m": round(float(np.mean([e["min_clearance_m"] for e in ep_logs])), 4),
            "avg_cbf_active_pct": round(float(np.mean([e["cbf_active_pct"] for e in ep_logs])), 2),
            "avg_cbf_v_stall_pct": round(float(np.mean([e["cbf_v_stall_pct"] for e in ep_logs])), 2),
            "fzer_margin_pct": round(float(np.mean([e["sem_metrics"]["fzer_margin_pct"] for e in ep_logs])), 2),
            "fzer_halo_pct": round(float(np.mean([e["sem_metrics"]["fzer_halo_pct"] for e in ep_logs])), 2),
            "hrer_pct": round(float(np.mean([e["sem_metrics"]["hrer_pct"] for e in ep_logs])), 2),
            "sem_risk_mean": round(float(np.mean([e["sem_metrics"]["sem_risk_mean"] for e in ep_logs])), 4),
            "fragile_min_clr_m": round(float(np.nanmean([e["sem_metrics"]["fragile_min_clr_m"] for e in ep_logs])), 4),
            "p50_ms": round(float(np.median([e["p50_ms"] for e in ep_logs])), 3),
            "p99_ms": round(float(np.percentile([e["p99_ms"] for e in ep_logs], 99)), 3),
        },
        "summary_failed": {
            "count": len(failed),
            "hit_max_steps_count": sum(1 for e in failed if e["hit_max_steps"]),
            "avg_path_m": round(float(np.mean([e["path_length_m"] for e in failed])), 4) if failed else 0.0,
            "avg_start_dist_m": round(float(np.mean([e["start_dist_m"] for e in failed])), 4) if failed else 0.0,
            "avg_end_dist_m": round(float(np.mean([e["end_dist_m"] for e in failed])), 4) if failed else 0.0,
            "median_stall_start_step": int(np.median([e["stall_start_step"] for e in failed])) if failed else 0,
            "avg_cbf_active_pct": round(float(np.mean([e["cbf_active_pct"] for e in failed])), 2) if failed else 0.0,
            "avg_cbf_v_stall_pct": round(float(np.mean([e["cbf_v_stall_pct"] for e in failed])), 2) if failed else 0.0,
            "avg_cbf_v_neg_pct": round(float(np.mean([e["cbf_v_neg_pct"] for e in failed])), 2) if failed else 0.0,
            "avg_net_disp_last_100_m": round(float(np.mean([e["net_disp_last_100_m"] for e in failed])), 4) if failed else 0.0,
        },
    }


def aggregate_rows(rows: List[Dict]) -> Dict:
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
        "p50_ms": round(float(np.median([r["p50_ms"] for r in rows])), 3),
        "p99_ms": round(float(np.percentile([r["p99_ms"] for r in rows], 99)), 3),
        "cbf_active_pct": round(float(np.mean([r["cbf_active_pct"] for r in rows])), 2),
        "cbf_stall_pct": round(float(np.mean([r["cbf_stall_pct"] for r in rows])), 2),
        "fzer_margin_pct": round(float(np.mean([r["fzer_margin_pct"] for r in rows])), 2),
        "fzer_margin_s": round(float(np.mean([r["fzer_margin_s"] for r in rows])), 3),
        "fzer_halo_pct": round(float(np.mean([r["fzer_halo_pct"] for r in rows])), 2),
        "fzer_halo_s": round(float(np.mean([r["fzer_halo_s"] for r in rows])), 3),
        "hrer_pct": round(float(np.mean([r["hrer_pct"] for r in rows])), 2),
        "hrer_s": round(float(np.mean([r["hrer_s"] for r in rows])), 3),
        "sem_risk_mean": round(float(np.mean([r["sem_risk_mean"] for r in rows])), 4),
        "fragile_min_clr_m": round(float(np.nanmean([r["fragile_min_clr_m"] for r in rows])), 4),
    }


def run_scene_analysis(scene_name: str, cfg: Dict) -> Tuple[str, Dict, Dict, Dict]:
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

    b5_planner = GeometricCBFPlanner(
        gmap,
        robot_radius=robot_cfg["radius_m"],
        z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"],
        opacity_threshold=grid_cfg["opacity_threshold"],
        gamma=cbf_cfg["gamma"],
        lookahead_offset=cbf_cfg["lookahead_offset_m"],
        top_k=cbf_cfg["top_k_gaussians"],
        safety_margin=cbf_cfg["safety_margin_m"],
    )

    # --- Mục 3: Phân tích nguyên nhân B5 dừng sớm ---
    print(f"  [{scene_name}] [3] Diagnosing B5 (Geom-CBF-QP)...", flush=True)
    b5_diag = diagnose_b5_episodes(b5_planner, episodes, col_gt, sim, sem_trees)
    print(
        f"  [{scene_name}]     B5 | SR={b5_diag['summary_all']['sr_pct']}% | guide_ok={b5_diag['guide_found_count']}/50 | "
        f"reasons={b5_diag['reason_counts']}",
        flush=True,
    )

    # --- Mục 1 & 4: Cấu hình chung G2 (B1/B3 + Geom-CBF-QP & exact_path với chỉ số ngữ nghĩa) ---
    g2_comp: Dict = {}
    cached_030_cbf: Dict[str, Dict] = {}
    cached_030_exact: Dict[str, Dict] = {}
    for bid, cls_planner in (("B1", OccupancyAStarPlanner), ("B3", HardSemanticAStarPlanner)):
        planner = cls_planner(
            gmap,
            resolution=grid_cfg["resolution_m"],
            robot_radius=robot_cfg["radius_m"],
            inflation_margin=grid_cfg["inflation_margin_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
        g2_comp[bid] = {}
        for mode_name, mode_key, la in (
            ("tracker_0.35_plus_cbf", "tracker_cbf", 0.35),
            ("tracker_0.15_plus_cbf", "tracker_cbf", 0.15),
            ("exact_planned_path", "exact_path", 0.35),
        ):
            rows = [
                run_planner_episode_with_mode(
                    planner, b5_planner, ep, col_gt, sim, sem_trees,
                    mode=mode_key, lookahead_m=la,
                    shortest_m_override=shortest_cache[ep["episode_id"]],
                )
                for ep in episodes
            ]
            agg = aggregate_rows(rows)
            g2_comp[bid][mode_name] = agg
            if mode_name == "tracker_0.35_plus_cbf":
                cached_030_cbf[bid] = agg
            elif mode_name == "exact_planned_path":
                cached_030_exact[bid] = agg
            print(
                f"  [{scene_name}] [1&4] {bid} {mode_name:<22} | SR={agg['sr_pct']:5.1f}% | Viol={agg['violation_rate_pct']:5.2f}% | "
                f"SPL={agg['spl']:.4f} | FZER_m={agg['fzer_margin_pct']:5.2f}% | FZER_h={agg['fzer_halo_pct']:5.2f}% | "
                f"SemRisk={agg['sem_risk_mean']:.4f} | FragMinClr={agg['fragile_min_clr_m']:+.3f}m",
                flush=True,
            )

    # --- Mục 2: Inflation ablation (0.30, 0.35, 0.40 m) ---
    infl_ablation: Dict = {}
    for infl_r in (0.30, 0.35, 0.40):
        margin = round(infl_r - robot_cfg["radius_m"], 4)
        key_r = f"{infl_r:.2f}m"
        infl_ablation[key_r] = {}
        for bid, cls_planner in (("B1", OccupancyAStarPlanner), ("B3", HardSemanticAStarPlanner)):
            planner = cls_planner(
                gmap,
                resolution=grid_cfg["resolution_m"],
                robot_radius=robot_cfg["radius_m"],
                inflation_margin=margin,
                z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"],
                opacity_threshold=grid_cfg["opacity_threshold"],
            )
            rows_trk = [
                run_planner_episode_with_mode(
                    planner, None, ep, col_gt, sim, sem_trees,
                    mode="tracker", lookahead_m=0.35,
                    shortest_m_override=shortest_cache[ep["episode_id"]],
                )
                for ep in episodes
            ]
            agg_trk = aggregate_rows(rows_trk)
            if abs(infl_r - 0.30) < 1e-6:
                agg_cbf = cached_030_cbf[bid]
                agg_exact = cached_030_exact[bid]
            else:
                rows_cbf = [
                    run_planner_episode_with_mode(
                        planner, b5_planner, ep, col_gt, sim, sem_trees,
                        mode="tracker_cbf", lookahead_m=0.35,
                        shortest_m_override=shortest_cache[ep["episode_id"]],
                    )
                    for ep in episodes
                ]
                rows_exact = [
                    run_planner_episode_with_mode(
                        planner, None, ep, col_gt, sim, sem_trees,
                        mode="exact_path", lookahead_m=0.35,
                        shortest_m_override=shortest_cache[ep["episode_id"]],
                    )
                    for ep in episodes
                ]
                agg_cbf = aggregate_rows(rows_cbf)
                agg_exact = aggregate_rows(rows_exact)
            infl_ablation[key_r][bid] = {
                "inflation_radius_m": infl_r,
                "inflation_margin_m": margin,
                "tracker_0.35": agg_trk,
                "tracker_0.35_plus_cbf": agg_cbf,
                "exact_planned_path": agg_exact,
            }
            print(
                f"  [{scene_name}] [2] {bid} infl={key_r} | Trk: SR={agg_trk['sr_pct']:5.1f}% Viol={agg_trk['violation_rate_pct']:5.2f}% NoPath={agg_trk['no_path_count']} | "
                f"+CBF: SR={agg_cbf['sr_pct']:5.1f}% Viol={agg_cbf['violation_rate_pct']:5.2f}% NoPath={agg_cbf['no_path_count']} | "
                f"Exact: SR={agg_exact['sr_pct']:5.1f}% Viol={agg_exact['violation_rate_pct']:5.2f}%",
                flush=True,
            )

    return scene_name, g2_comp, infl_ablation, b5_diag


def main():
    cfg = load_s04_config()
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    cbf_cfg = cfg["cbf_geometric"]

    results = {
        "config_used": {
            "scenes": cfg["benchmark_scenes"],
            "episodes_per_scene": cfg["episodes_per_scene"],
            "robot_radius_m": robot_cfg["radius_m"],
            "min_count": grid_cfg["min_count"],
            "cbf_geometric": cbf_cfg,
            "semantic_weights": SEM_WEIGHTS,
            "semantic_margins_m": SEM_MARGINS,
            "fragile_halo_m": FRAGILE_HALO_M,
        },
        "g2_common_cbf_comparison": {},
        "inflation_ablation": {},
        "b5_early_stop_diagnosis": {},
    }

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_scene_analysis, s, cfg) for s in cfg["benchmark_scenes"]]
        for fut in futs:
            scene_name, g2_comp, infl_ablation, b5_diag = fut.result()
            results["g2_common_cbf_comparison"][scene_name] = g2_comp
            results["inflation_ablation"][scene_name] = infl_ablation
            results["b5_early_stop_diagnosis"][scene_name] = b5_diag

    out_path = os.path.join(S04_DIR, "logs", "g2_refinements_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[V] Da luu toan bo phan tich G2 refinements tai: {out_path}")


if __name__ == "__main__":
    main()
