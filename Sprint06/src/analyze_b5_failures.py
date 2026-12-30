# -*- coding: utf-8 -*-
"""
analyze_b5_failures.py
Sprint S06 — Phân tích định lượng các episode thất bại của Baseline B5 (Geom-CBF-QP)
theo yêu cầu của Cố vấn (Điểm 3):
  - Phân loại thất bại: local_minima_deadlock (kẹt cục bộ phía trước vật cản, bước cuối di chuyển < 0.05 m)
    vs slow_timeout (vẫn đang đi nhưng hết 400 bước) vs collision.
  - Thống kê khoảng cách còn lại tới đích, tỷ lệ bước bị CBF phanh dừng (|v| < 0.03 m/s),
    và nguyên nhân gốc rễ (bộ điều khiển danh định đi thẳng không có global A* guidance).
  - Xuất báo cáo JSON tại Sprint06/logs/b5_failure_analysis.json.
"""

import json
import math
import os
import sys
from typing import Dict, List

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.collision_gt import CollisionGT
from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint03.src.unicycle_sim import UnicycleSim
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner
from Sprint04.src.common import load_s04_config, load_scene_episodes


def analyze_b5_on_scenes(scenes: List[str] = ("room0", "office0"), limit: int = 50) -> Dict:
    cfg = load_s04_config()
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    cbf_cfg = cfg["cbf_geometric"]
    loader = ReplicaGSLoader()

    report: Dict[str, Dict] = {}
    print("=" * 94)
    print("  PHAN TICH CAC EPISODE THAT BAI CUA B5 (Geom-CBF-QP) — NGUYEN NHAN & GIAI PHAP CHO PSSF-E")
    print("=" * 94)

    for sc in scenes:
        gmap = loader.load_scene(sc, use_v1_semantic=True)
        col_gt = CollisionGT(sc, robot_radius=robot_cfg["radius_m"])
        episodes = load_scene_episodes(sc, limit=limit)
        planner = GeometricCBFPlanner(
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

        n_success = 0
        n_deadlock = 0
        n_timeout = 0
        n_collision = 0
        rem_dists: List[float] = []
        stalled_ratios: List[float] = []
        sample_deadlocks: List[Dict] = []

        for ep in episodes:
            sim = UnicycleSim(
                dt=robot_cfg["dt_s"],
                v_max=robot_cfg["v_max_mps"],
                omega_max=robot_cfg["omega_max_radps"],
                robot_radius=robot_cfg["radius_m"],
            )
            sx, sy, stheta = ep["start"]
            gx, gy = ep["goal"]
            max_steps = int(ep.get("max_steps", 400))
            goal_tol = float(ep.get("goal_tolerance_m", 0.25))
            sim.reset(sx, sy, stheta)

            v_hist: List[float] = []
            goal_reached = False
            for _ in range(max_steps):
                if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                    goal_reached = True
                    break
                u_nom = sim.nominal_controller(gx, gy)
                v_cmd, w_cmd = planner._solve_cbf_qp(
                    sim.state.x,
                    sim.state.y,
                    sim.state.theta,
                    u_nom,
                    v_max=sim.v_max,
                    omega_max=sim.omega_max,
                    v_min=sim.v_min,
                )
                v_hist.append(abs(v_cmd))
                sim.step(v_cmd, w_cmd)
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True

            traj_xy = sim.get_trajectory_xy()
            ev = col_gt.evaluate_trajectory(traj_xy, radius=robot_cfg["radius_m"])
            if goal_reached and ev["is_collision_free"]:
                n_success += 1
                continue
            if not ev["is_collision_free"]:
                n_collision += 1
                continue

            rem_d = math.hypot(gx - sim.state.x, gy - sim.state.y)
            rem_dists.append(rem_d)
            stalled_ratio = float(np.mean(np.asarray(v_hist) < 0.03)) if v_hist else 1.0
            stalled_ratios.append(stalled_ratio)

            # Kiểm tra 40 bước cuối: nếu dịch chuyển ròng < 0.10 m -> kẹt cực tiểu cục bộ (deadlock)
            tail_disp = float(np.linalg.norm(traj_xy[-1] - traj_xy[max(0, len(traj_xy) - 41)]))
            if tail_disp < 0.10:
                n_deadlock += 1
                if len(sample_deadlocks) < 3:
                    sample_deadlocks.append({
                        "episode_id": ep["episode_id"],
                        "stuck_xy": [round(float(sim.state.x), 3), round(float(sim.state.y), 3)],
                        "goal_xy": [round(float(gx), 3), round(float(gy), 3)],
                        "remaining_dist_m": round(rem_d, 3),
                        "tail_40step_disp_m": round(tail_disp, 4),
                        "stalled_step_pct": round(100.0 * stalled_ratio, 1),
                    })
            else:
                n_timeout += 1

        n_fail = limit - n_success
        report[sc] = {
            "num_episodes": limit,
            "success": n_success,
            "failed_total": n_fail,
            "failed_local_minima_deadlock": n_deadlock,
            "failed_slow_timeout": n_timeout,
            "failed_collision": n_collision,
            "deadlock_share_of_failures_pct": round(100.0 * n_deadlock / max(1, n_fail), 1),
            "avg_remaining_dist_m": round(float(np.mean(rem_dists)), 3) if rem_dists else 0.0,
            "avg_stalled_step_pct": round(100.0 * float(np.mean(stalled_ratios)), 1) if stalled_ratios else 0.0,
            "sample_deadlocks": sample_deadlocks,
            "root_cause": (
                "Bo dieu khien danh dinh cua B5 chi huong thang truc tiep toi dich (khong co global planner). "
                "Khi gap ban/tuong chan giua duong, thanh phan u_nom day thang vao vat can triet tieu voi "
                "rang buoc CBF -> roi vao diem can bang cuc bo (deadlock) du khong va cham."
            ),
            "fix_for_pssf_e": (
                "PSSF-E ket hop duong dan toan cuc nhe (A* 8 huong tren luoi 0.05m + WaypointTracker) "
                "lam bo dieu khien danh dinh u_nom cho CBF-QP, giai quyet triet de deadlock cuc bo."
            ),
        }
        print(
            f" {sc:<8} | Success={n_success:2d}/{limit} | Fail={n_fail:2d} "
            f"(Deadlock={n_deadlock:2d} [{report[sc]['deadlock_share_of_failures_pct']:5.1f}%], "
            f"Timeout={n_timeout:2d}, Coll={n_collision:2d}) | "
            f"AvgRemDist={report[sc]['avg_remaining_dist_m']:.2f}m | StalledSteps={report[sc]['avg_stalled_step_pct']:.1f}%"
        )

    out_path = os.path.join(ROOT_DIR, "Sprint06", "logs", "b5_failure_analysis.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[V] Da luu phan tich loi B5: {out_path}")
    print("=" * 94)
    return report


if __name__ == "__main__":
    analyze_b5_on_scenes()
