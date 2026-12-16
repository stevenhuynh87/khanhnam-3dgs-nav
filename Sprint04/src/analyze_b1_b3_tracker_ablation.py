# -*- coding: utf-8 -*-
"""
analyze_b1_b3_tracker_ablation.py
Phân tích tách biệt vai trò của bộ lập kế hoạch (Planner: B1 vs B3) khỏi bộ bám quỹ đạo (WaypointTracker)
theo yêu cầu [High] & [Medium] của Cố vấn trên Issue #4 (ngày 16/12/2026):
  1. So sánh 3 chế độ bám quỹ đạo cho B1 & B3 trên room0 và office0 (50 eps/scene):
     - lookahead = 0.35 m (cấu hình gốc S04)
     - lookahead = 0.15 m (bộ bám chặt hơn)
     - exact_planned_path (đánh giá trực tiếp đường A* đã plan, lấy mẫu dày mỗi 0.02 m trên CollisionGT)
  2. Đếm chính xác SỐ EPISODE (không chỉ số bước) xảy ra va chạm vào từng lớp/đối tượng
     (đặc biệt tv-screen lớp 5 ở office0 và blanket lớp 4 ở room0).
  3. So sánh min_count=1 vs min_count=2 trên cả 3 chế độ bám để chọn 1 giá trị mặc định có cơ sở.
"""

import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    CollisionGT,
    ReplicaGSLoader,
    UnicycleSim,
    WaypointTracker,
    compute_continuous_geodesic_to_goal_zone,
    compute_spl,
    load_s04_config,
    load_scene_episodes,
    rasterize_gaussians_to_mask,
    slice_gaussians_for_navigation,
)
from Sprint04.src.align_and_label_replica_v1 import (  # noqa: E402
    NAV_CLASS_NAMES,
    REPLICA_V1_SCENE_MAP,
    load_replica_v1_semantic_mesh,
)
from Sprint04.src.analyze_b1_b3_collisions import _build_planner_with_min_count  # noqa: E402


def _sample_polyline(waypoints: List[Tuple[float, float]], step_m: float = 0.02, goal_xy: Optional[Tuple[float, float]] = None, goal_tol: float = 0.25) -> np.ndarray:
    """Lấy mẫu dày dọc theo đường gấp khúc A* đã plan, dừng tại giao điểm vào vùng goal_tol (khớp UnicycleSim)."""
    if not waypoints:
        return np.empty((0, 2), dtype=np.float64)
    pts = [waypoints[0]]
    gx, gy = (float(goal_xy[0]), float(goal_xy[1])) if goal_xy is not None else (None, None)
    if gx is not None and math.hypot(pts[0][0] - gx, pts[0][1] - gy) <= goal_tol:
        return np.asarray(pts, dtype=np.float64)

    for i in range(len(waypoints) - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(seg / step_m)))
        for k in range(1, n + 1):
            a = k / n
            px = x0 * (1.0 - a) + x1 * a
            py = y0 * (1.0 - a) + y1 * a
            pts.append((px, py))
            if gx is not None and math.hypot(px - gx, py - gy) <= goal_tol:
                return np.asarray(pts, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _eval_mode(
    planner,
    episodes: List[Dict],
    col_gt: CollisionGT,
    robot_cfg: Dict,
    mode: str,
    mesh_obs_tree=None,
    mesh_obs_nav=None,
    mesh_obs_raw=None,
) -> Dict:
    r_robot = float(robot_cfg["radius_m"])
    sim = UnicycleSim(
        dt=robot_cfg["dt_s"],
        v_max=robot_cfg["v_max_mps"],
        omega_max=robot_cfg["omega_max_radps"],
        robot_radius=r_robot,
    )

    cell_cost = getattr(planner, "cell_cost", None)
    sr_list, gr_list, cf_list, spl_list, viol_list, min_clr_list = [], [], [], [], [], []
    no_path_eps = []
    cause_steps = Counter()
    raw_steps = Counter()
    raw_episodes = defaultdict(set)
    nav_steps = Counter()
    nav_episodes = defaultdict(set)

    for ep in episodes:
        sx, sy, stheta = ep["start"]
        gx, gy = ep["goal"]
        max_steps = int(ep.get("max_steps", 400))
        goal_tol = float(ep.get("goal_tolerance_m", 0.25))
        ep_id = ep["episode_id"]

        waypoints = planner.grid.astar_search(planner.blocked, (sx, sy), (gx, gy), cell_cost=cell_cost)
        if waypoints is None:
            no_path_eps.append(ep_id)

        shortest_m = compute_continuous_geodesic_to_goal_zone(
            col_gt, (float(sx), float(sy)), (float(gx), float(gy)),
            robot_radius=r_robot, goal_tolerance_m=goal_tol,
        )

        if mode == "exact_planned_path":
            if waypoints is None:
                traj_xy = np.asarray([[sx, sy]], dtype=np.float64)
                goal_reached = math.hypot(gx - sx, gy - sy) <= goal_tol
            else:
                traj_xy = _sample_polyline(waypoints, step_m=0.02, goal_xy=(gx, gy), goal_tol=goal_tol)
                goal_reached = math.hypot(gx - float(traj_xy[-1, 0]), gy - float(traj_xy[-1, 1])) <= (goal_tol + 0.02)
        else:
            lookahead = float(mode.split("_")[-1])
            sim.reset(sx, sy, stheta)
            goal_reached = False
            if waypoints is None:
                for _ in range(max_steps):
                    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                        goal_reached = True
                        break
                    sim.step(0.0, 0.0)
            else:
                tracker = WaypointTracker(waypoints, lookahead_m=lookahead)
                for _ in range(max_steps):
                    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                        goal_reached = True
                        break
                    v_cmd, w_cmd = tracker.get_target_and_control(sim)
                    sim.step(v_cmd, w_cmd)
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True
            traj_xy = sim.get_trajectory_xy()

        ev = col_gt.evaluate_trajectory(traj_xy, radius=r_robot)
        is_cf = bool(ev["is_collision_free"])
        success = bool(goal_reached and is_cf)
        spl = compute_spl(success, float(ev["path_length_m"]), shortest_m)

        sr_list.append(success)
        gr_list.append(goal_reached)
        cf_list.append(is_cf)
        spl_list.append(spl)
        viol_list.append(float(ev["violation_rate_pct"]))
        min_clr_list.append(float(ev["min_clearance_m"]))

        for pt in traj_xy:
            x, y = float(pt[0]), float(pt[1])
            is_col, _, _, _ = col_gt.query_clearance(x, y, radius=r_robot)
            if not is_col:
                continue
            ix, iy = planner.grid.world_to_grid(x, y)
            if bool(planner.blocked[iy, ix]):
                cause_steps["inside_planner_blocked"] += 1
            else:
                cause_steps["outside_planner_blocked_map_mismatch"] += 1
            if mesh_obs_tree is not None:
                _, idx_nn = mesh_obs_tree.query([x, y], k=1)
                n_lbl = int(mesh_obs_nav[idx_nn])
                r_lbl = str(mesh_obs_raw[idx_nn])
                n_key = f"{n_lbl}:{NAV_CLASS_NAMES.get(n_lbl, 'other')}"
                nav_steps[n_key] += 1
                nav_episodes[n_key].add(ep_id)
                raw_steps[r_lbl] += 1
                raw_episodes[r_lbl].add(ep_id)

    total_col = sum(cause_steps.values())
    return {
        "sr_pct": round(100.0 * float(np.mean(sr_list)), 2),
        "goal_reached_pct": round(100.0 * float(np.mean(gr_list)), 2),
        "collision_free_pct": round(100.0 * float(np.mean(cf_list)), 2),
        "spl": round(float(np.mean(spl_list)), 4),
        "violation_rate_pct": round(float(np.mean(viol_list)), 2),
        "min_clearance_mean_m": round(float(np.mean(min_clr_list)), 4),
        "min_clearance_global_m": round(float(np.min(min_clr_list)), 4),
        "no_path_count": len(no_path_eps),
        "no_path_episodes": no_path_eps,
        "total_collision_steps": total_col,
        "inside_planner_blocked_steps": int(cause_steps["inside_planner_blocked"]),
        "outside_planner_blocked_steps": int(cause_steps["outside_planner_blocked_map_mismatch"]),
        "nav_class_hits": {
            k: {"steps": int(nav_steps[k]), "episodes": len(nav_episodes[k]), "episode_ids": sorted(nav_episodes[k])}
            for k in sorted(nav_steps.keys())
        },
        "raw_object_hits": {
            k: {"steps": int(raw_steps[k]), "episodes": len(raw_episodes[k]), "episode_ids": sorted(raw_episodes[k])}
            for k, _ in raw_steps.most_common(10)
        },
    }


def main() -> int:
    cfg = load_s04_config()
    loader = ReplicaGSLoader()
    robot_cfg = cfg["robot"]
    r_robot = float(robot_cfg["radius_m"])

    modes = ["lookahead_0.35", "lookahead_0.15", "lookahead_0.10", "exact_planned_path"]
    out: Dict = {
        "description": (
            "Doi chung tach biet Planner (B1 vs B3) khoi WaypointTracker (lookahead 0.35m vs 0.15m vs 0.10m vs exact_planned_path) "
            "va so sanh min_count=2 vs min_count=1, kem so episode va cham theo tung lop/doi tuong."
        ),
        "scenes": {},
    }

    for sc in cfg["benchmark_scenes"]:
        gmap = loader.load_scene(sc, use_v1_semantic=True)
        col_gt = CollisionGT(sc, robot_radius=r_robot)
        episodes = load_scene_episodes(sc, limit=cfg["episodes_per_scene"])

        v1_dir = os.path.join(ROOT_DIR, "data", "Replica_v1", REPLICA_V1_SCENE_MAP[sc])
        verts, v_nav, v_oid, oid_to_raw = load_replica_v1_semantic_mesh(v1_dir)
        if gmap.floor_plane_abc is not None:
            a, b, c = gmap.floor_plane_abc
            vz_rel = verts[:, 2] - (a * verts[:, 0] + b * verts[:, 1] + c)
        else:
            vz_rel = verts[:, 2] - gmap.z_floor
        obs_mask = (vz_rel >= 0.15) & (vz_rel <= 1.35) & (v_nav >= 2)
        mesh_obs_tree = cKDTree(verts[obs_mask, :2].astype(np.float64))
        mesh_obs_nav = v_nav[obs_mask]
        mesh_obs_raw = [oid_to_raw.get(int(o), "undefined") for o in v_oid[obs_mask]]

        sc_res = {}
        print(f"\n==================== {sc} (50 episodes) ====================")
        for mc in (2, 1):
            sc_res[f"min_count_{mc}"] = {}
            for bid in ("B1", "B3"):
                planner = _build_planner_with_min_count(bid, gmap, cfg, min_count=mc)
                sc_res[f"min_count_{mc}"][bid] = {}
                for mode in modes:
                    res = _eval_mode(
                        planner, episodes, col_gt, robot_cfg, mode,
                        mesh_obs_tree=mesh_obs_tree, mesh_obs_nav=mesh_obs_nav, mesh_obs_raw=mesh_obs_raw,
                    )
                    sc_res[f"min_count_{mc}"][bid][mode] = res
                    print(
                        f"  [mc={mc} | {bid} | {mode:<18}] "
                        f"SR={res['sr_pct']:5.1f}% | GR={res['goal_reached_pct']:5.1f}% | "
                        f"CF={res['collision_free_pct']:5.1f}% | SPL={res['spl']:.4f} | "
                        f"Viol={res['violation_rate_pct']:5.2f}% | MinClr={res['min_clearance_mean_m']:+.4f}m | "
                        f"NoPath={res['no_path_count']} | ColSteps(in/out)={res['inside_planner_blocked_steps']}/{res['outside_planner_blocked_steps']}"
                    )
                    if mc == 2 and mode == "lookahead_0.35":
                        for obj_k in ("tv-screen", "blanket"):
                            if obj_k in res["raw_object_hits"]:
                                h = res["raw_object_hits"][obj_k]
                                print(f"      -> {obj_k}: {h['steps']} steps in {h['episodes']}/50 episodes {h['episode_ids']}")
        out["scenes"][sc] = sc_res

    out_path = os.path.join(ROOT_DIR, "Sprint04", "logs", "b1_b3_tracker_ablation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[V] Da luu ket qua doi chung tracker & min_count vao: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
