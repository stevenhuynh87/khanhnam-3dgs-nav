# -*- coding: utf-8 -*-
"""
analyze_b1_b3_collisions.py
Phân tích định lượng các điểm va chạm của Baseline B1 (Occupancy-AStar) và B3 (HardSemantic-AStar)
trên dữ liệu thật Replica (room0, office0 — 50 episodes mỗi scene):
1. Xác nhận nguồn tính violation: CollisionGT (lưới Euclidean SDF 0.05m từ RGB-D depth fusion, r = 0.25m),
   KHÔNG tính theo hạt 3DGS.
2. Tại mọi bước va chạm (clearance <= 0.0 m, tức sdf_m <= 0.25 m):
   - Phân loại theo lớp ngữ nghĩa GT (Replica-Dataset v1.0 6 lớp + tên lớp gốc 101 lớp) của các hạt 3DGS
     và đỉnh mesh gần điểm va chạm nhất (trong bán kính vật cản 0.30 m quanh tâm robot).
   - Phân tách nguyên nhân gốc:
     (a) Điểm va chạm nằm TRONG vùng đã bị planner đánh dấu blocked (lỗi bám quỹ đạo / cắt góc của
         WaypointTracker unicycle với lookahead=0.35m, không phải thiếu vật cản trên bản đồ).
     (b) Điểm va chạm nằm NGOÀI planner.blocked (bản đồ occupancy 3DGS không khớp CollisionGT):
         - (b1) Do bộ lọc min_count=2 loại bỏ ô có đúng 1 hạt 3DGS (so sánh trực tiếp với min_count=1).
         - (b2) Do ngưỡng lát cắt 3DGS (z_rel in [0.15, 1.30]m, opacity > 0.20) hoặc khoảng trống
                hình học giữa 3DGS (opacity/densification) và SDF GT (RGB-D depth fusion).
3. Chạy đối chứng đầy đủ min_count=2 vs min_count=1 trên cả 50 episode x 2 scene để có số liệu thực.
"""

import json
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    CollisionGT,
    Grid2D,
    ReplicaGSLoader,
    UnicycleSim,
    WaypointTracker,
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
from Sprint04.src.baseline_b1_occupancy_astar import OccupancyAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b3_semantic_astar import HardSemanticAStarPlanner  # noqa: E402


def _build_planner_with_min_count(baseline_id: str, gmap, cfg: Dict, min_count: int):
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    if baseline_id == "B1":
        planner = OccupancyAStarPlanner(
            gmap,
            resolution=grid_cfg["resolution_m"],
            robot_radius=robot_cfg["radius_m"],
            inflation_margin=grid_cfg["inflation_margin_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
        if min_count != 2:
            xy, radii, _ = slice_gaussians_for_navigation(
                gmap,
                z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"],
                opacity_threshold=grid_cfg["opacity_threshold"],
            )
            raw_occ = rasterize_gaussians_to_mask(planner.grid, xy, radii, min_count=min_count)
            planner.blocked = planner.grid.inflate_mask(
                raw_occ, radius_m=robot_cfg["radius_m"] + grid_cfg["inflation_margin_m"]
            )
        return planner
    elif baseline_id == "B3":
        planner = HardSemanticAStarPlanner(
            gmap,
            resolution=grid_cfg["resolution_m"],
            robot_radius=robot_cfg["radius_m"],
            inflation_margin=grid_cfg["inflation_margin_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
        if min_count != 2:
            xy, radii, sem = slice_gaussians_for_navigation(
                gmap,
                z_min=robot_cfg["z_min_m"],
                z_max=robot_cfg["z_max_m"],
                opacity_threshold=grid_cfg["opacity_threshold"],
            )
            hard_mask = np.isin(sem, [2, 3, 5])
            soft_mask = sem == 4
            raw_hard = rasterize_gaussians_to_mask(
                planner.grid, xy, radii, selected_mask=hard_mask, min_count=min_count
            )
            raw_soft = rasterize_gaussians_to_mask(
                planner.grid, xy, radii, selected_mask=soft_mask, min_count=min_count
            )
            blocked_hard = planner.grid.inflate_mask(
                raw_hard, radius_m=robot_cfg["radius_m"] + grid_cfg["inflation_margin_m"]
            )
            blocked_soft = planner.grid.inflate_mask(raw_soft, radius_m=robot_cfg["radius_m"])
            planner.blocked = blocked_hard | blocked_soft
            fragile_mask = sem == 5
            raw_fragile = rasterize_gaussians_to_mask(
                planner.grid, xy, radii, selected_mask=fragile_mask, min_count=min_count
            )
            fragile_halo = planner.grid.inflate_mask(raw_fragile, radius_m=robot_cfg["radius_m"] + 0.25)
            soft_halo = planner.grid.inflate_mask(raw_soft, radius_m=robot_cfg["radius_m"] + 0.15)
            planner.cell_cost = np.zeros((planner.grid.height, planner.grid.width), dtype=np.float64)
            planner.cell_cost[soft_halo] = 1.5
            planner.cell_cost[fragile_halo] = 4.0
        return planner
    raise ValueError(baseline_id)


def _simulate_and_collect_trajectory(planner, episode: Dict, sim: UnicycleSim) -> Tuple[np.ndarray, Optional[List[Tuple[float, float]]], bool]:
    sx, sy, stheta = episode["start"]
    gx, gy = episode["goal"]
    max_steps = int(episode.get("max_steps", 400))
    goal_tol = float(episode.get("goal_tolerance_m", 0.25))

    cell_cost = getattr(planner, "cell_cost", None)
    waypoints = planner.grid.astar_search(planner.blocked, (sx, sy), (gx, gy), cell_cost=cell_cost)
    sim.reset(sx, sy, stheta)
    goal_reached = False

    if waypoints is None:
        for _ in range(max_steps):
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True
                break
            sim.step(0.0, 0.0)
    else:
        tracker = WaypointTracker(waypoints, lookahead_m=0.35)
        for _ in range(max_steps):
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True
                break
            v_cmd, w_cmd = tracker.get_target_and_control(sim)
            sim.step(v_cmd, w_cmd)
    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
        goal_reached = True
    return sim.get_trajectory_xy(), waypoints, goal_reached


def analyze_scene(scene_name: str, cfg: Dict) -> Dict:
    loader = ReplicaGSLoader()
    gmap = loader.load_scene(scene_name, use_v1_semantic=True)
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    r_robot = float(robot_cfg["radius_m"])
    infl = float(grid_cfg["inflation_margin_m"])
    col_gt = CollisionGT(scene_name, robot_radius=r_robot)
    episodes = load_scene_episodes(scene_name, limit=cfg["episodes_per_scene"])

    # Nạp trực tiếp mesh v1.0 để xác định chính xác tên lớp gốc 101-class & nhãn 6-class của vật cản tại điểm va chạm
    v1_dir = os.path.join(ROOT_DIR, "data", "Replica_v1", REPLICA_V1_SCENE_MAP[scene_name])
    has_v1_mesh = os.path.isdir(v1_dir)
    mesh_obs_tree = None
    mesh_obs_nav = None
    mesh_obs_raw = None
    if has_v1_mesh:
        verts, v_nav, v_oid, oid_to_raw = load_replica_v1_semantic_mesh(v1_dir)
        # Chỉ giữ các đỉnh mesh nằm trong dải chiều cao vật cản của CollisionGT [0.18, 1.35] m
        if gmap.floor_plane_abc is not None:
            a, b, c = gmap.floor_plane_abc
            vz_rel = verts[:, 2] - (a * verts[:, 0] + b * verts[:, 1] + c)
        else:
            vz_rel = verts[:, 2] - gmap.z_floor
        obs_v_mask = (vz_rel >= 0.15) & (vz_rel <= 1.35) & (v_nav >= 2)
        mesh_obs_xy = verts[obs_v_mask, :2].astype(np.float64)
        mesh_obs_nav = v_nav[obs_v_mask]
        mesh_obs_raw = [oid_to_raw.get(int(o), "undefined") for o in v_oid[obs_v_mask]]
        mesh_obs_tree = cKDTree(mesh_obs_xy)

    # Xây dựng các bản đồ chẩn đoán trên cùng lưới 0.05m của planner
    grid = Grid2D(gmap.bounds, resolution=grid_cfg["resolution_m"])
    xy_slice, radii_slice, _ = slice_gaussians_for_navigation(
        gmap,
        z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"],
        opacity_threshold=grid_cfg["opacity_threshold"],
    )
    raw_occ_min2 = rasterize_gaussians_to_mask(grid, xy_slice, radii_slice, min_count=2)
    raw_occ_min1 = rasterize_gaussians_to_mask(grid, xy_slice, radii_slice, min_count=1)
    blocked_min2 = grid.inflate_mask(raw_occ_min2, radius_m=r_robot + infl)
    blocked_min1 = grid.inflate_mask(raw_occ_min1, radius_m=r_robot + infl)

    # Lát cắt không lọc opacity để kiểm tra xem có phải ngưỡng opacity > 0.20 bỏ mất vật cản không
    xy_all_op, radii_all_op, _ = slice_gaussians_for_navigation(
        gmap,
        z_min=robot_cfg["z_min_m"],
        z_max=robot_cfg["z_max_m"],
        opacity_threshold=0.0,
    )
    raw_occ_all_op = rasterize_gaussians_to_mask(grid, xy_all_op, radii_all_op, min_count=1)
    blocked_all_op = grid.inflate_mask(raw_occ_all_op, radius_m=r_robot + infl)

    # Đối chiếu trực tiếp 2 lưới occupancy gốc (trước khi nở): CollisionGT (occupied = sdf <= 0) vs 3DGS raw_occ
    gt_occ = col_gt._sdf_grid <= 0.0
    # Đếm tỷ lệ ô trong không gian tự do của 3DGS (sau nở 0.30m) nhưng lại vi phạm CollisionGT (sdf <= 0.25m)
    xs_g = grid.xmin + (np.arange(grid.width) + 0.5) * grid.resolution
    ys_g = grid.ymin + (np.arange(grid.height) + 0.5) * grid.resolution
    xx_g, yy_g = np.meshgrid(xs_g, ys_g)
    # Truy vấn SDF tại tâm từng ô lưới planner
    sdf_at_grid = np.zeros((grid.height, grid.width), dtype=np.float32)
    for iy in range(grid.height):
        for ix in range(grid.width):
            _, clr, _, _ = col_gt.query_clearance(float(xx_g[iy, ix]), float(yy_g[iy, ix]), radius=r_robot)
            sdf_at_grid[iy, ix] = clr
    gt_blocked_r25 = sdf_at_grid <= 0.0
    # Vùng "hở" (false-free): planner tưởng tự do (~blocked_min2) nhưng thực tế va chạm (gt_blocked_r25)
    false_free_min2 = (~blocked_min2) & gt_blocked_r25
    false_free_min1 = (~blocked_min1) & gt_blocked_r25
    false_free_all_op = (~blocked_all_op) & gt_blocked_r25

    scene_report: Dict = {
        "scene_name": scene_name,
        "collision_gt_source": col_gt.gt_data.get("source", "unknown"),
        "collision_gt_mode": col_gt.gt_mode,
        "collision_gt_robot_radius_m": r_robot,
        "planner_inflation_radius_m": round(r_robot + infl, 3),
        "grid_false_free_cells": {
            "total_gt_blocked_cells": int(np.sum(gt_blocked_r25)),
            "false_free_cells_min_count_2": int(np.sum(false_free_min2)),
            "false_free_cells_min_count_1": int(np.sum(false_free_min1)),
            "false_free_cells_min_count_1_no_opacity_thresh": int(np.sum(false_free_all_op)),
            "cells_recovered_by_min_count_1": int(np.sum(false_free_min2 & (~false_free_min1))),
        },
        "baselines": {},
        "min_count_ablation": {},
    }

    for bid in ("B1", "B3"):
        planner = _build_planner_with_min_count(bid, gmap, cfg, min_count=2)
        sim = UnicycleSim(
            dt=robot_cfg["dt_s"],
            v_max=robot_cfg["v_max_mps"],
            omega_max=robot_cfg["omega_max_radps"],
            robot_radius=r_robot,
        )

        total_steps = 0
        total_col_steps = 0
        col_episodes = 0
        min_clr_global = float("inf")
        worst_collision = None

        # Phân tách nguyên nhân tại từng bước va chạm
        cause_counts = Counter()
        gt_sdf_class_counts = Counter()
        v1_nav_class_counts = Counter()
        v1_raw_class_counts = Counter()
        v1_nav_class_map_mismatch = Counter()
        v1_raw_class_map_mismatch = Counter()
        ep_first_hit_raw = Counter()

        for ep in episodes:
            traj_xy, waypoints, goal_reached = _simulate_and_collect_trajectory(planner, ep, sim)
            total_steps += len(traj_xy)
            ep_had_col = False

            for step_idx, pt in enumerate(traj_xy):
                x, y = float(pt[0]), float(pt[1])
                is_col, clr, gt_name, gt_cls = col_gt.query_clearance(x, y, radius=r_robot)
                if clr < min_clr_global:
                    min_clr_global = clr
                if not is_col:
                    continue

                total_col_steps += 1
                ix, iy = planner.grid.world_to_grid(x, y)
                in_planner_blocked = bool(planner.blocked[iy, ix])
                in_min1_blocked = bool(blocked_min1[iy, ix])
                in_all_op_blocked = bool(blocked_all_op[iy, ix])

                if in_planner_blocked:
                    cause = "tracker_overshoot_inside_planner_blocked"
                elif in_min1_blocked:
                    cause = "filtered_by_min_count_2"
                elif in_all_op_blocked:
                    cause = "filtered_by_opacity_gt_0.20"
                else:
                    cause = "missing_in_3dgs_slice_vs_rgbd_sdf"
                cause_counts[cause] += 1
                gt_sdf_class_counts[f"{gt_cls}:{NAV_CLASS_NAMES.get(gt_cls, 'other')}"] += 1

                # Tra cứu lớp thật Replica v1.0 trên mesh gốc
                v1_nav_lbl = -1
                v1_raw_lbl = "unknown"
                v1_dist_m = -1.0
                if mesh_obs_tree is not None:
                    d_nn, idx_nn = mesh_obs_tree.query([x, y], k=1)
                    v1_nav_lbl = int(mesh_obs_nav[idx_nn])
                    v1_raw_lbl = str(mesh_obs_raw[idx_nn])
                    v1_dist_m = float(d_nn)
                    cls_key = f"{v1_nav_lbl}:{NAV_CLASS_NAMES.get(v1_nav_lbl, 'other')}"
                    v1_nav_class_counts[cls_key] += 1
                    v1_raw_class_counts[v1_raw_lbl] += 1
                    if not in_planner_blocked:
                        v1_nav_class_map_mismatch[cls_key] += 1
                        v1_raw_class_map_mismatch[v1_raw_lbl] += 1

                if not ep_had_col:
                    ep_had_col = True
                    col_episodes += 1
                    ep_first_hit_raw[v1_raw_lbl] += 1

                if worst_collision is None or clr < worst_collision["clearance_m"]:
                    worst_collision = {
                        "episode_id": ep["episode_id"],
                        "step_idx": step_idx,
                        "xy": [round(x, 4), round(y, 4)],
                        "clearance_m": round(float(clr), 4),
                        "cause": cause,
                        "in_planner_blocked": in_planner_blocked,
                        "gt_sdf_class": f"{gt_cls}:{NAV_CLASS_NAMES.get(gt_cls, 'other')}",
                        "v1_mesh_nav_class": f"{v1_nav_lbl}:{NAV_CLASS_NAMES.get(v1_nav_lbl, 'other')}",
                        "v1_mesh_raw_class": v1_raw_lbl,
                        "v1_mesh_dist_m": round(v1_dist_m, 4),
                    }

        scene_report["baselines"][bid] = {
            "total_episodes": len(episodes),
            "episodes_with_collision": col_episodes,
            "collision_free_pct": round(100.0 * (len(episodes) - col_episodes) / len(episodes), 2),
            "total_sim_steps": total_steps,
            "total_collision_steps": total_col_steps,
            "min_clearance_global_m": round(float(min_clr_global), 4),
            "cause_breakdown_steps": dict(cause_counts),
            "cause_breakdown_pct": {
                k: round(100.0 * v / max(1, total_col_steps), 2) for k, v in cause_counts.items()
            },
            "gt_sdf_class_breakdown_steps": dict(gt_sdf_class_counts),
            "v1_mesh_nav_class_all_col_steps": dict(v1_nav_class_counts.most_common()),
            "v1_mesh_raw_class_top10_all_col_steps": dict(v1_raw_class_counts.most_common(10)),
            "v1_mesh_nav_class_map_mismatch_steps": dict(v1_nav_class_map_mismatch.most_common()),
            "v1_mesh_raw_class_top10_map_mismatch_steps": dict(v1_raw_class_map_mismatch.most_common(10)),
            "first_collision_per_episode_raw_class": dict(ep_first_hit_raw.most_common(10)),
            "worst_collision": worst_collision,
        }

        # Đối chứng min_count=1 vs min_count=2
        ablation_rows = {}
        for mc in (2, 1):
            p_mc = _build_planner_with_min_count(bid, gmap, cfg, min_count=mc)
            s_mc = UnicycleSim(
                dt=robot_cfg["dt_s"],
                v_max=robot_cfg["v_max_mps"],
                omega_max=robot_cfg["omega_max_radps"],
                robot_radius=r_robot,
            )
            res_list = [p_mc.run_episode(ep, col_gt, s_mc) for ep in episodes]
            ablation_rows[f"min_count_{mc}"] = {
                "sr_pct": round(100.0 * float(np.mean([r.success for r in res_list])), 2),
                "goal_reached_pct": round(100.0 * float(np.mean([r.goal_reached for r in res_list])), 2),
                "collision_free_pct": round(100.0 * float(np.mean([r.is_collision_free for r in res_list])), 2),
                "spl": round(float(np.mean([r.spl for r in res_list])), 4),
                "violation_rate_pct": round(float(np.mean([r.violation_rate_pct for r in res_list])), 2),
                "min_clearance_mean_m": round(float(np.mean([r.min_clearance_m for r in res_list])), 4),
                "min_clearance_global_m": round(float(np.min([r.min_clearance_m for r in res_list])), 4),
            }
        scene_report["min_count_ablation"][bid] = ablation_rows

    return scene_report


def main() -> int:
    cfg = load_s04_config()
    out = {
        "description": (
            "Phan tich dinh luong cac diem va cham cua B1 (Occupancy-AStar) va B3 (HardSemantic-AStar) "
            "tren Replica room0 & office0 (50 episodes/scene), tra loi Muc 1 [High] Issue #4."
        ),
        "violation_evaluation_definition": {
            "source": "CollisionGT (Sprint03/src/collision_gt.py) tren luoi Euclidean SDF 0.05m duoc dung tu RGB-D depth fusion (334 khung/scene), KHONG tinh theo hat 3DGS.",
            "collision_condition": "clearance = sdf_m(x, y) - robot_radius <= 0.0 (robot_radius = 0.25 m)",
            "planner_occupancy_source": "3DGS slice (z_rel in [0.15, 1.30] m, opacity > 0.20, min_count = 2) no dia 0.30 m (0.25 m + 0.05 m margin).",
        },
        "scenes": {},
    }

    for sc in cfg["benchmark_scenes"]:
        print(f"\n[ANALYZE] Dang phan tich va cham B1/B3 tren {sc} (50 episodes)...")
        rep = analyze_scene(sc, cfg)
        out["scenes"][sc] = rep
        for bid in ("B1", "B3"):
            b = rep["baselines"][bid]
            print(
                f"  [{bid}@{sc}] ColEps={b['episodes_with_collision']}/50 | "
                f"ColSteps={b['total_collision_steps']}/{b['total_sim_steps']} | "
                f"GlobalMinClr={b['min_clearance_global_m']:+.4f}m"
            )
            print(f"     Causes (%) : {b['cause_breakdown_pct']}")
            print(f"     V1 NavCls  : {b['v1_mesh_nav_class_all_col_steps']}")
            print(f"     V1 RawTop5 : {dict(list(b['v1_mesh_raw_class_top10_all_col_steps'].items())[:5])}")
            ab2 = rep["min_count_ablation"][bid]["min_count_2"]
            ab1 = rep["min_count_ablation"][bid]["min_count_1"]
            print(
                f"     Ablation   : min_count=2 (SR={ab2['sr_pct']}%, CF={ab2['collision_free_pct']}%, Viol={ab2['violation_rate_pct']}%) "
                f"vs min_count=1 (SR={ab1['sr_pct']}%, CF={ab1['collision_free_pct']}%, Viol={ab1['violation_rate_pct']}%)"
            )

    out_path = os.path.join(ROOT_DIR, "Sprint04", "logs", "b1_b3_collision_analysis.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[V] Da luu bao cao phan tich va cham vao: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
