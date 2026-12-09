# -*- coding: utf-8 -*-
"""
generate_episodes.py
Task 4: Sinh tập kịch bản điều hướng (Navigation Episodes) cho toàn bộ 8 scene Replica thật.
Yêu cầu: >= 50 episodes / scene (Mặc định: 60 episodes / scene, tổng cộng 480 episodes).
Mỗi episode đảm bảo:
  1. Điểm xuất phát (start) và điểm đích (goal) không va chạm trên SDF GT thật (clearance >= 0.08m).
  2. Có đường đi hợp lệ nối start -> goal trên không gian tự do (tính `shortest_path_m` bằng Dijkstra
     trên lưới 8-láng-giềng để Evaluator tính chính xác SPL theo Anderson et al. 2018).
  3. Đường đi ngắn nhất geodesic >= min_geo (mặc định 2.0m theo roadmap S3, không hạ ngưỡng) và
     khoảng cách Euclidean >= min_euclid (mặc định 1.2m).
"""

import heapq
import json
import math
import os
import sys
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.collision_gt import CollisionGT
from src.replica_loader import ReplicaGSLoader


def compute_grid_shortest_path(
    col_gt: CollisionGT,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    robot_radius: float = 0.25,
) -> Optional[float]:
    """Tính đường đi ngắn nhất geodesic (mét) trên lưới free-space (sdf > robot_radius) bằng A* 8 hướng."""
    if col_gt.gt_mode != "sdf_grid":
        return math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])

    sdf = col_gt._sdf_grid
    res = float(col_gt._sdf_res)
    ox, oy = float(col_gt._sdf_origin[0]), float(col_gt._sdf_origin[1])
    h, w = sdf.shape
    free = sdf > robot_radius

    sx = int(np.clip(round((start_xy[0] - ox) / res - 0.5), 0, w - 1))
    sy = int(np.clip(round((start_xy[1] - oy) / res - 0.5), 0, h - 1))
    gx = int(np.clip(round((goal_xy[0] - ox) / res - 0.5), 0, w - 1))
    gy = int(np.clip(round((goal_xy[1] - oy) / res - 0.5), 0, h - 1))
    if not free[sy, sx] or not free[gy, gx]:
        return None

    nbrs = [
        (1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
        (1, 1, res * math.sqrt(2.0)), (1, -1, res * math.sqrt(2.0)),
        (-1, 1, res * math.sqrt(2.0)), (-1, -1, res * math.sqrt(2.0)),
    ]
    g_score = {(sx, sy): 0.0}
    pq = [(math.hypot(gx - sx, gy - sy) * res, 0.0, sx, sy)]
    visited = set()

    while pq:
        _, g, x, y = heapq.heappop(pq)
        if (x, y) in visited:
            continue
        visited.add((x, y))
        if x == gx and y == gy:
            return float(g)
        for dx, dy, step_cost in nbrs:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and (nx, ny) not in visited:
                ng = g + step_cost
                if ng < g_score.get((nx, ny), 1e9):
                    g_score[(nx, ny)] = ng
                    f = ng + math.hypot(gx - nx, gy - ny) * res
                    heapq.heappush(pq, (f, ng, nx, ny))
    return None


def generate_episodes_for_scene(
    scene_name: str,
    num_episodes: int = 60,
    min_geo: float = 2.0,
    min_euclid: float = 1.2,
    safe_margin: float = 0.08,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed + sum(ord(c) for c in scene_name) * 17)
    col_gt = CollisionGT(scene_name, robot_radius=0.25)

    # Lấy tập các ô an toàn thực tế từ lưới SDF để lấy mẫu nhanh và chính xác
    if col_gt.gt_mode == "sdf_grid":
        sdf = col_gt._sdf_grid
        res = float(col_gt._sdf_res)
        ox, oy = float(col_gt._sdf_origin[0]), float(col_gt._sdf_origin[1])
        ys, xs = np.where(sdf >= (0.25 + safe_margin))
        if len(xs) < 20:
            ys, xs = np.where(sdf >= 0.27)
        cand_xy = np.stack([ox + (xs + 0.5) * res, oy + (ys + 0.5) * res], axis=-1)
    else:
        cand_xy = None

    xmin, xmax, ymin, ymax = col_gt.bounds
    episodes = []
    attempts = 0
    max_attempts = num_episodes * 400

    while len(episodes) < num_episodes and attempts < max_attempts:
        attempts += 1

        if cand_xy is not None and len(cand_xy) >= 2:
            i1, i2 = int(rng.integers(0, len(cand_xy))), int(rng.integers(0, len(cand_xy)))
            sx, sy = float(cand_xy[i1, 0]), float(cand_xy[i1, 1])
            gx, gy = float(cand_xy[i2, 0]), float(cand_xy[i2, 1])
        else:
            sx = float(rng.uniform(xmin + 0.40, xmax - 0.40))
            sy = float(rng.uniform(ymin + 0.40, ymax - 0.40))
            gx = float(rng.uniform(xmin + 0.40, xmax - 0.40))
            gy = float(rng.uniform(ymin + 0.40, ymax - 0.40))

        dist = math.hypot(gx - sx, gy - sy)
        if dist < min_euclid:
            continue

        s_col, s_clear, _, _ = col_gt.query_clearance(sx, sy)
        if s_col or s_clear < safe_margin * 0.5:
            continue
        g_col, g_clear, _, _ = col_gt.query_clearance(gx, gy)
        if g_col or g_clear < safe_margin * 0.5:
            continue

        shortest_m = compute_grid_shortest_path(col_gt, (sx, sy), (gx, gy), robot_radius=0.25)
        if shortest_m is None or shortest_m < min_geo:
            continue

        has_los_obstacle = col_gt.check_segment_collision((sx, sy), (gx, gy), radius=0.22)
        if not has_los_obstacle and rng.random() < 0.65 and attempts < max_attempts * 0.7:
            continue

        stheta = float(rng.uniform(-math.pi, math.pi))
        ep_id = f"{scene_name}_ep_{len(episodes):03d}"
        episodes.append({
            "episode_id": ep_id,
            "scene_name": scene_name,
            "start": [round(sx, 4), round(sy, 4), round(stheta, 4)],
            "goal": [round(gx, 4), round(gy, 4)],
            "euclidean_dist_m": round(dist, 4),
            "shortest_path_m": round(shortest_m, 4),
            "start_clearance_m": round(s_clear, 4),
            "goal_clearance_m": round(g_clear, 4),
            "requires_obstacle_avoidance": bool(has_los_obstacle),
            "max_steps": 400,
            "goal_tolerance_m": 0.25,
        })

    n_obstructed = sum(1 for e in episodes if e["requires_obstacle_avoidance"])
    geos = [e["shortest_path_m"] for e in episodes]
    return {
        "scene_name": scene_name,
        "num_episodes": len(episodes),
        "min_geo_threshold_m": min_geo,
        "obstructed_ratio_pct": round(100.0 * n_obstructed / max(1, len(episodes)), 1),
        "avg_euclidean_dist_m": round(float(np.mean([e["euclidean_dist_m"] for e in episodes])), 3) if episodes else 0.0,
        "min_shortest_path_m": round(float(np.min(geos)), 3) if geos else 0.0,
        "median_shortest_path_m": round(float(np.median(geos)), 3) if geos else 0.0,
        "avg_shortest_path_m": round(float(np.mean(geos)), 3) if geos else 0.0,
        "max_shortest_path_m": round(float(np.max(geos)), 3) if geos else 0.0,
        "episodes": episodes,
    }


def generate_all_scene_episodes(num_per_scene: int = 60):
    s03_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    episodes_dir = os.path.join(s03_dir, "episodes")
    os.makedirs(episodes_dir, exist_ok=True)

    print("=" * 86)
    print("  SINH BO BENCHMARK EPISODES CHO 8 SCENE REPLICA THAT (>= 50 episodes/scene, CO SPL GEODESIC)")
    print("=" * 86)

    summary = {}
    total_eps = 0
    for scene_name in ReplicaGSLoader.REPLICA_SCENES:
        data = generate_episodes_for_scene(scene_name, num_episodes=num_per_scene)
        out_path = os.path.join(episodes_dir, f"{scene_name}_episodes.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        total_eps += data["num_episodes"]
        summary[scene_name] = {
            "num_episodes": data["num_episodes"],
            "avg_dist_m": data["avg_euclidean_dist_m"],
            "min_shortest_path_m": data["min_shortest_path_m"],
            "median_shortest_path_m": data["median_shortest_path_m"],
            "avg_shortest_path_m": data["avg_shortest_path_m"],
            "max_shortest_path_m": data["max_shortest_path_m"],
            "obstructed_pct": data["obstructed_ratio_pct"],
            "file": f"{scene_name}_episodes.json",
        }
        print(
            f"[+] {scene_name:<8} | {data['num_episodes']} episodes | "
            f"Euclid={data['avg_euclidean_dist_m']:.2f}m | "
            f"Geodesic min/med/avg/max={data['min_shortest_path_m']:.2f}/{data['median_shortest_path_m']:.2f}/{data['avg_shortest_path_m']:.2f}/{data['max_shortest_path_m']:.2f}m | "
            f"Obstructed={data['obstructed_ratio_pct']}%"
        )

    with open(os.path.join(episodes_dir, "episodes_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"total_episodes": total_eps, "scenes": summary}, f, indent=2)

    print("=" * 86)
    print(f"[V] Hoan tat sinh tong cong {total_eps} episodes cho 8 scene Replica that!")


if __name__ == "__main__":
    generate_all_scene_episodes(60)
