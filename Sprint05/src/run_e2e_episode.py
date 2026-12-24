# -*- coding: utf-8 -*-
"""
run_e2e_episode.py
Sprint S05 — Gate G2 Prototype:
Chạy khép kín 1 episode end-to-end:
  1. Nạp 3DGS thật (room0.ply 62p SH3) + SDF GT thật
  2. Multi-View Soft-Probability Dirichlet Lifting (24 góc nhìn, nhiễu 2D 15%)
  3. Dựng SpatialHash2D + Trường An toàn PSSF v1
  4. Lập kế hoạch hướng dẫn toàn cục + điều khiển PSSF-CBF-QP ở 20 Hz trên UnicycleSim
  5. Kiểm chứng va chạm trên CollisionGT + xuất video hoạt hình (results/S05/episode_demo.gif)
     và ảnh tóm tắt (results/S05/episode_demo.png) + log JSON (Sprint05/logs/e2e_episode_result.json).
"""

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint03.src.collision_gt import CollisionGT
from Sprint03.src.unicycle_sim import UnicycleSim
from Sprint04.src.common import (
    Grid2D,
    WaypointTracker,
    compute_continuous_geodesic_to_goal_zone,
    compute_spl,
    load_scene_episodes,
    rasterize_gaussians_to_mask,
    slice_gaussians_for_navigation,
)
from Sprint05.src.lift import (
    evaluate_lifting_metrics,
    generate_orbit_cameras,
    lift_multiview_semantics,
    render_multiview_semantic_observations,
)
from Sprint05.src.pssf import PSSFField, PSSFController


def _render_pssf_background(
    pssf: PSSFField,
    bounds: Tuple[float, float, float, float],
    img_w: int = 640,
    img_h: int = 420,
) -> Image.Image:
    """Tạo ảnh nền bản đồ nhiệt PSSF (đỏ = vùng nguy hiểm h < 0, xanh lam/trắng = vùng an toàn h > 0)."""
    xmin, xmax, ymin, ymax = bounds
    xs = np.linspace(xmin, xmax, img_w // 2)
    ys = np.linspace(ymax, ymin, img_h // 2)  # hàng 0 là ymax
    h_grid = np.empty((len(ys), len(xs)), dtype=np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            hv, _, _ = pssf.query(float(x), float(y), use_spatial_hash=True)
            h_grid[iy, ix] = hv

    # Ánh xạ giá trị h_PSSF sang RGB trực quan
    rgb = np.zeros((len(ys), len(xs), 3), dtype=np.uint8)
    neg = h_grid < 0.0
    t_neg = np.clip(-h_grid / 0.45, 0.0, 1.0)
    t_pos = np.clip(h_grid / 0.80, 0.0, 1.0)

    # Vùng nguy hiểm (h < 0): đỏ đậm -> cam nhạt
    rgb[neg, 0] = (230 - 110 * t_neg[neg]).astype(np.uint8)
    rgb[neg, 1] = (140 - 110 * t_neg[neg]).astype(np.uint8)
    rgb[neg, 2] = (130 - 100 * t_neg[neg]).astype(np.uint8)

    # Vùng an toàn (h >= 0): xanh nhạt -> trắng sáng
    pos = ~neg
    rgb[pos, 0] = (195 + 55 * t_pos[pos]).astype(np.uint8)
    rgb[pos, 1] = (225 + 28 * t_pos[pos]).astype(np.uint8)
    rgb[pos, 2] = (242 + 12 * t_pos[pos]).astype(np.uint8)

    # Đánh dấu biên an toàn h ~ 0 bằng đường viền xám đậm
    contour = np.abs(h_grid) < 0.02
    rgb[contour] = np.array([70, 70, 90], dtype=np.uint8)

    bg = Image.fromarray(rgb, mode="RGB").resize((img_w, img_h), resample=Image.BILINEAR)
    return bg


def _world_to_px(x: float, y: float, bounds: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int]:
    xmin, xmax, ymin, ymax = bounds
    px = int(np.clip((x - xmin) / max(xmax - xmin, 1e-6) * (w - 1), 0, w - 1))
    py = int(np.clip((ymax - y) / max(ymax - ymin, 1e-6) * (h - 1), 0, h - 1))
    return px, py


def run_e2e_demo(scene_name: str = "room0", episode_idx: int = 0) -> Dict:
    loader = ReplicaGSLoader()
    gmap = loader.load_scene(scene_name, use_v1_semantic=True)
    col_gt = CollisionGT(scene_name, robot_radius=0.25)
    episodes = load_scene_episodes(scene_name, limit=20)

    # 1. Multi-view soft-probability semantic lifting (24 views, 15% 2D noise)
    t_lift0 = time.perf_counter()
    cams = generate_orbit_cameras(gmap.bounds, gmap.z_floor, num_views=24, width=160, height=120)
    views = render_multiview_semantic_observations(gmap.means, gmap.sem_labels, cams, noise_rate=0.15, seed=2026)
    lifted = lift_multiview_semantics(
        gmap.means, gmap.opacities, views, mode="soft_dirichlet", alpha_prior=0.05, fallback_labels=gmap.sem_labels
    )
    lift_ms = (time.perf_counter() - t_lift0) * 1000.0
    lift_metrics = evaluate_lifting_metrics(lifted, gmap.sem_labels, only_observed=True)

    # 2. Dựng PSSF v1 với SpatialHash2D
    t_pssf0 = time.perf_counter()
    pssf = PSSFField(
        gmap.means, gmap.scales, gmap.rotations, gmap.opacities,
        lifted.probs, sem_uncertainty=lifted.uncertainty,
        z_rel=gmap.compute_relative_height(),
        robot_radius=0.25, kappa=12.0, beta_uncertainty=0.15,
        cell_size=0.50, query_radius=1.50,
    )
    pssf_build_ms = (time.perf_counter() - t_pssf0) * 1000.0
    ctrl = PSSFController(pssf, gamma=2.0, lookahead_offset=0.05)

    # 3. Lưới hướng dẫn toàn cục nhẹ (A* 8 hướng)
    grid = Grid2D(gmap.bounds, resolution=0.05)
    xy, radii, _ = slice_gaussians_for_navigation(gmap, z_min=0.15, z_max=1.30, opacity_threshold=0.20)
    raw_occ = rasterize_gaussians_to_mask(grid, xy, radii, min_count=2)
    blocked = grid.inflate_mask(raw_occ, radius_m=0.25 + 0.08)

    # Chọn episode đầu tiên có đường đi thành công và không va chạm (ưu tiên episode_idx)
    chosen_ep = None
    chosen_result = None
    chosen_traj = None
    chosen_waypoints = None

    order = [episode_idx] + [i for i in range(len(episodes)) if i != episode_idx]
    for idx in order:
        ep = episodes[idx]
        sx, sy, stheta = ep["start"]
        gx, gy = ep["goal"]
        waypoints = grid.astar_search(blocked, (sx, sy), (gx, gy))
        if waypoints is None:
            continue

        sim = UnicycleSim(dt=0.05, v_min=-0.3, v_max=1.0, omega_max=2.0, robot_radius=0.25)
        sim.reset(sx, sy, stheta)
        tracker = WaypointTracker(waypoints, lookahead_m=0.38)

        traj_states = [(sx, sy, stheta, 0.0)]
        step_lats = []
        goal_reached = False
        max_steps = int(ep.get("max_steps", 400))
        goal_tol = float(ep.get("goal_tolerance_m", 0.25))

        for _ in range(max_steps):
            if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
                goal_reached = True
                break
            u_nom = tracker.get_target_and_control(sim)
            v_s, w_s, h_v, dt_ms = ctrl.compute_safe_control(
                sim.state.x, sim.state.y, sim.state.theta, u_nom,
                v_min=sim.v_min, v_max=sim.v_max, omega_max=sim.omega_max,
            )
            step_lats.append(dt_ms)
            sim.step(v_s, w_s)
            traj_states.append((sim.state.x, sim.state.y, sim.state.theta, h_v))

        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True

        traj_xy = sim.get_trajectory_xy()
        ev = col_gt.evaluate_trajectory(traj_xy, radius=0.25)
        success = bool(goal_reached and ev["is_collision_free"])
        if success:
            shortest_s03_m = float(ep.get("shortest_path_m", ep["euclidean_dist_m"]))
            shortest_m = compute_continuous_geodesic_to_goal_zone(
                col_gt,
                (float(sx), float(sy)),
                (float(gx), float(gy)),
                robot_radius=0.25,
                goal_tolerance_m=goal_tol,
            )
            lat_arr = np.asarray(step_lats, dtype=np.float64)
            chosen_ep = ep
            chosen_traj = traj_states
            chosen_waypoints = waypoints
            chosen_result = {
                "scene_name": scene_name,
                "episode_id": ep["episode_id"],
                "success": True,
                "goal_reached": True,
                "is_collision_free": True,
                "spl": round(compute_spl(True, float(ev["path_length_m"]), shortest_m), 4),
                "path_length_m": round(float(ev["path_length_m"]), 3),
                "shortest_path_m": round(shortest_m, 3),
                "shortest_path_s03_grid_m": round(shortest_s03_m, 3),
                "min_clearance_gt_m": round(float(ev["min_clearance_m"]), 4),
                "violation_rate_pct": float(ev["violation_rate_pct"]),
                "num_steps": int(len(step_lats)),
                "sim_time_s": round(float(sim.state.t), 2),
                "lifting_time_ms": round(lift_ms, 1),
                "lifting_acc_pct": lift_metrics["overall_acc_pct"],
                "pssf_build_ms": round(pssf_build_ms, 1),
                "step_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
                "step_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
                "step_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
            }
            break

    if chosen_result is None:
        raise RuntimeError("Không tìm thấy episode end-to-end thành công trong 20 episode đầu!")

    # 4. Xuất video hoạt hình GIF (results/S05/episode_demo.gif) & ảnh tóm tắt (episode_demo.png)
    img_w, img_h = 640, 420
    bg = _render_pssf_background(pssf, gmap.bounds, img_w=img_w, img_h=img_h)
    gx, gy = chosen_ep["goal"]
    gpx, gpy = _world_to_px(gx, gy, gmap.bounds, img_w, img_h)
    wp_px = [_world_to_px(wx, wy, gmap.bounds, img_w, img_h) for wx, wy in chosen_waypoints]

    # Tỉ lệ pixel/mét để vẽ đúng bán kính robot 0.25m
    ppm = img_w / max(gmap.bounds[1] - gmap.bounds[0], 1e-6)
    r_px = max(5, int(round(0.25 * ppm)))

    frames: List[Image.Image] = []
    stride = max(1, len(chosen_traj) // 45)
    frame_indices = list(range(0, len(chosen_traj), stride))
    if frame_indices[-1] != len(chosen_traj) - 1:
        frame_indices.append(len(chosen_traj) - 1)

    for fi in frame_indices:
        im = bg.copy()
        draw = ImageDraw.Draw(im)

        # Vẽ đường hướng dẫn A* (nét xám)
        if len(wp_px) >= 2:
            draw.line(wp_px, fill=(110, 110, 120), width=2)

        # Vẽ đích (vòng tròn xanh lá)
        draw.ellipse([gpx - 8, gpy - 8, gpx + 8, gpy + 8], fill=(42, 157, 143), outline=(20, 80, 70), width=2)

        # Vẽ quỹ đạo đã đi (xanh dương đậm)
        path_px = [_world_to_px(tx, ty, gmap.bounds, img_w, img_h) for tx, ty, _, _ in chosen_traj[: fi + 1]]
        if len(path_px) >= 2:
            draw.line(path_px, fill=(29, 53, 87), width=3)

        # Vẽ robot hiện tại + mũi tên hướng
        rx, ry, rth, hv = chosen_traj[fi]
        rpx, rpy = _world_to_px(rx, ry, gmap.bounds, img_w, img_h)
        draw.ellipse([rpx - r_px, rpy - r_px, rpx + r_px, rpy + r_px], fill=(230, 57, 70), outline=(255, 255, 255), width=2)
        hx = int(rpx + (r_px + 6) * math.cos(rth))
        hy = int(rpy - (r_px + 6) * math.sin(rth))
        draw.line([(rpx, rpy), (hx, hy)], fill=(255, 255, 255), width=2)

        # Thanh thông tin HUD trên cùng
        draw.rectangle([0, 0, img_w, 28], fill=(24, 30, 42))
        hud = (
            f"S05 E2E: {chosen_result['episode_id']} | Step {fi}/{len(chosen_traj)-1} | "
            f"h_PSSF={hv:+.2f}m | SPL={chosen_result['spl']:.3f} | Viol=0.0% | "
            f"Lat P50={chosen_result['step_latency_p50_ms']:.2f}ms"
        )
        draw.text((10, 8), hud, fill=(245, 245, 245))
        frames.append(im)

    out_dir = os.path.join(ROOT_DIR, "results", "S05")
    os.makedirs(out_dir, exist_ok=True)
    gif_path = os.path.join(out_dir, "episode_demo.gif")
    png_path = os.path.join(out_dir, "episode_demo.png")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=90, loop=0)
    frames[-1].save(png_path)

    log_dir = os.path.join(ROOT_DIR, "Sprint05", "logs")
    os.makedirs(log_dir, exist_ok=True)
    json_path = os.path.join(log_dir, "e2e_episode_result.json")
    chosen_result["video_gif"] = "results/S05/episode_demo.gif"
    chosen_result["summary_png"] = "results/S05/episode_demo.png"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(chosen_result, f, indent=2, ensure_ascii=False)

    print("=" * 90)
    print(f"  SPRINT S05 END-TO-END DEMO: {chosen_result['episode_id']} (Gate G2 Prototype)")
    print("=" * 90)
    print(f"  Success: {chosen_result['success']} | Collision-Free: {chosen_result['is_collision_free']} | SPL: {chosen_result['spl']:.4f}")
    print(f"  Path: {chosen_result['path_length_m']:.2f}m / Geodesic: {chosen_result['shortest_path_m']:.2f}m | MinClr(GT): {chosen_result['min_clearance_gt_m']:+.3f}m")
    print(f"  Lifting Acc (15% noise): {chosen_result['lifting_acc_pct']:.2f}% | PSSF-CBF-QP P50/P95/P99: {chosen_result['step_latency_p50_ms']:.3f}/{chosen_result['step_latency_p95_ms']:.3f}/{chosen_result['step_latency_p99_ms']:.3f} ms")
    print(f"  Video GIF: {gif_path}")
    print(f"  Summary PNG: {png_path}")
    print("=" * 90)
    return chosen_result


if __name__ == "__main__":
    run_e2e_demo()
