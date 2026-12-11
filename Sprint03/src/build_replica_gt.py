# -*- coding: utf-8 -*-
"""
build_replica_gt.py
Task 3 & Plan B (Sprint S03): Xây dựng bản đồ 2D Occupancy + Signed Distance Field (SDF GT)
trực tiếp từ dữ liệu ảnh RGB-D depth và camera poses thật của 8 scene Replica tại data/Replica/.
Hỗ trợ:
  - Dựng bản đồ SDF GT thật với lấy mẫu dày (frame_stride=3, pixel_stride=4, floor_thresh=1)
    và ước lượng mặt sàn z_floor theo mode histogram (tránh lệch do điểm nhiễu thấp ở room2).
  - Vẽ bản đồ occupancy chồng quỹ đạo camera thật cho cả 8 scene (replica_8scenes_occupancy_overlay.png).
  - Chạy thực nghiệm đối chứng giảm stride cho room2 & office1 (occupancy_stride_ablation.json + PNG).
"""

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
DATA_ROOT = os.path.join(ROOT_DIR, "data", "Replica")
MESHES_GT_DIR = os.path.join(S03_DIR, "meshes_gt")
LOGS_DIR = os.path.join(S03_DIR, "logs")

ALL_8_SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]


def _load_rgbd_points(
    scene_name: str,
    data_root: str = DATA_ROOT,
    frame_stride: int = 3,
    pixel_stride: int = 4,
) -> Tuple[np.ndarray, np.ndarray, int]:
    scene_dir = os.path.join(data_root, scene_name)
    depth_dir = os.path.join(scene_dir, "depth")
    pose_dir = os.path.join(scene_dir, "pose")
    if not os.path.isdir(depth_dir):
        raise FileNotFoundError(f"Thiếu thư mục depth/ cho {scene_name}: {depth_dir}")

    with open(os.path.join(data_root, "cam_params.json"), "r", encoding="utf-8") as f:
        cam = json.load(f)["camera"]
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])
    depth_scale = float(cam.get("scale", 6553.5))

    frame_ids = sorted(
        int(fn.split(".")[0])
        for fn in os.listdir(depth_dir)
        if fn.endswith(".png") and os.path.isfile(os.path.join(pose_dir, f"{fn.split('.')[0]}.txt"))
    )[::frame_stride]

    pts_all = []
    cam_xyzs = []
    for fid in frame_ids:
        c2w = np.loadtxt(os.path.join(pose_dir, f"{fid}.txt"), dtype=np.float32)
        if not np.all(np.isfinite(c2w)):
            continue
        cam_xyzs.append(c2w[:3, 3])
        depth = np.asarray(Image.open(os.path.join(depth_dir, f"{fid}.png")), dtype=np.float32) / depth_scale
        H, W = depth.shape
        ys = np.arange(0, H, pixel_stride)
        xs = np.arange(0, W, pixel_stride)
        gx, gy = np.meshgrid(xs, ys)
        zs = depth[gy, gx]
        valid = (zs > 0.25) & (zs < 6.5)
        if not np.any(valid):
            continue
        xv = gx[valid].astype(np.float32)
        yv = gy[valid].astype(np.float32)
        zv = zs[valid].astype(np.float32)
        xc = (xv - cx) * zv / fx
        yc = (yv - cy) * zv / fy
        p_cam = np.stack([xc, yc, zv], axis=-1)
        p_w = (p_cam @ c2w[:3, :3].T) + c2w[:3, 3]
        pts_all.append(p_w)

    return np.concatenate(pts_all, axis=0), np.asarray(cam_xyzs, dtype=np.float32), len(frame_ids)


def _estimate_floor_plane(
    pts: np.ndarray, cam_xyzs: np.ndarray, method: str = "plane_fit"
) -> Tuple[np.ndarray, float, str, float, Dict]:
    """
    Trả về (plane_abc, z_floor_median, fit_branch, raw_tilt_deg, ransac_stats) với mặt sàn z_floor(x, y) = a*x + b*y + c.
    - method == 'p2': mặt phẳng ngang cố định z = percentile(2%)
    - method == 'plane_fit': khớp mặt phẳng sàn từ điểm thấp nhất trong từng ô 0.30m bằng
      RANSAC xác định (seed=2026) + OLS refit trên tập inlier, tránh bị lệch cục bộ khi bàn/ghế
      che một phía phòng (so với IRLS khởi tạo bằng OLS toàn bộ ô).
    """
    empty_stats = {
        "ransac_total_cells": 0,
        "ransac_inliers": 0,
        "ransac_inlier_ratio_pct": 0.0,
        "ransac_rms_residual_m": 0.0,
    }
    if method == "p2":
        z0 = float(np.percentile(pts[:, 2], 2))
        return np.array([0.0, 0.0, z0], dtype=np.float64), z0, "p2_fixed", 0.0, empty_stats

    # Lấy điểm thấp hơn camera ít nhất 0.35m, chia lưới thô 0.30m lấy phân vị 5% của z mỗi ô
    cam_z_min = float(np.percentile(cam_xyzs[:, 2], 5))
    low_pts = pts[pts[:, 2] < (cam_z_min - 0.35)]
    if len(low_pts) < 1000:
        z0 = float(np.percentile(pts[:, 2], 2))
        return np.array([0.0, 0.0, z0], dtype=np.float64), z0, "fallback_low_pts", 0.0, empty_stats

    cell = 0.30
    ix = np.floor(low_pts[:, 0] / cell).astype(np.int32)
    iy = np.floor(low_pts[:, 1] / cell).astype(np.int32)
    keys = ix.astype(np.int64) * 100000 + iy.astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    pts_s = low_pts[order]
    uniq_idx = np.flatnonzero(np.concatenate(([True], keys_s[1:] != keys_s[:-1])))
    ends = np.concatenate((uniq_idx[1:], [len(keys_s)]))

    floor_samples = []
    for s, e in zip(uniq_idx, ends):
        if e - s < 10:
            continue
        sub = pts_s[s:e]
        k5 = max(0, int(0.05 * (e - s)))
        idx_min = np.argpartition(sub[:, 2], k5)[k5]
        floor_samples.append(sub[idx_min])

    if len(floor_samples) < 15:
        z0 = float(np.percentile(pts[:, 2], 2))
        st = dict(empty_stats, ransac_total_cells=len(floor_samples))
        return np.array([0.0, 0.0, z0], dtype=np.float64), z0, "fallback_few_cells", 0.0, st

    fs = np.asarray(floor_samples, dtype=np.float64)
    n = len(fs)
    A = np.column_stack([fs[:, 0], fs[:, 1], np.ones(n, dtype=np.float64)])
    z = fs[:, 2]

    # RANSAC xác định trên tập điểm thấp nhất mỗi ô để loại hoàn toàn các ô bị đồ vật che sàn
    rng = np.random.default_rng(2026)
    best_inliers = None
    best_score = -10**9
    best_abc = np.array([0.0, 0.0, float(np.percentile(z, 10))], dtype=np.float64)
    for _ in range(600):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = fs[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        if abs(normal[2]) < 1e-6:
            continue
        a = -normal[0] / normal[2]
        b = -normal[1] / normal[2]
        if np.hypot(a, b) > 0.30:  # loại mặt phẳng nghiêng phi lý > ~17°
            continue
        c = p0[2] - a * p0[0] - b * p0[1]
        res = z - (a * fs[:, 0] + b * fs[:, 1] + c)
        inlier = np.abs(res) <= 0.05
        below = np.sum(res < -0.10)
        score = int(np.sum(inlier)) - 2 * int(below)
        if score > best_score:
            best_score = score
            best_inliers = inlier
            best_abc = np.array([a, b, c], dtype=np.float64)

    if best_inliers is not None and int(np.sum(best_inliers)) >= 10:
        abc, _, _, _ = np.linalg.lstsq(A[best_inliers], z[best_inliers], rcond=None)
    else:
        abc = best_abc

    # Tính số inlier & RMS phần dư của RANSAC sau OLS refit
    final_res = z - (A @ abc)
    inlier_mask = best_inliers if best_inliers is not None else (np.abs(final_res) <= 0.05)
    n_inliers = int(np.sum(inlier_mask))
    rms_res = float(np.sqrt(np.mean(final_res[inlier_mask] ** 2))) if n_inliers > 0 else 0.0
    ransac_stats = {
        "ransac_total_cells": int(n),
        "ransac_inliers": n_inliers,
        "ransac_inlier_ratio_pct": round(100.0 * n_inliers / max(1, n), 1),
        "ransac_rms_residual_m": round(rms_res, 4),
    }

    # Nếu độ nghiêng cực nhỏ (< 0.015 ~ 0.85 độ), giữ mặt phẳng ngang sạch
    slope = float(np.hypot(abc[0], abc[1]))
    raw_tilt_deg = float(np.degrees(np.arctan(slope)))
    if slope < 0.015:
        in2 = np.abs(z - (A @ abc)) < 0.08
        z_flat = float(np.median(z[in2])) if np.any(in2) else float(abc[2])
        return np.array([0.0, 0.0, z_flat], dtype=np.float64), z_flat, "plane_fit_flat", raw_tilt_deg, ransac_stats

    z_med = float(np.median(A[best_inliers] @ abc)) if (best_inliers is not None and np.any(best_inliers)) else float(np.median(A @ abc))
    return abc, z_med, "plane_fit_tilted", raw_tilt_deg, ransac_stats


def compute_occupancy_and_sdf(
    pts: np.ndarray,
    cam_xyzs: np.ndarray,
    resolution: float = 0.05,
    floor_thresh: int = 1,
    obs_thresh: int = 3,
    z_floor_method: str = "plane_fit",
) -> Dict:
    plane_abc, z_floor, fit_branch, raw_tilt_deg, ransac_stats = _estimate_floor_plane(
        pts, cam_xyzs, method=z_floor_method
    )
    z_plane_pts = plane_abc[0] * pts[:, 0] + plane_abc[1] * pts[:, 1] + plane_abc[2]
    z_rel = pts[:, 2] - z_plane_pts
    cam_h_vs_plane = cam_xyzs[:, 2] - (plane_abc[0] * cam_xyzs[:, 0] + plane_abc[1] * cam_xyzs[:, 1] + plane_abc[2])

    xmin = float(np.percentile(pts[:, 0], 0.2)) - 0.15
    xmax = float(np.percentile(pts[:, 0], 99.8)) + 0.15
    ymin = float(np.percentile(pts[:, 1], 0.2)) - 0.15
    ymax = float(np.percentile(pts[:, 1], 99.8)) + 0.15

    w_grid = int(np.ceil((xmax - xmin) / resolution))
    h_grid = int(np.ceil((ymax - ymin) / resolution))

    def to_ij(xy: np.ndarray):
        ix = np.clip(((xy[:, 0] - xmin) / resolution).astype(np.int32), 0, w_grid - 1)
        iy = np.clip(((xy[:, 1] - ymin) / resolution).astype(np.int32), 0, h_grid - 1)
        return ix, iy

    floor_mask = (z_rel >= -0.10) & (z_rel <= 0.14)
    obs_mask = (z_rel >= 0.18) & (z_rel <= 1.35)
    wall_mask = (z_rel > 1.35) & (z_rel <= 2.20)

    floor_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)
    obs_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)
    wall_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)

    if np.any(floor_mask):
        fx_i, fy_i = to_ij(pts[floor_mask, :2])
        np.add.at(floor_cnt, (fy_i, fx_i), 1)
    if np.any(obs_mask):
        ox_i, oy_i = to_ij(pts[obs_mask, :2])
        np.add.at(obs_cnt, (oy_i, ox_i), 1)
    if np.any(wall_mask):
        wx_i, wy_i = to_ij(pts[wall_mask, :2])
        np.add.at(wall_cnt, (wy_i, wx_i), 1)

    seen_floor = floor_cnt >= floor_thresh
    cx_i, cy_i = to_ij(cam_xyzs[:, :2])
    cam_grid = np.zeros((h_grid, w_grid), dtype=bool)
    cam_grid[cy_i, cx_i] = True
    cam_free = binary_dilation(cam_grid, iterations=max(1, int(round(0.20 / resolution))))

    raw_obs = obs_cnt >= obs_thresh
    obs_clean = binary_opening(raw_obs, iterations=1)
    obs_clean = binary_closing(obs_clean, iterations=1)

    interior = binary_closing(seen_floor | cam_free | obs_clean, iterations=3)
    occupied = obs_clean | (~interior)
    occupied[cam_grid & (obs_cnt < 10)] = False

    dist_free = distance_transform_edt(~occupied) * resolution
    dist_occ = distance_transform_edt(occupied) * resolution
    sdf_m = (dist_free - dist_occ).astype(np.float32)

    nearest_class = np.zeros((h_grid, w_grid), dtype=np.int32)
    is_wall_cell = (~interior) | (occupied & (wall_cnt >= 3))
    is_furn_cell = occupied & (~is_wall_cell)
    nearest_class[is_wall_cell] = 2
    nearest_class[is_furn_cell] = 3
    _, nearest_idx = distance_transform_edt(~occupied, return_indices=True)
    nearest_class = nearest_class[nearest_idx[0], nearest_idx[1]].astype(np.int32)

    free_area_m2 = float(np.sum(~occupied) * (resolution ** 2))
    bbox_area_m2 = float((xmax - xmin) * (ymax - ymin))
    return {
        "bounds": [round(xmin, 4), round(xmax, 4), round(ymin, 4), round(ymax, 4)],
        "z_floor": round(z_floor, 4),
        "floor_plane_abc": [round(float(v), 5) for v in plane_abc],
        "floor_tilt_deg": round(float(np.degrees(np.arctan(np.hypot(plane_abc[0], plane_abc[1])))), 2),
        "floor_raw_tilt_deg": round(raw_tilt_deg, 2),
        "floor_fit_branch": fit_branch,
        "ransac_total_cells": ransac_stats["ransac_total_cells"],
        "ransac_inliers": ransac_stats["ransac_inliers"],
        "ransac_inlier_ratio_pct": ransac_stats["ransac_inlier_ratio_pct"],
        "ransac_rms_residual_m": ransac_stats["ransac_rms_residual_m"],
        "resolution": resolution,
        "grid_shape": [h_grid, w_grid],
        "occupied": occupied,
        "sdf_m": sdf_m,
        "nearest_class": nearest_class,
        "free_area_m2": round(free_area_m2, 2),
        "bbox_area_m2": round(bbox_area_m2, 2),
        "free_ratio_pct": round(100.0 * free_area_m2 / max(bbox_area_m2, 1e-6), 1),
        "cam_xy": cam_xyzs[:, :2],
        "cam_xyzs": cam_xyzs,
        "cam_h_vs_plane": cam_h_vs_plane,
        "cam_height_mean_m": round(float(np.mean(cam_h_vs_plane)), 3),
        "cam_height_std_m": round(float(np.std(cam_h_vs_plane)), 3),
        "cam_height_range_m": round(float(np.ptp(cam_h_vs_plane)), 3),
        "raw_cam_z_std_m": round(float(np.std(cam_xyzs[:, 2])), 3),
        "raw_cam_z_range_m": round(float(np.ptp(cam_xyzs[:, 2])), 3),
    }


def save_scene_sdf_gt(
    scene_name: str,
    res_dict: Dict,
    num_frames: int,
    num_points: int,
    frame_stride: int,
    pixel_stride: int,
    out_dir: str = MESHES_GT_DIR,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    sdf_fn = f"{scene_name}_sdf.npz"
    sdf_path = os.path.join(out_dir, sdf_fn)
    nearest_class = res_dict["nearest_class"]
    nearest_cat_idx = np.where(nearest_class == 2, 0, 1).astype(np.int32)
    cat_names = np.array(["wall_structure", "furniture_obstacle"])
    bounds = res_dict["bounds"]

    np.savez_compressed(
        sdf_path,
        sdf_m=res_dict["sdf_m"],
        occupied=res_dict["occupied"].astype(np.uint8),
        nearest_class=nearest_class,
        nearest_cat_idx=nearest_cat_idx,
        cat_names=cat_names,
        origin_xy=np.array([bounds[0], bounds[2]], dtype=np.float32),
        resolution=np.float32(res_dict["resolution"]),
    )

    meta = {
        "scene_name": scene_name,
        "gt_mode": "sdf_grid",
        "source": f"replica_rgbd_depth_fusion (data/Replica/{scene_name}, frame_stride={frame_stride}, pixel_stride={pixel_stride})",
        "bounds": bounds,
        "z_floor": res_dict["z_floor"],
        "floor_plane_abc": res_dict.get("floor_plane_abc", [0.0, 0.0, res_dict["z_floor"]]),
        "floor_tilt_deg": res_dict.get("floor_tilt_deg", 0.0),
        "floor_raw_tilt_deg": res_dict.get("floor_raw_tilt_deg", 0.0),
        "floor_fit_branch": res_dict.get("floor_fit_branch", "unknown"),
        "cam_height_mean_m": res_dict.get("cam_height_mean_m", 0.0),
        "cam_height_std_m": res_dict.get("cam_height_std_m", 0.0),
        "resolution_m": res_dict["resolution"],
        "grid_shape": res_dict["grid_shape"],
        "free_area_m2": res_dict["free_area_m2"],
        "bbox_area_m2": res_dict["bbox_area_m2"],
        "free_ratio_pct": res_dict["free_ratio_pct"],
        "num_depth_frames_used": num_frames,
        "num_points_fused": num_points,
        "sdf_npz": sdf_fn,
    }
    with open(os.path.join(out_dir, f"{scene_name}_gt.json"), "w", encoding="utf-8") as jf:
        json.dump(meta, jf, indent=2)

    old_syn_mesh = os.path.join(out_dir, f"{scene_name}_mesh.ply")
    if os.path.isfile(old_syn_mesh):
        os.remove(old_syn_mesh)
    return meta


def plot_8scenes_occupancy_overlay(scene_results: Dict[str, Dict], out_png: str) -> None:
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=130)
    for ax, sc in zip(axes.flat, ALL_8_SCENES):
        r = scene_results[sc]
        occ = r["occupied"]
        xmin, xmax, ymin, ymax = r["bounds"]
        # Màu sáng = free space, màu tối = occupied/outside
        ax.imshow(
            (~occ).astype(np.float32),
            origin="lower",
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            extent=[xmin, xmax, ymin, ymax],
            aspect="equal",
        )
        cam_xy = r["cam_xy"]
        ax.plot(cam_xy[:, 0], cam_xy[:, 1], color="#e63946", linewidth=1.3, label="Camera traj")
        ax.scatter(cam_xy[0, 0], cam_xy[0, 1], color="#2a9d8f", s=22, zorder=5)
        ax.set_title(
            f"{sc} | Free={r['free_area_m2']:.2f} m² ({r['free_ratio_pct']:.1f}%)\nz_floor={r['z_floor']:+.2f}m",
            fontsize=10,
        )
        ax.set_xlabel("X (m)", fontsize=8)
        ax.set_ylabel("Y (m)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(
        "Replica 8 Scenes: 2D Occupancy Map (White=Free, Black=Occupied/Unseen) + Real Camera Trajectory (Red)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def plot_8scenes_camera_height(scene_results: Dict[str, Dict], out_png: str) -> None:
    """Vẽ độ cao camera so với mặt phẳng sàn khớp dọc quỹ đạo cho cả 8 scene Replica."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), dpi=130)
    for ax, sc in zip(axes.flat, ALL_8_SCENES):
        r = scene_results[sc]
        h_fit = r["cam_h_vs_plane"]
        cam_z = r["cam_xyzs"][:, 2]
        h_flat = cam_z - r["z_floor"]
        t = np.arange(len(h_fit))
        if r["floor_tilt_deg"] > 0.0:
            ax.plot(t, h_flat, color="#9aa0a6", linewidth=1.0, linestyle="--", alpha=0.8, label=f"Flat z_med (std={np.std(h_flat):.2f}m)")
        ax.plot(t, h_fit, color="#1d3557", linewidth=1.3, label=f"Plane fit (std={r['cam_height_std_m']:.2f}m)")
        ax.axhline(r["cam_height_mean_m"], color="#e63946", linewidth=0.9, linestyle=":")
        ax.set_title(
            f"{sc} | {r['floor_fit_branch']}\n"
            f"raw={r['floor_raw_tilt_deg']:.2f}°, final={r['floor_tilt_deg']:.2f}° | mean={r['cam_height_mean_m']:.2f}m",
            fontsize=9.5,
        )
        ax.set_xlabel("Sampled frame index", fontsize=8)
        ax.set_ylabel("Cam height above plane (m)", fontsize=8)
        ax.set_ylim(0.5, 2.8)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="lower right")
        ax.tick_params(labelsize=7.5)
    fig.suptitle(
        "Replica 8 Scenes: Camera Height Above Fitted Floor Plane Along Trajectory (RANSAC + OLS Refit)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png)
    plt.close(fig)


def run_ablation_room2_office1() -> Dict:
    """Đối chứng giả thuyết giảm stride + z_floor trên room2 và office1."""
    sys.path.insert(0, S03_DIR)
    from src.generate_episodes import generate_episodes_for_scene

    configs = [
        ("sparse_p2_old", 10, 8, 2, 3, "p2"),
        ("dense_p2_stride3", 3, 4, 1, 3, "p2"),
        ("dense_plane_fit", 3, 4, 1, 3, "plane_fit"),
    ]
    report = {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=130)

    for row_i, sc in enumerate(["room2", "office1"]):
        report[sc] = {}
        for col_i, (name, fs, ps, ft, ot, z_m) in enumerate(configs):
            pts, cam_xyzs, n_f = _load_rgbd_points(sc, frame_stride=fs, pixel_stride=ps)
            r = compute_occupancy_and_sdf(pts, cam_xyzs, floor_thresh=ft, obs_thresh=ot, z_floor_method=z_m)
            # Lưu tạm để đo độ dài 60 episodes thật
            save_scene_sdf_gt(sc, r, n_f, len(pts), fs, ps)
            ep_data = generate_episodes_for_scene(
                sc, num_episodes=60, min_geo=1.1 if z_m == "p2" else 2.0
            )
            geos = [e["shortest_path_m"] for e in ep_data["episodes"]]
            stats = {
                "frame_stride": fs,
                "pixel_stride": ps,
                "floor_thresh": ft,
                "z_floor_method": z_m,
                "z_floor_m": r["z_floor"],
                "num_points": int(len(pts)),
                "free_area_m2": r["free_area_m2"],
                "bbox_area_m2": r["bbox_area_m2"],
                "free_ratio_pct": r["free_ratio_pct"],
                "num_episodes": ep_data["num_episodes"],
                "geodesic_min_m": round(float(np.min(geos)), 2) if geos else 0.0,
                "geodesic_median_m": round(float(np.median(geos)), 2) if geos else 0.0,
                "geodesic_mean_m": round(float(np.mean(geos)), 2) if geos else 0.0,
                "geodesic_max_m": round(float(np.max(geos)), 2) if geos else 0.0,
                "obstructed_pct": ep_data["obstructed_ratio_pct"],
            }
            report[sc][name] = stats
            print(
                f"  [ABLATION] {sc:<8} | {name:<17} | z_floor={r['z_floor']:+.2f}m | "
                f"Free={r['free_area_m2']:5.2f}m² ({r['free_ratio_pct']:4.1f}%) | "
                f"Geo min/med/max={stats['geodesic_min_m']:.2f}/{stats['geodesic_median_m']:.2f}/{stats['geodesic_max_m']:.2f}m"
            )
            ax = axes[row_i, col_i]
            xmin, xmax, ymin, ymax = r["bounds"]
            ax.imshow((~r["occupied"]).astype(np.float32), origin="lower", cmap="gray",
                      extent=[xmin, xmax, ymin, ymax], aspect="equal")
            ax.plot(r["cam_xy"][:, 0], r["cam_xy"][:, 1], color="#e63946", linewidth=1.2)
            ax.set_title(
                f"{sc}: {name}\nFree={r['free_area_m2']:.2f}m² ({r['free_ratio_pct']:.1f}%), med={stats['geodesic_median_m']:.2f}m",
                fontsize=9,
            )

    os.makedirs(LOGS_DIR, exist_ok=True)
    fig.suptitle("Ablation: Stride Density & Floor Height Estimation on room2 & office1", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(LOGS_DIR, "room2_office1_ablation.png"))
    plt.close(fig)

    out_json = os.path.join(LOGS_DIR, "occupancy_stride_ablation.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 2D Occupancy + SDF GT from real Replica RGB-D depth")
    parser.add_argument("--frame_stride", type=int, default=3)
    parser.add_argument("--pixel_stride", type=int, default=4)
    parser.add_argument("--ablation", action="store_true", help="Chạy đối chứng stride trên room2 & office1")
    args = parser.parse_args()

    if args.ablation:
        print("=" * 92)
        print("  DOI CHUNG GIAM STRIDE & Z_FLOOR TREN room2 VA office1")
        print("=" * 92)
        run_ablation_room2_office1()

    print("\n" + "=" * 92)
    print(f"  XAY DUNG 2D OCCUPANCY + SDF GT THAT CHO 8 SCENE REPLICA (frame_stride={args.frame_stride}, pixel_stride={args.pixel_stride})")
    print("=" * 92)
    scene_results = {}
    floor_diag = {}
    for sc in ALL_8_SCENES:
        pts, cam_xyzs, n_f = _load_rgbd_points(sc, frame_stride=args.frame_stride, pixel_stride=args.pixel_stride)
        r = compute_occupancy_and_sdf(pts, cam_xyzs, floor_thresh=1, obs_thresh=3, z_floor_method="plane_fit")
        save_scene_sdf_gt(sc, r, n_f, len(pts), args.frame_stride, args.pixel_stride)
        scene_results[sc] = r
        floor_diag[sc] = {
            "floor_fit_branch": r["floor_fit_branch"],
            "floor_raw_tilt_deg": r["floor_raw_tilt_deg"],
            "floor_tilt_deg": r["floor_tilt_deg"],
            "ransac_total_cells": r["ransac_total_cells"],
            "ransac_inliers": r["ransac_inliers"],
            "ransac_inlier_ratio_pct": r["ransac_inlier_ratio_pct"],
            "ransac_rms_residual_m": r["ransac_rms_residual_m"],
            "z_floor_m": r["z_floor"],
            "floor_plane_abc": r["floor_plane_abc"],
            "cam_height_mean_m": r["cam_height_mean_m"],
            "cam_height_std_m": r["cam_height_std_m"],
            "cam_height_range_m": r["cam_height_range_m"],
            "raw_cam_z_std_m": r["raw_cam_z_std_m"],
            "raw_cam_z_range_m": r["raw_cam_z_range_m"],
            "free_area_m2": r["free_area_m2"],
            "free_ratio_pct": r["free_ratio_pct"],
        }
        print(
            f"[+] {sc:<8} | branch={r['floor_fit_branch']:<16} | "
            f"z_floor={r['z_floor']:+.2f}m (raw={r['floor_raw_tilt_deg']:.2f}deg -> final={r['floor_tilt_deg']:.2f}deg) | "
            f"cam_h={r['cam_height_mean_m']:.2f}+/-{r['cam_height_std_m']:.2f}m | "
            f"FreeArea={r['free_area_m2']:5.2f} m² ({r['free_ratio_pct']:4.1f}% bbox)"
        )

    out_png = os.path.join(LOGS_DIR, "replica_8scenes_occupancy_overlay.png")
    plot_8scenes_occupancy_overlay(scene_results, out_png)
    print(f"[+] Da luu anh overlay 8 scene: {out_png}")

    out_cam_png = os.path.join(LOGS_DIR, "replica_8scenes_camera_height.png")
    plot_8scenes_camera_height(scene_results, out_cam_png)
    print(f"[+] Da luu bieu do do cao camera 8 scene: {out_cam_png}")

    out_diag = os.path.join(LOGS_DIR, "floor_plane_diagnostics.json")
    with open(out_diag, "w", encoding="utf-8") as jf:
        json.dump(floor_diag, jf, indent=2)
    print(f"[+] Da luu log phan nhanh plane_fit/fallback: {out_diag}")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    sys.exit(main())
