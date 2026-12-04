# -*- coding: utf-8 -*-
"""
build_replica_gt.py
Task 3 & Plan B (Sprint S03): Xây dựng bản đồ 2D Occupancy + Signed Distance Field (SDF GT)
trực tiếp từ dữ liệu ảnh RGB-D depth và camera poses thật của 8 scene Replica tại data/Replica/.
Thay thế hoàn toàn bản đồ hộp giả lập synthetic trước đây bằng hình học thật trích từ RGB-D depth.
"""

import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
DATA_ROOT = os.path.join(ROOT_DIR, "data", "Replica")
MESHES_GT_DIR = os.path.join(S03_DIR, "meshes_gt")

ALL_8_SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]


def build_sdf_gt_for_replica_scene(
    scene_name: str,
    data_root: str = DATA_ROOT,
    out_dir: str = MESHES_GT_DIR,
    resolution: float = 0.05,
    frame_stride: int = 10,
    pixel_stride: int = 8,
) -> dict:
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
    cam_xys = []
    for fid in frame_ids:
        c2w = np.loadtxt(os.path.join(pose_dir, f"{fid}.txt"), dtype=np.float32)
        if not np.all(np.isfinite(c2w)):
            continue
        cam_xys.append(c2w[:2, 3])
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

    pts = np.concatenate(pts_all, axis=0)
    cam_xys = np.asarray(cam_xys, dtype=np.float32)

    # Ước lượng mặt sàn z_floor từ phân vị thấp 2% của đám mây điểm RGB-D thật
    z_floor = float(np.percentile(pts[:, 2], 2))
    z_rel = pts[:, 2] - z_floor

    # Giới hạn không gian 2D (thêm lề 0.15m)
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

    # Đếm mật độ điểm sàn (z_rel <= 0.12m) và điểm vật cản thân robot (0.15m <= z_rel <= 1.35m)
    floor_mask = (z_rel >= -0.05) & (z_rel <= 0.12)
    obs_mask = (z_rel >= 0.15) & (z_rel <= 1.35)
    wall_mask = (z_rel > 1.35) & (z_rel <= 2.20)

    floor_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)
    obs_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)
    wall_cnt = np.zeros((h_grid, w_grid), dtype=np.int32)

    fx_i, fy_i = to_ij(pts[floor_mask, :2])
    np.add.at(floor_cnt, (fy_i, fx_i), 1)
    ox_i, oy_i = to_ij(pts[obs_mask, :2])
    np.add.at(obs_cnt, (oy_i, ox_i), 1)
    wx_i, wy_i = to_ij(pts[wall_mask, :2])
    np.add.at(wall_cnt, (wy_i, wx_i), 1)

    # Vùng đã quan sát là sàn hoặc nằm dọc quỹ đạo camera thật (r = 0.25m quanh camera)
    seen_floor = floor_cnt >= 2
    cx_i, cy_i = to_ij(cam_xys)
    cam_grid = np.zeros((h_grid, w_grid), dtype=bool)
    cam_grid[cy_i, cx_i] = True
    cam_free = binary_dilation(cam_grid, iterations=max(1, int(round(0.20 / resolution))))

    # Vật cản thật: ô có >= 3 điểm trong lát cắt thân robot [0.15, 1.35]m
    raw_obs = obs_cnt >= 3
    # Loại nhiễu đơn lẻ và làm mượt biên vật cản
    obs_clean = binary_opening(raw_obs, iterations=1)
    obs_clean = binary_closing(obs_clean, iterations=1)

    # Vùng không quan sát thấy sàn lẫn quỹ đạo camera coi là ngoài phòng / tường bao
    interior = binary_closing(seen_floor | cam_free | obs_clean, iterations=3)
    occupied = obs_clean | (~interior)
    # Bảo đảm quỹ đạo camera đi qua không bị đánh nhầm là vật cản nếu mật độ vật cản thấp
    occupied[cam_grid & (obs_cnt < 10)] = False

    # Tính Signed Distance Field (SDF 2D chính xác theo mét)
    dist_free = distance_transform_edt(~occupied) * resolution
    dist_occ = distance_transform_edt(occupied) * resolution
    sdf_m = (dist_free - dist_occ).astype(np.float32)

    # Gán lớp vật cản gần nhất cho từng ô: 2 = wall (tường bao / có điểm cao > 1.35m), 3 = furniture
    nearest_class = np.zeros((h_grid, w_grid), dtype=np.int32)
    is_wall_cell = (~interior) | (occupied & (wall_cnt >= 3))
    is_furn_cell = occupied & (~is_wall_cell)
    nearest_class[is_wall_cell] = 2
    nearest_class[is_furn_cell] = 3
    # Với ô trống, lan truyền lớp của ô vật cản gần nhất
    _, nearest_idx = distance_transform_edt(~occupied, return_indices=True)
    nearest_class = nearest_class[nearest_idx[0], nearest_idx[1]].astype(np.int32)
    nearest_cat_idx = np.where(nearest_class == 2, 0, 1).astype(np.int32)
    cat_names = np.array(["wall_structure", "furniture_obstacle"])

    os.makedirs(out_dir, exist_ok=True)
    sdf_fn = f"{scene_name}_sdf.npz"
    sdf_path = os.path.join(out_dir, sdf_fn)
    np.savez_compressed(
        sdf_path,
        sdf_m=sdf_m,
        occupied=occupied.astype(np.uint8),
        nearest_class=nearest_class,
        nearest_cat_idx=nearest_cat_idx,
        cat_names=cat_names,
        origin_xy=np.array([xmin, ymin], dtype=np.float32),
        resolution=np.float32(resolution),
    )

    free_area_m2 = float(np.sum(~occupied) * (resolution ** 2))
    meta = {
        "scene_name": scene_name,
        "gt_mode": "sdf_grid",
        "source": f"replica_rgbd_depth_fusion (data/Replica/{scene_name}, stride={frame_stride})",
        "bounds": [round(xmin, 4), round(xmax, 4), round(ymin, 4), round(ymax, 4)],
        "z_floor": round(z_floor, 4),
        "resolution_m": resolution,
        "grid_shape": [h_grid, w_grid],
        "free_area_m2": round(free_area_m2, 2),
        "num_depth_frames_used": len(frame_ids),
        "num_points_fused": int(len(pts)),
        "sdf_npz": sdf_fn,
    }
    gt_json_path = os.path.join(out_dir, f"{scene_name}_gt.json")
    with open(gt_json_path, "w", encoding="utf-8") as jf:
        json.dump(meta, jf, indent=2)

    # Xóa file *_mesh.ply synthetic cũ nếu còn sót
    old_syn_mesh = os.path.join(out_dir, f"{scene_name}_mesh.ply")
    if os.path.isfile(old_syn_mesh):
        os.remove(old_syn_mesh)

    print(
        f"[+] {scene_name:<8} | Grid={h_grid}x{w_grid} ({resolution}m) | "
        f"z_floor={z_floor:+.2f}m | FreeArea={free_area_m2:5.2f} m^2 | "
        f"Points={len(pts):,}"
    )
    return meta


def main() -> int:
    print("=" * 82)
    print("  XAY DUNG 2D OCCUPANCY + SDF GT THAT TU RGB-D DEPTH CHO 8 SCENE REPLICA (PLAN B)")
    print("=" * 82)
    for sc in ALL_8_SCENES:
        build_sdf_gt_for_replica_scene(sc)
    print("=" * 82)
    print("[V] Hoan tat xay dung 8 ban do SDF GT that tu RGB-D depth Replica!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
