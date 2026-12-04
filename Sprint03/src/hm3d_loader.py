# -*- coding: utf-8 -*-
"""
hm3d_loader.py
Tích hợp dữ liệu thực HM3D-Semantics v0.2 (mẫu công khai GitHub LFS: 00861-GLAQ4DNUx5U)
vào pipeline mô phỏng Sprint 03–04:
1. Giải mã file nhị phân GLB (glTF 2.0) thuần Python (không cần trimesh/open3d) và ánh xạ màu
   linear-RGB -> sRGB khớp với bảng 907 thực thể ngữ nghĩa trong *.semantic.txt.
2. Tách từng tầng đi được (f0, f1) của tòa nhà GLAQ4DNUx5U, đưa cao độ sàn về z = 0.0 m.
3. Cắt lát mặt cắt ngang (triangle-plane slicing) tại độ cao thân robot [0.08, 1.35] m để tạo:
   - Bản đồ 3DGS (.ply chuẩn Sprint03) lấy mẫu từ bề mặt mesh thực HM3D.
   - Trường khoảng cách có dấu 2D Ground-Truth (*_sdf.npz & *_gt.json) phục vụ CollisionGT.
"""

import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    label as cc_label,
)

_S03_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _S03_DIR not in sys.path:
    sys.path.insert(0, _S03_DIR)

from src.scene_generator import SEMANTIC_CLASSES, write_3dgs_ply


# Ánh xạ nhãn ngữ nghĩa chi tiết của HM3D-Semantics về 6 lớp điều hướng chuẩn
_FRAGILE_KEYWORDS = (
    "lamp", "light", "tv", "monitor", "screen", "device", "appliance", "microwave",
    "oven", "fridge", "refrigerator", "washing machine", "computer", "laptop",
    "speaker", "electronics", "glass", "mirror", "bottle", "vase", "ceramic",
    "picture", "art", "frame", "clock", "dish", "cup", "bowl", "plate", "trophy",
)
_SOFT_KEYWORDS = (
    "curtain", "drape", "blind", "plant", "flowerpot", "flower", "foliage",
    "towel", "clothes", "clothing", "pillow", "blanket", "bedding", "cushion",
)
_FLOOR_KEYWORDS = ("floor", "carpet", "stair", "step")
_RUG_KEYWORDS = ("rug", "mat", "doormat", "bathmat")
_WALL_KEYWORDS = (
    "wall", "door frame", "window frame", "pillar", "column", "beam",
    "ceiling", "shower wall", "railing", "banister",
)


def map_hm3d_label_to_nav_class(label_text: str) -> int:
    """Ánh xạ tên thực thể HM3D (907 nhãn) sang 6 lớp điều hướng (0..5)."""
    lbl = label_text.strip().lower()
    if lbl in ("ceiling",):
        return 2
    if any(k in lbl for k in _RUG_KEYWORDS):
        return 1
    if any(k in lbl for k in _FLOOR_KEYWORDS) and "lamp" not in lbl and "mat" not in lbl:
        return 0
    if any(k in lbl for k in _WALL_KEYWORDS):
        return 2
    if any(k in lbl for k in _FRAGILE_KEYWORDS):
        return 5
    if any(k in lbl for k in _SOFT_KEYWORDS):
        return 4
    return 3


def load_hm3d_semantic_table(txt_path: str) -> Dict[int, Tuple[int, str, int, int]]:
    """
    Đọc file *.semantic.txt.
    Trả về dict: rgb_hex_int -> (instance_id, category_name, region_id, nav_class_id).
    """
    sem_table: Dict[int, Tuple[int, str, int, int]] = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            sid = int(parts[0])
            hex_int = int(parts[1].strip(), 16)
            cat_name = parts[2].strip().strip('"')
            reg_id = int(parts[3])
            nav_cls = map_hm3d_label_to_nav_class(cat_name)
            sem_table[hex_int] = (sid, cat_name, reg_id, nav_cls)
    return sem_table


def _read_glb_accessor(gltf: Dict, bin_buf: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    comp_map = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt = np.dtype("<" + comp_map[acc["componentType"]])
    n_comp = type_cnt[acc["type"]]
    cnt = acc["count"]
    stride = bv.get("byteStride", dt.itemsize * n_comp)

    if stride == dt.itemsize * n_comp:
        arr = np.frombuffer(bin_buf, dtype=dt, count=cnt * n_comp, offset=offset).reshape(cnt, n_comp)
    else:
        raw = np.frombuffer(bin_buf, dtype="u1", count=cnt * stride, offset=offset).reshape(cnt, stride)
        arr = np.frombuffer(raw[:, :dt.itemsize * n_comp].tobytes(), dtype=dt).reshape(cnt, n_comp)

    if acc.get("normalized") and acc["componentType"] in (5121, 5123):
        denom = 255.0 if acc["componentType"] == 5121 else 65535.0
        arr = arr.astype(np.float32) / denom
    return arr


def load_hm3d_semantic_glb(glb_path: str, txt_path: str) -> Dict:
    """
    Đọc mesh hình học và nhãn ngữ nghĩa thực từ cặp file HM3D *.semantic.glb + *.semantic.txt.
    Trả về vertices (V, 3), faces (F, 3), vertex_nav_class (V,), vertex_cat_idx (V,), cat_names (list).
    """
    sem_table = load_hm3d_semantic_table(txt_path)

    with open(glb_path, "rb") as f:
        magic, _, _ = struct.unpack("<3I", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"File không đúng định dạng glTF binary (.glb): {glb_path}")
        c0_len, _ = struct.unpack("<2I", f.read(8))
        gltf = json.loads(f.read(c0_len).decode("utf-8"))
        c1_len, _ = struct.unpack("<2I", f.read(8))
        bin_buf = f.read(c1_len)

    pos_parts, col_parts, face_parts = [], [], []
    v_offset = 0
    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            pos = _read_glb_accessor(gltf, bin_buf, prim["attributes"]["POSITION"]).astype(np.float32)
            col = _read_glb_accessor(gltf, bin_buf, prim["attributes"]["COLOR_0"])[:, :3].astype(np.float32)
            idx = _read_glb_accessor(gltf, bin_buf, prim["indices"]).reshape(-1, 3).astype(np.int32)
            pos_parts.append(pos)
            col_parts.append(col)
            face_parts.append(idx + v_offset)
            v_offset += len(pos)

    verts = np.concatenate(pos_parts, axis=0)
    cols_lin = np.concatenate(col_parts, axis=0)
    faces = np.concatenate(face_parts, axis=0)

    # Chuyển đổi linear-RGB của glTF 2.0 sang sRGB 8-bit để khớp bảng hex HM3D
    srgb = np.where(
        cols_lin <= 0.0031308,
        12.92 * cols_lin,
        1.055 * np.power(np.clip(cols_lin, 0.0, 1.0), 1.0 / 2.4) - 0.055,
    )
    rgb_u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    hex_codes = (
        rgb_u8[:, 0].astype(np.int32) * 65536
        + rgb_u8[:, 1].astype(np.int32) * 256
        + rgb_u8[:, 2].astype(np.int32)
    )

    cat_names = ["unknown"]
    cat_to_idx = {"unknown": 0}
    code_lookup: Dict[int, Tuple[int, int]] = {}
    for hx, (_, cat_name, _, nav_cls) in sem_table.items():
        if cat_name not in cat_to_idx:
            cat_to_idx[cat_name] = len(cat_names)
            cat_names.append(cat_name)
        code_lookup[hx] = (nav_cls, cat_to_idx[cat_name])

    uniq_codes, inv = np.unique(hex_codes, return_inverse=True)
    uniq_nav = np.full(len(uniq_codes), 3, dtype=np.int32)
    uniq_cat = np.zeros(len(uniq_codes), dtype=np.int32)
    for i, c in enumerate(uniq_codes):
        info = code_lookup.get(int(c))
        if info is not None:
            uniq_nav[i], uniq_cat[i] = info

    vert_nav = uniq_nav[inv]
    vert_cat = uniq_cat[inv]
    return {
        "vertices": verts,
        "faces": faces,
        "vert_nav": vert_nav,
        "vert_cat": vert_cat,
        "cat_names": cat_names,
        "num_annotations": len(sem_table),
    }


def _slice_triangles_at_heights(
    tri_verts: np.ndarray,
    z_heights: List[float],
    sample_step_m: float = 0.018,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cắt các tam giác bằng các mặt phẳng ngang z = z_cut để thu được điểm biên XY liên tục
    (tránh lỗ hổng với tường/cột cao chỉ có đỉnh ở sàn và trần).
    Trả về: (xy_points (M, 2), tri_indices (M,))
    """
    v0 = tri_verts[:, 0, :]
    v1 = tri_verts[:, 1, :]
    v2 = tri_verts[:, 2, :]
    tri_zmin = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    tri_zmax = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    out_xy: List[np.ndarray] = []
    out_tid: List[np.ndarray] = []

    edges = ((0, 1), (1, 2), (2, 0))
    for zc in z_heights:
        mask = (tri_zmin <= zc) & (tri_zmax >= zc)
        tids = np.nonzero(mask)[0]
        if len(tids) == 0:
            continue
        tv = tri_verts[tids]  # (K, 3, 3)

        # Tìm giao điểm trên từng cạnh của tam giác cắt qua mặt phẳng zc
        p_a = np.empty((len(tids), 2), dtype=np.float32)
        p_b = np.empty((len(tids), 2), dtype=np.float32)
        hit_cnt = np.zeros(len(tids), dtype=np.int32)

        for i0, i1 in edges:
            za = tv[:, i0, 2]
            zb = tv[:, i1, 2]
            cross = ((za <= zc) & (zb >= zc) | (za >= zc) & (zb <= zc)) & (np.abs(zb - za) > 1e-6)
            if not np.any(cross):
                continue
            c_idx = np.nonzero(cross)[0]
            t = (zc - za[c_idx]) / (zb[c_idx] - za[c_idx])
            xy = tv[c_idx, i0, :2] + t[:, None] * (tv[c_idx, i1, :2] - tv[c_idx, i0, :2])
            for local_j, k in enumerate(c_idx):
                if hit_cnt[k] == 0:
                    p_a[k] = xy[local_j]
                    hit_cnt[k] = 1
                elif hit_cnt[k] == 1:
                    p_b[k] = xy[local_j]
                    hit_cnt[k] = 2

        valid = hit_cnt >= 2
        if not np.any(valid):
            continue
        pa = p_a[valid]
        pb = p_b[valid]
        vtids = tids[valid]
        seg_len = np.linalg.norm(pb - pa, axis=-1)

        # Gộp nhanh theo số lượng bước cắt
        n_steps = np.clip(np.ceil(seg_len / sample_step_m).astype(np.int32), 2, 48)
        max_s = int(n_steps.max())
        alphas = np.linspace(0.0, 1.0, max_s, dtype=np.float32)
        for s_cnt in np.unique(n_steps):
            sel = n_steps == s_cnt
            sub_a = pa[sel]
            sub_b = pb[sel]
            sub_t = vtids[sel]
            a_grid = np.linspace(0.0, 1.0, int(s_cnt), dtype=np.float32)[None, :, None]
            pts = (1.0 - a_grid) * sub_a[:, None, :] + a_grid * sub_b[:, None, :]
            out_xy.append(pts.reshape(-1, 2))
            out_tid.append(np.repeat(sub_t, int(s_cnt)))

    if not out_xy:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.concatenate(out_xy, axis=0), np.concatenate(out_tid, axis=0)


def build_hm3d_floor_assets(
    mesh_data: Dict,
    scene_name: str,
    z_floor: float,
    z_band: Tuple[float, float],
    models_dir: str,
    meshes_dir: str,
    results_dir: Optional[str] = None,
    resolution: float = 0.025,
    n_gaussians: int = 55000,
    seed: int = 700,
) -> Dict:
    """
    Trích xuất một tầng của mesh HM3D thực, tạo:
    - {scene_name}.ply (3DGS surface-sampled kèm sem_class thật)
    - {scene_name}_sdf.npz (trường khoảng cách có dấu 2D GT từ mesh thực)
    - {scene_name}_gt.json (metadata chuẩn Sprint 03/04)
    """
    rng = np.random.default_rng(seed)
    verts_all = mesh_data["vertices"].copy()
    # Đưa mặt sàn của tầng về z = 0.0
    verts_all[:, 2] -= float(z_floor)
    faces_all = mesh_data["faces"]
    vert_nav = mesh_data["vert_nav"]
    vert_cat = mesh_data["vert_cat"]
    cat_names = mesh_data["cat_names"]

    # Lọc tam giác nằm trong khoảng cao độ của tầng hiện tại
    tri_v = verts_all[faces_all]  # (F, 3, 3)
    tri_z_min = tri_v[:, :, 2].min(axis=1)
    tri_z_max = tri_v[:, :, 2].max(axis=1)
    in_floor_band = (tri_z_max >= z_band[0]) & (tri_z_min <= z_band[1])

    faces = faces_all[in_floor_band]
    tri_v = tri_v[in_floor_band]
    # Lấy nhãn đại diện cho mỗi tam giác theo đỉnh đầu tiên
    tri_nav = vert_nav[faces[:, 0]]
    tri_cat = vert_cat[faces[:, 0]]
    tri_zmean = tri_v[:, :, 2].mean(axis=1)

    # 1. Xác định mặt bằng sàn đi được (nav_class in {0, 1}, z quanh 0.0)
    floor_tri_mask = np.isin(tri_nav, [0, 1]) & (tri_zmean >= -0.22) & (tri_zmean <= 0.22)
    floor_verts = tri_v[floor_tri_mask].reshape(-1, 3)
    if len(floor_verts) < 100:
        raise RuntimeError(f"Không đủ đỉnh sàn cho tầng {scene_name} (z_floor={z_floor})")

    xmin = float(np.floor((floor_verts[:, 0].min() - 0.35) * 10.0) / 10.0)
    xmax = float(np.ceil((floor_verts[:, 0].max() + 0.35) * 10.0) / 10.0)
    ymin = float(np.floor((floor_verts[:, 1].min() - 0.35) * 10.0) / 10.0)
    ymax = float(np.ceil((floor_verts[:, 1].max() + 0.35) * 10.0) / 10.0)

    width = int(np.ceil((xmax - xmin) / resolution))
    height = int(np.ceil((ymax - ymin) / resolution))

    def to_grid_idx(xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ix = np.floor((xy[:, 0] - xmin) / resolution).astype(np.int32)
        iy = np.floor((xy[:, 1] - ymin) / resolution).astype(np.int32)
        ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        return ix[ok], iy[ok], ok

    # Rải điểm dày đặc theo tỷ lệ diện tích tam giác sàn để phủ kín 100% lưới sàn (0.025m)
    ftv = tri_v[floor_tri_mask]
    e1 = ftv[:, 1, :2] - ftv[:, 0, :2]
    e2 = ftv[:, 2, :2] - ftv[:, 0, :2]
    f_areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    f_areas = np.clip(f_areas, 1e-8, None)
    n_floor_samples = max(400000, int(f_areas.sum() * 4500))
    f_idx = rng.choice(len(ftv), size=n_floor_samples, replace=True, p=f_areas / f_areas.sum())
    u = rng.random(n_floor_samples, dtype=np.float32)
    v = rng.random(n_floor_samples, dtype=np.float32)
    fold = (u + v) > 1.0
    u[fold] = 1.0 - u[fold]
    v[fold] = 1.0 - v[fold]
    w = 1.0 - u - v
    sampled_floor_xy = (
        w[:, None] * ftv[f_idx, 0, :2]
        + u[:, None] * ftv[f_idx, 1, :2]
        + v[:, None] * ftv[f_idx, 2, :2]
    )
    floor_xy = np.concatenate([floor_verts[:, :2], sampled_floor_xy], axis=0)

    floor_mask = np.zeros((height, width), dtype=bool)
    fix, fiy, _ = to_grid_idx(floor_xy)
    floor_mask[fiy, fix] = True
    # Lấp lỗ nhỏ và giữ thành phần liên thông lớn nhất của mặt sàn
    floor_mask = binary_closing(floor_mask, iterations=2)
    floor_mask = binary_fill_holes(floor_mask)
    lbl, n_cc = cc_label(floor_mask)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        main_cc = int(np.argmax(counts))
        floor_mask = lbl == main_cc

    # 2. Cắt mặt phẳng ngang tại thân robot [0.10..1.25 m] để tìm vật cản (bỏ qua sàn/thảm/trần)
    # Trần nhà có nhãn "ceiling" hoặc cao > 1.8m mà không chạm cắt [0.10..1.25]
    is_ceiling = np.array([cat_names[c].lower() == "ceiling" for c in tri_cat], dtype=bool)
    obs_tri_mask = (~np.isin(tri_nav, [0, 1])) & (~is_ceiling)
    obs_tv = tri_v[obs_tri_mask]
    obs_tri_nav = tri_nav[obs_tri_mask]
    obs_tri_cat = tri_cat[obs_tri_mask]

    slice_xy, slice_tid = _slice_triangles_at_heights(
        obs_tv, z_heights=[0.12, 0.30, 0.55, 0.85, 1.15], sample_step_m=0.015
    )

    occ_mask = np.zeros((height, width), dtype=bool)
    cell_class = np.full((height, width), 2, dtype=np.int32)
    cell_cat = np.zeros((height, width), dtype=np.int32)

    if len(slice_xy) > 0:
        oix, oiy, ook = to_grid_idx(slice_xy)
        occ_mask[oiy, oix] = True
        cell_class[oiy, oix] = obs_tri_nav[slice_tid[ook]]
        cell_cat[oiy, oix] = obs_tri_cat[slice_tid[ook]]

    # Vùng ngoài mặt sàn cũng coi là không đi được (tường bao / vực cầu thang)
    blocked_mask = occ_mask | (~floor_mask)
    # Coi các ô sát rìa ngoài sàn chưa có nhãn là wall (class 2)
    wall_cat_id = cat_names.index("wall") if "wall" in cat_names else 0
    unlabeled_block = blocked_mask & (~occ_mask)
    cell_class[unlabeled_block] = 2
    cell_cat[unlabeled_block] = wall_cat_id

    # Tính Trường khoảng cách có dấu 2D (SDF) bằng distance_transform_edt
    dist_free, idx_to_obs = distance_transform_edt(~blocked_mask, return_indices=True)
    dist_inside = distance_transform_edt(blocked_mask)
    sdf_m = ((dist_free - dist_inside) * resolution).astype(np.float32)

    nearest_class = cell_class[idx_to_obs[0], idx_to_obs[1]].astype(np.int32)
    nearest_cat_idx = cell_cat[idx_to_obs[0], idx_to_obs[1]].astype(np.int32)

    # 3. Lấy mẫu bề mặt 3DGS (.ply) theo diện tích tam giác trên dữ liệu mesh HM3D thực
    keep_tri = (tri_v[:, :, 2].min(axis=1) <= 2.30) & (tri_v[:, :, 2].max(axis=1) >= -0.15)
    sample_tv = tri_v[keep_tri]
    sample_nav = tri_nav[keep_tri]
    # Lọc bớt các tam giác nằm quá xa ngoài bounds sàn của tầng
    tc = sample_tv.mean(axis=1)
    in_xy = (tc[:, 0] >= xmin) & (tc[:, 0] <= xmax) & (tc[:, 1] >= ymin) & (tc[:, 1] <= ymax)
    sample_tv = sample_tv[in_xy]
    sample_nav = sample_nav[in_xy]

    areas = 0.5 * np.linalg.norm(
        np.cross(sample_tv[:, 1] - sample_tv[:, 0], sample_tv[:, 2] - sample_tv[:, 0]), axis=-1
    )
    areas = np.clip(areas, 1e-8, None)
    probs = areas / areas.sum()

    chosen = rng.choice(len(sample_tv), size=n_gaussians, replace=True, p=probs)
    u = rng.random(n_gaussians)
    v = rng.random(n_gaussians)
    fold = (u + v) > 1.0
    u[fold] = 1.0 - u[fold]
    v[fold] = 1.0 - v[fold]
    w = 1.0 - u - v

    chosen_tv = sample_tv[chosen]
    pts = (w[:, None] * chosen_tv[:, 0] + u[:, None] * chosen_tv[:, 1] + v[:, None] * chosen_tv[:, 2]).astype(np.float32)
    sem_cls = sample_nav[chosen].astype(np.int32)

    # Đảm bảo thêm đủ điểm lát cắt ở [0.10, 1.25] để Gaussian Map phản ánh đủ tường & vật cản
    if len(slice_xy) > 0:
        n_wall_extra = min(8000, len(slice_xy))
        sel_ex = rng.choice(len(slice_xy), size=n_wall_extra, replace=False)
        ex_pts = np.column_stack([
            slice_xy[sel_ex],
            rng.uniform(0.15, 1.15, size=n_wall_extra).astype(np.float32),
        ]).astype(np.float32)
        ex_cls = obs_tri_nav[slice_tid[sel_ex]].astype(np.int32)
        pts = np.concatenate([pts, ex_pts], axis=0)
        sem_cls = np.concatenate([sem_cls, ex_cls], axis=0)

    total_n = len(pts)
    cols = np.zeros((total_n, 3), dtype=np.float32)
    for cid, meta in SEMANTIC_CLASSES.items():
        m = sem_cls == cid
        if np.any(m):
            c_lo, c_hi = meta["color_range"]
            cols[m] = rng.uniform(c_lo, c_hi, size=(int(m.sum()), 3)).astype(np.float32)

    scales = rng.uniform(0.015, 0.032, size=(total_n, 3)).astype(np.float32)
    rots = np.zeros((total_n, 4), dtype=np.float32)
    rots[:, 0] = 1.0
    opacities = rng.uniform(0.85, 0.98, size=total_n).astype(np.float32)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(meshes_dir, exist_ok=True)
    ply_path = os.path.join(models_dir, f"{scene_name}.ply")
    write_3dgs_ply(ply_path, pts, scales, rots, cols, opacities, sem_cls)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
        shutil.copy2(ply_path, os.path.join(results_dir, f"{scene_name}.ply"))

    sdf_name = f"{scene_name}_sdf.npz"
    sdf_path = os.path.join(meshes_dir, sdf_name)
    np.savez_compressed(
        sdf_path,
        sdf_m=sdf_m,
        nearest_class=nearest_class,
        nearest_cat_idx=nearest_cat_idx,
        cat_names=np.array(cat_names, dtype=object),
        origin_xy=np.array([xmin, ymin], dtype=np.float32),
        resolution=np.float32(resolution),
    )

    gt_json = {
        "scene_name": scene_name,
        "dataset": "HM3D-Semantics-v0.2-example",
        "source_glb": "data/HM3D_example/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.glb",
        "gt_mode": "sdf_grid",
        "sdf_npz": sdf_name,
        "bounds": [xmin, xmax, ymin, ymax],
        "z_floor_world_m": round(float(z_floor), 4),
        "resolution_m": resolution,
        "grid_shape": [height, width],
        "n_gaussians": int(total_n),
        "walkable_area_m2": round(float((sdf_m > 0.25).sum() * resolution * resolution), 2),
        "reconstruction_note": "Surface-sampled 3DGS + real mesh SDF from HM3D GLAQ4DNUx5U",
    }
    gt_json_path = os.path.join(meshes_dir, f"{scene_name}_gt.json")
    with open(gt_json_path, "w", encoding="utf-8") as jf:
        json.dump(gt_json, jf, indent=2)

    return gt_json


def integrate_hm3d_example_scenes(hm3d_root: Optional[str] = None) -> List[Dict]:
    """Tích hợp 2 tầng thực của HM3D 00861-GLAQ4DNUx5U vào Sprint03/models & meshes_gt."""
    s03_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    root_dir = os.path.abspath(os.path.join(s03_dir, ".."))
    hm3d_dir = hm3d_root or os.path.join(root_dir, "data", "HM3D_example", "00861-GLAQ4DNUx5U")

    glb_path = os.path.join(hm3d_dir, "GLAQ4DNUx5U.semantic.glb")
    txt_path = os.path.join(hm3d_dir, "GLAQ4DNUx5U.semantic.txt")
    if not os.path.isfile(glb_path) or not os.path.isfile(txt_path):
        raise FileNotFoundError(f"Thiếu dữ liệu HM3D semantic tại: {hm3d_dir}")

    print("=" * 78)
    print("  TICH HOP HM3D-SEMANTICS THUC (00861-GLAQ4DNUx5U) VAO SPRINT 03–04")
    print("=" * 78)
    mesh_data = load_hm3d_semantic_glb(glb_path, txt_path)
    print(
        f"[+] Loaded GLAQ4DNUx5U: {len(mesh_data['vertices']):,} verts | "
        f"{len(mesh_data['faces']):,} tris | {mesh_data['num_annotations']} semantic instances"
    )

    models_dir = os.path.join(s03_dir, "models")
    meshes_dir = os.path.join(s03_dir, "meshes_gt")
    results_dir = os.path.join(root_dir, "results")

    floors = [
        ("hm3d_GLAQ4DNUx5U_f0", -1.610, (-0.30, 2.35), 700),
        ("hm3d_GLAQ4DNUx5U_f1", 1.164, (-0.30, 2.50), 701),
    ]
    summaries = []
    for name, z_fl, z_b, sd in floors:
        info = build_hm3d_floor_assets(
            mesh_data,
            scene_name=name,
            z_floor=z_fl,
            z_band=z_b,
            models_dir=models_dir,
            meshes_dir=meshes_dir,
            results_dir=results_dir,
            seed=sd,
        )
        summaries.append(info)
        print(
            f"[+] {name:<20} | {info['n_gaussians']:,} Gaussians | "
            f"Walkable (r>0.25m): {info['walkable_area_m2']:.2f} m2 | Bounds={info['bounds']}"
        )
    print("=" * 78)
    return summaries


def generate_hm3d_episodes(
    scene_names: Tuple[str, ...] = ("hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"),
    num_per_scene: int = 50,
    min_dist: float = 2.0,
    safe_margin: float = 0.08,
    seed: int = 2026,
) -> Dict:
    """Sinh tập benchmark episodes cho các tầng HM3D thực, bảo đảm thông đường trong cùng vùng liên thông."""
    import math
    from collections import deque
    from src.collision_gt import CollisionGT

    s03_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    episodes_dir = os.path.join(s03_dir, "episodes")
    os.makedirs(episodes_dir, exist_ok=True)

    summary = {}
    for s_idx, scene_name in enumerate(scene_names):
        col_gt = CollisionGT(scene_name, robot_radius=0.25)
        sdf = col_gt._sdf_grid
        res = col_gt._sdf_res
        ox, oy = float(col_gt._sdf_origin[0]), float(col_gt._sdf_origin[1])

        # Chỉ chọn các ô an toàn (clearance >= safe_margin) thuộc thành phần liên thông lớn nhất
        walkable = sdf >= (0.25 + safe_margin)
        lbl, n_cc = cc_label(walkable)
        if n_cc == 0:
            raise RuntimeError(f"Scene {scene_name} không có vùng đi được đủ rộng.")
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        main_cc = int(np.argmax(counts))
        valid_iy, valid_ix = np.nonzero(lbl == main_cc)

        rng = np.random.default_rng(seed + s_idx * 37)
        episodes = []
        attempts = 0
        max_attempts = num_per_scene * 300

        while len(episodes) < num_per_scene and attempts < max_attempts:
            attempts += 1
            i0 = int(rng.integers(0, len(valid_ix)))
            i1 = int(rng.integers(0, len(valid_ix)))
            sx = ox + (float(valid_ix[i0]) + 0.5) * res
            sy = oy + (float(valid_iy[i0]) + 0.5) * res
            gx = ox + (float(valid_ix[i1]) + 0.5) * res
            gy = oy + (float(valid_iy[i1]) + 0.5) * res

            dist = math.hypot(gx - sx, gy - sy)
            if dist < min_dist or dist > 9.5:
                continue

            s_col, s_clear, _, _ = col_gt.query_clearance(sx, sy)
            g_col, g_clear, _, _ = col_gt.query_clearance(gx, gy)
            if s_col or g_col or s_clear < safe_margin or g_clear < safe_margin:
                continue

            has_obs = col_gt.check_segment_collision((sx, sy), (gx, gy), radius=0.18, num_samples=60)
            if not has_obs and rng.random() < 0.75 and attempts < max_attempts * 0.8:
                continue

            stheta = float(rng.uniform(-math.pi, math.pi))
            episodes.append({
                "episode_id": f"{scene_name}_ep_{len(episodes):03d}",
                "scene_name": scene_name,
                "start": [round(sx, 4), round(sy, 4), round(stheta, 4)],
                "goal": [round(gx, 4), round(gy, 4)],
                "euclidean_dist_m": round(dist, 4),
                "start_clearance_m": round(float(s_clear), 4),
                "goal_clearance_m": round(float(g_clear), 4),
                "requires_obstacle_avoidance": bool(has_obs),
                "max_steps": 500,
                "goal_tolerance_m": 0.25,
            })

        n_obs = sum(1 for e in episodes if e["requires_obstacle_avoidance"])
        out_obj = {
            "scene_name": scene_name,
            "num_episodes": len(episodes),
            "obstructed_ratio_pct": round(100.0 * n_obs / max(1, len(episodes)), 1),
            "avg_euclidean_dist_m": round(float(np.mean([e["euclidean_dist_m"] for e in episodes])), 3),
            "episodes": episodes,
        }
        out_path = os.path.join(episodes_dir, f"{scene_name}_episodes.json")
        with open(out_path, "w", encoding="utf-8") as ef:
            json.dump(out_obj, ef, indent=2)
        summary[scene_name] = {
            "num_episodes": len(episodes),
            "avg_dist_m": out_obj["avg_euclidean_dist_m"],
            "obstructed_pct": out_obj["obstructed_ratio_pct"],
        }
        print(
            f"[+] Episodes {scene_name:<20} | {len(episodes)} eps | "
            f"Dist TB: {out_obj['avg_euclidean_dist_m']:.2f}m | Vat can: {out_obj['obstructed_ratio_pct']}%"
        )
    return summary


if __name__ == "__main__":
    integrate_hm3d_example_scenes()
    generate_hm3d_episodes()
