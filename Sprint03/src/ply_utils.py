# -*- coding: utf-8 -*-
"""
ply_utils.py
Tiện ích dùng chung cho Sprint 03 (tách từ module cũ để hm3d_loader.py không phụ thuộc file synthetic):
- SEMANTIC_CLASSES: bảng 6 lớp điều hướng khớp docs/taxonomy.yaml (0..5) kèm dải màu trực quan
- write_3dgs_ply: xuất file nhị phân PLY (18 thuộc tính gồm sem_class, dùng cho bề mặt mesh lấy mẫu HM3D)
"""

import os
import numpy as np

SEMANTIC_CLASSES = {
    0: {"name": "floor", "traversable": True, "risk": 0.0, "color_range": ((0.72, 0.72, 0.70), (0.86, 0.86, 0.84))},
    1: {"name": "rug", "traversable": True, "risk": 0.15, "color_range": ((0.55, 0.45, 0.35), (0.72, 0.62, 0.50))},
    2: {"name": "wall", "traversable": False, "risk": 1.0, "color_range": ((0.80, 0.80, 0.78), (0.94, 0.94, 0.92))},
    3: {"name": "furniture", "traversable": False, "risk": 0.85, "color_range": ((0.35, 0.25, 0.18), (0.62, 0.48, 0.36))},
    4: {"name": "curtain_plant", "traversable": False, "risk": 0.55, "color_range": ((0.18, 0.42, 0.20), (0.35, 0.65, 0.36))},
    5: {"name": "fragile_electronic", "traversable": False, "risk": 1.5, "color_range": ((0.15, 0.20, 0.45), (0.35, 0.45, 0.78))},
}


def write_3dgs_ply(
    filename: str,
    means: np.ndarray,
    scales: np.ndarray,
    rots: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    sem_labels: np.ndarray,
) -> None:
    """
    Ghi file PLY nhị phân (18 thuộc tính: xyz, normal, f_dc_0..2, opacity_logit, log_scale, rot, sem_class).
    Lưu ý: hàm này dùng cho bản đồ lấy mẫu bề mặt mesh thực HM3D (không có SH bậc 1-3).
    """
    N = len(means)
    C0 = 0.28209479177387814
    f_dc = (np.clip(colors, 0.0, 1.0) - 0.5) / C0
    log_scales = np.log(np.clip(scales, 1e-5, 10.0))
    op_clip = np.clip(opacities, 1e-4, 1.0 - 1e-4)
    op_logit = np.log(op_clip / (1.0 - op_clip))

    q_norm = np.linalg.norm(rots, axis=-1, keepdims=True)
    rots_u = rots / np.clip(q_norm, 1e-8, None)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "property int sem_class\n"
        "end_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ("sem_class", "<i4"),
    ])
    arr = np.zeros(N, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    arr["opacity"] = op_logit
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        rots_u[:, 0], rots_u[:, 1], rots_u[:, 2], rots_u[:, 3]
    )
    arr["sem_class"] = sem_labels.astype(np.int32)

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
