# -*- coding: utf-8 -*-
"""
align_and_label_replica_v1.py
Pipeline S04 (hoàn thành trước S05 cho C2 — SemCal):
1. Đọc mesh ngữ nghĩa gốc Replica-Dataset v1.0 (`habitat/mesh_semantic.ply` + `habitat/info_semantic.json`).
2. Kiểm tra đối chiếu hệ tọa độ giữa ReplicaOcc (`Sprint03/models/{scene}.ply`) và mesh v1.0:
   - Đo độ lệch tâm, khoảng cách Chamfer, và góc nghiêng mặt sàn của mesh gốc (kiểm chứng góc 8.7° của room2).
   - Nếu hệ tọa độ lệch (Chamfer > 0.05 m), chạy căn chỉnh cứng SVD/ICP (`R, t`, `det(R) = +1`).
3. Chiếu nhãn ngữ nghĩa thật đủ 6 lớp (`0: floor`, `1: rug`, `2: wall`, `3: furniture`,
   `4: curtain_plant`, `5: fragile_electronic`) lên từng hạt Gaussian của 8 scene Replica.
4. Hỗ trợ `--self-test` kiểm chứng thuật toán căn chỉnh SVD/ICP (khôi phục góc nghiêng 8.7° + tịnh tiến)
   và chiếu nhãn 6 lớp trước khi tải bộ dữ liệu gốc ~31.6 GB (`Sprint01/Replica/download.sh`).
"""

import argparse
import csv
import json
import math
import os
import struct
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader  # noqa: E402

REPLICA_V1_SCENE_MAP = {
    "room0": "room_0",
    "room1": "room_1",
    "room2": "room_2",
    "office0": "office_0",
    "office1": "office_1",
    "office2": "office_2",
    "office3": "office_3",
    "office4": "office_4",
}


NAV_CLASS_NAMES: Dict[int, str] = {
    0: "floor",
    1: "rug",
    2: "wall",
    3: "furniture",
    4: "soft_obstacle",
    5: "fragile_electronic",
}

# Bảng ánh xạ SO KHỚP CHÍNH XÁC (exact-match) đủ 101 lớp Replica-Dataset v1.0 -> 6 lớp điều hướng.
# Không dùng so chuỗi con (tránh lỗi 'cupboard'->'cup', 'tv-stand'->'tv', 'mattress'->'mat').
# Lưu ý:
#   - 'stair' -> 2 (wall/structural obstacle), KHÔNG gán 0 (floor) vì robot unicycle 2D không leo cầu thang.
#   - 'picture' -> 2 (wall/wall-mounted decor), tách khỏi lớp 5 (fragile_electronic) để không thổi phồng IoU lớp 5.
#   - 'tv-stand', 'plant-stand', 'wall-cabinet' -> 3 (furniture).
REPLICA_V1_EXACT_CLASS_TO_NAV: Dict[str, int] = {
    # 0: floor (chỉ mặt sàn phẳng đi được)
    "floor": 0,
    # 1: rug (bề mặt mềm đi qua được)
    "rug": 1,
    "mat": 1,
    # 2: wall / cấu trúc cứng / vật gắn tường không đi qua được
    "wall": 2,
    "ceiling": 2,
    "door": 2,
    "window": 2,
    "pillar": 2,
    "beam": 2,
    "pipe": 2,
    "vent": 2,
    "panel": 2,
    "handrail": 2,
    "stair": 2,
    "switch": 2,
    "wall-plug": 2,
    "picture": 2,
    "logo": 2,
    # 3: furniture (nội thất cứng & vật cản thông thường không dễ vỡ)
    "backpack": 3,
    "bag": 3,
    "base-cabinet": 3,
    "basket": 3,
    "bathtub": 3,
    "beanbag": 3,
    "bed": 3,
    "bench": 3,
    "bike": 3,
    "bin": 3,
    "book": 3,
    "box": 3,
    "cabinet": 3,
    "chair": 3,
    "chopping-board": 3,
    "coaster": 3,
    "cooktop": 3,
    "countertop": 3,
    "desk": 3,
    "desk-organizer": 3,
    "exercise-ball": 3,
    "faucet": 3,
    "handbag": 3,
    "kitchen-utensil": 3,
    "knife-block": 3,
    "major-appliance": 3,
    "nightstand": 3,
    "pan": 3,
    "paper-towel": 3,
    "plant-stand": 3,
    "pot": 3,
    "rack": 3,
    "refrigerator": 3,
    "shelf": 3,
    "shoe": 3,
    "shower-stall": 3,
    "sink": 3,
    "sofa": 3,
    "stool": 3,
    "table": 3,
    "tissue-paper": 3,
    "toilet": 3,
    "toothbrush": 3,
    "tv-stand": 3,
    "umbrella": 3,
    "utensil-holder": 3,
    "wall-cabinet": 3,
    "wardrobe": 3,
    # 4: soft_obstacle (vật cản mềm / dễ biến dạng: rèm, mành, đồ vải, cây cảnh; tên cũ S03: curtain_plant)
    "blanket": 4,
    "blinds": 4,
    "cloth": 4,
    "clothing": 4,
    "comforter": 4,
    "curtain": 4,
    "cushion": 4,
    "indoor-plant": 4,
    "pillow": 4,
    "scarf": 4,
    "set-of-clothing": 4,
    "table-runner": 4,
    "towel": 4,
    # 5: fragile_electronic (vật dễ vỡ & thiết bị điện tử giá trị cao; đã tách riêng 'picture')
    "bottle": 5,
    "bowl": 5,
    "camera": 5,
    "candle": 5,
    "clock": 5,
    "computer-keyboard": 5,
    "cup": 5,
    "desktop-computer": 5,
    "hair-dryer": 5,
    "lamp": 5,
    "laptop": 5,
    "microwave": 5,
    "monitor": 5,
    "mouse": 5,
    "phone": 5,
    "plate": 5,
    "remote-control": 5,
    "sculpture": 5,
    "small-appliance": 5,
    "tablet": 5,
    "tv-screen": 5,
    "vase": 5,
}

# 5 nhãn đặc biệt xuất hiện trong metadata object của 8 scene Replica v1.0 (ngoài 101 lớp chuẩn)
REPLICA_V1_SPECIAL_CLASS_TO_NAV: Dict[str, int] = {
    "anonymize_picture": 2,  # Tranh/ảnh gắn tường đã làm mờ -> wall
    "anonymize_text": 2,     # Bảng chữ/nhãn gắn tường đã làm mờ -> wall
    "other-leaf": 3,         # Vật thể phụ không phân loại -> furniture (bảo toàn vật cản)
    "non-plane": 3,          # Bề mặt không phẳng -> furniture (bảo toàn vật cản)
    "undefined": 3,          # Vùng chưa gán nhãn -> furniture (bảo toàn an toàn)
}


def map_replica_v1_class_to_nav(
    class_name: str,
    include_picture_in_fragile: bool = False,
    strict: bool = False,
) -> int:
    """
    Ánh xạ SO KHỚP CHÍNH XÁC tên lớp Replica-Dataset v1.0 -> 6 lớp điều hướng chuẩn (docs/taxonomy.yaml).
    - Không dùng so chuỗi con.
    - Nếu gặp lớp lạ ngoài 101 lớp + 'undefined': báo lỗi nếu strict=True, ngược lại ghi cảnh báo và
      mặc định bảo toàn về lớp 3 (furniture/obstacle).
    """
    s = class_name.strip().lower()
    if include_picture_in_fragile and s == "picture":
        return 5
    if s in REPLICA_V1_EXACT_CLASS_TO_NAV:
        return REPLICA_V1_EXACT_CLASS_TO_NAV[s]
    if s in REPLICA_V1_SPECIAL_CLASS_TO_NAV:
        return REPLICA_V1_SPECIAL_CLASS_TO_NAV[s]
    if strict:
        raise KeyError(f"Unmapped Replica v1.0 class: {class_name!r}")
    return 3


def export_replica_v1_mapping_table(info_semantic_path: str, out_dir: str) -> Dict:
    """Xuất bảng ánh xạ đầy đủ 101 lớp Replica-Dataset v1.0 -> 6 lớp điều hướng ra CSV & JSON."""
    with open(info_semantic_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    classes = sorted(info.get("classes", []), key=lambda c: int(c["id"]))
    rows = []
    unmapped = []
    for c in classes:
        cid = int(c["id"])
        cname = str(c["name"])
        if cname.strip().lower() not in REPLICA_V1_EXACT_CLASS_TO_NAV:
            unmapped.append(cname)
        nav_id = map_replica_v1_class_to_nav(cname, strict=False)
        note = ""
        if cname == "stair":
            note = "Non-traversable for 2D wheeled unicycle -> class 2 (wall/structure)"
        elif cname == "picture":
            note = "Wall-mounted decor separated from class 5 (fragile_electronic) -> class 2"
        elif cname in ("tv-stand", "plant-stand", "wall-cabinet"):
            note = "Exact-match -> class 3 (furniture), prevents substring collision"
        elif cname == "mat":
            note = "Exact-match -> class 1 (rug), prevents 'mattress' collision"
        elif cname in ("refrigerator", "major-appliance"):
            note = "Heavy rigid appliance (non-fragile) -> class 3 (furniture) per docs/taxonomy_criteria.md"
        rows.append({
            "replica_class_id": cid,
            "replica_class_name": cname,
            "nav_class_id": nav_id,
            "nav_class_name": NAV_CLASS_NAMES[nav_id],
            "note": note,
        })

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "replica_v1_101_to_6_mapping.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["replica_class_id", "replica_class_name", "nav_class_id", "nav_class_name", "note"]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_counts = {
        f"{k}:{NAV_CLASS_NAMES[k]}": sum(1 for r in rows if r["nav_class_id"] == k)
        for k in range(6)
    }
    payload = {
        "total_replica_v1_classes": len(rows),
        "unmapped_classes": unmapped,
        "matching_mode": "exact_match",
        "special_handling": {
            "anonymize_picture": "2:wall (blurred wall-mounted picture)",
            "anonymize_text": "2:wall (blurred wall-mounted text/sign)",
            "other-leaf": "3:furniture (miscellaneous solid object)",
            "non-plane": "3:furniture (non-planar miscellaneous obstacle)",
            "undefined": "3:furniture (conservative non-traversable obstacle)",
            "stair": "2:wall (non-traversable for 2D wheeled robot)",
            "picture": "2:wall (wall-mounted decor separated from 5:fragile_electronic)",
        },
        "nav_class_summary": summary_counts,
        "mapping": rows,
    }
    json_path = os.path.join(out_dir, "replica_v1_101_to_6_mapping.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[V] Da xuat bang anh xa {len(rows)} lop -> 6 lop (unmapped={len(unmapped)}): {csv_path}")
    return payload


def load_replica_v1_semantic_mesh(
    scene_dir: str,
    include_picture_in_fragile: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """
    Đọc `habitat/mesh_semantic.ply` và `habitat/info_semantic.json` của Replica-Dataset v1.0.
    Trả về:
        verts: (V, 3) float64 tọa độ đỉnh mesh
        vert_nav_labels: (V,) int32 nhãn 6 lớp điều hướng (0..5)
        vert_oids: (V,) int32 mã object_id gốc
        obj_id_to_raw_name: ánh xạ object_id -> tên lớp gốc Replica v1.0
    """
    ply_path = os.path.join(scene_dir, "habitat", "mesh_semantic.ply")
    info_path = os.path.join(scene_dir, "habitat", "info_semantic.json")
    if not os.path.isfile(ply_path) or not os.path.isfile(info_path):
        raise FileNotFoundError(f"Thiếu habitat/mesh_semantic.ply hoặc info_semantic.json tại: {scene_dir}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    # Xây bảng object_id -> class_name -> nav_class (0..5)
    class_id_to_name = {int(c["id"]): str(c["name"]) for c in info.get("classes", [])}
    obj_id_to_nav: Dict[int, int] = {}
    obj_id_to_raw_name: Dict[int, str] = {}
    for obj in info.get("objects", []):
        oid = int(obj["id"])
        cname = str(obj.get("class_name", class_id_to_name.get(int(obj.get("class_id", -1)), "undefined")))
        obj_id_to_raw_name[oid] = cname
        obj_id_to_nav[oid] = map_replica_v1_class_to_nav(
            cname, include_picture_in_fragile=include_picture_in_fragile
        )

    # Parse header PLY (binary_little_endian)
    with open(ply_path, "rb") as f:
        n_verts = 0
        n_faces = 0
        vert_props: List[Tuple[str, str]] = []
        face_props: List[Tuple[str, str]] = []
        cur_elem = None
        type_map = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "float64": "<f8",
            "uchar": "<u1",
            "uint8": "<u1",
            "char": "<i1",
            "int8": "<i1",
            "short": "<i2",
            "int16": "<i2",
            "ushort": "<u2",
            "uint16": "<u2",
            "int": "<i4",
            "int32": "<i4",
            "uint": "<u4",
            "uint32": "<u4",
        }
        struct_fmt = {
            "uchar": ("B", 1),
            "uint8": ("B", 1),
            "char": ("b", 1),
            "int8": ("b", 1),
            "short": ("h", 2),
            "int16": ("h", 2),
            "ushort": ("H", 2),
            "uint16": ("H", 2),
            "int": ("i", 4),
            "int32": ("i", 4),
            "uint": ("I", 4),
            "uint32": ("I", 4),
        }
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                n_verts = int(line.split()[2])
                cur_elem = "vertex"
            elif line.startswith("element face "):
                n_faces = int(line.split()[2])
                cur_elem = "face"
            elif line.startswith("property "):
                parts = line.split()
                if cur_elem == "vertex" and len(parts) >= 3:
                    vert_props.append((parts[2], type_map.get(parts[1], "<f4")))
                elif cur_elem == "face":
                    face_props.append((parts[-1], line))
            elif line == "end_header":
                break

        v_dtype = np.dtype(vert_props)
        v_arr = np.frombuffer(f.read(n_verts * v_dtype.itemsize), dtype=v_dtype, count=n_verts)
        verts = np.stack([v_arr["x"], v_arr["y"], v_arr["z"]], axis=-1).astype(np.float64)
        vert_nav = np.full(n_verts, 3, dtype=np.int32)
        vert_oid = np.full(n_verts, -1, dtype=np.int32)

        # Phân tích schema của element face từ PLY header
        cnt_fmt, cnt_sz = ("B", 1)
        idx_fmt, idx_sz = ("I", 4)
        oid_fmt, oid_sz = (None, 0)
        for pname, pline in face_props:
            parts = pline.split()
            if len(parts) >= 5 and parts[1] == "list":
                cnt_fmt, cnt_sz = struct_fmt.get(parts[2], ("B", 1))
                idx_fmt, idx_sz = struct_fmt.get(parts[3], ("I", 4))
            elif "object_id" in pname and len(parts) >= 3:
                oid_fmt, oid_sz = struct_fmt.get(parts[1], ("H", 2))

        raw_faces = f.read()
        mv = memoryview(raw_faces)
        offset = 0
        raw_len = len(raw_faces)
        # Bảng lookup nhanh object_id -> nav_class
        max_oid = max(obj_id_to_nav.keys(), default=0)
        oid_lut = np.full(max_oid + 1, 3, dtype=np.int32)
        for k_oid, v_nav_c in obj_id_to_nav.items():
            if 0 <= k_oid <= max_oid:
                oid_lut[k_oid] = v_nav_c

        # Fast-path nếu toàn bộ face đều là tam giác (cnt=3) hoặc tứ giác (cnt=4)
        first_cnt = struct.unpack_from(f"<{cnt_fmt}", mv, 0)[0] if raw_len >= cnt_sz else 0
        fixed_stride = cnt_sz + first_cnt * idx_sz + oid_sz
        if first_cnt in (3, 4) and fixed_stride * n_faces == raw_len:
            f_fields = [
                ("cnt", type_map.get("uint8" if cnt_sz == 1 else "uint32", "<u1")),
                ("idx", type_map.get("uint32" if idx_fmt == "I" else "int32", "<u4"), (first_cnt,)),
            ]
            if oid_fmt is not None:
                f_fields.append(("oid", f"<{oid_fmt}"))
            f_arr = np.frombuffer(raw_faces, dtype=np.dtype(f_fields), count=n_faces)
            if np.all(f_arr["cnt"] == first_cnt) and oid_fmt is not None:
                oids = f_arr["oid"].astype(np.int64)
                nav_per_face = np.where((oids >= 0) & (oids <= max_oid), oid_lut[np.clip(oids, 0, max_oid)], 3)
                for col in range(first_cnt):
                    v_idx = f_arr["idx"][:, col]
                    valid = v_idx < n_verts
                    vert_nav[v_idx[valid]] = nav_per_face[valid]
                    vert_oid[v_idx[valid]] = oids[valid].astype(np.int32)
                return verts, vert_nav, vert_oid, obj_id_to_raw_name

        # Fallback tổng quát cho polygon hỗn hợp (tam giác + tứ giác)
        for _ in range(n_faces):
            if offset + cnt_sz > raw_len:
                break
            cnt = struct.unpack_from(f"<{cnt_fmt}", mv, offset)[0]
            offset += cnt_sz
            v_idx = struct.unpack_from(f"<{cnt}{idx_fmt}", mv, offset)
            offset += cnt * idx_sz
            if oid_fmt is not None:
                oid = struct.unpack_from(f"<{oid_fmt}", mv, offset)[0]
                offset += oid_sz
                nav_c = int(oid_lut[oid]) if 0 <= oid <= max_oid else 3
                for vi in v_idx:
                    if 0 <= vi < n_verts:
                        vert_nav[vi] = nav_c
                        vert_oid[vi] = int(oid)

    return verts, vert_nav, vert_oid, obj_id_to_raw_name


def rigid_icp_align(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    max_iter: int = 35,
    max_corresp_dist: float = 0.75,
    sample_n: int = 12000,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Căn chỉnh cứng (R, t) sao cho src_pts @ R.T + t khớp dst_pts bằng SVD-ICP.
    Trả về (R, t, rmse_before, rmse_after).
    """
    rng = np.random.default_rng(seed)
    src = src_pts[rng.choice(len(src_pts), min(sample_n, len(src_pts)), replace=False)].astype(np.float64)
    dst_tree = cKDTree(dst_pts.astype(np.float64))

    d0, _ = dst_tree.query(src, k=1)
    rmse_before = float(np.sqrt(np.mean(d0 ** 2)))

    R_tot = np.eye(3, dtype=np.float64)
    t_tot = np.zeros(3, dtype=np.float64)
    cur = src.copy()

    # Khởi tạo tịnh tiến theo tâm khối lượng nếu lệch lớn
    if rmse_before > 0.25:
        dt = np.mean(dst_pts, axis=0) - np.mean(cur, axis=0)
        cur += dt
        t_tot += dt

    for _ in range(max_iter):
        dists, idx = dst_tree.query(cur, k=1)
        inlier = dists <= max_corresp_dist
        if int(np.sum(inlier)) < 50:
            inlier = dists <= np.percentile(dists, 70)
        P = cur[inlier]
        Q = dst_pts[idx[inlier]]

        mu_p = np.mean(P, axis=0)
        mu_q = np.mean(Q, axis=0)
        H = (P - mu_p).T @ (Q - mu_q)
        U, _, Vt = np.linalg.svd(H)
        R_step = Vt.T @ U.T
        if np.linalg.det(R_step) < 0:
            Vt[-1, :] *= -1.0
            R_step = Vt.T @ U.T
        t_step = mu_q - R_step @ mu_p

        cur = (cur @ R_step.T) + t_step
        R_tot = R_step @ R_tot
        t_tot = R_step @ t_tot + t_step

        if np.linalg.norm(t_step) < 1e-4 and abs(np.trace(R_step) - 3.0) < 1e-6:
            break

    d1, _ = dst_tree.query(cur, k=1)
    rmse_after = float(np.sqrt(np.mean(d1 ** 2)))
    return R_tot, t_tot, rmse_before, rmse_after


def estimate_mesh_floor_tilt_deg(verts: np.ndarray, vert_nav: np.ndarray, seed: int = 2026) -> float:
    """Ước lượng góc nghiêng mặt sàn (độ) bằng RANSAC + OLS từ các đỉnh nhãn floor (0) của mesh v1.0."""
    floor_v = verts[vert_nav == 0]
    if len(floor_v) < 30:
        return 0.0
    rng = np.random.default_rng(seed)
    if len(floor_v) > 20000:
        sub = floor_v[rng.choice(len(floor_v), 20000, replace=False)]
    else:
        sub = floor_v
    best_inliers = None
    best_cnt = -1
    n = len(sub)
    for _ in range(150):
        idx = rng.choice(n, 3, replace=False)
        pts = sub[idx]
        v1 = pts[1] - pts[0]
        v2 = pts[2] - pts[0]
        normal = np.cross(v1, v2)
        nz = normal[2]
        if abs(nz) < 1e-6:
            continue
        a = -normal[0] / nz
        b = -normal[1] / nz
        c = float(np.dot(normal, pts[0]) / nz)
        res = np.abs(sub[:, 2] - (a * sub[:, 0] + b * sub[:, 1] + c))
        inl = res < 0.03
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
    if best_inliers is None or best_cnt < 30:
        pts_fit = sub
    else:
        pts_fit = sub[best_inliers]
    A = np.column_stack([pts_fit[:, 0], pts_fit[:, 1], np.ones(len(pts_fit))])
    abc, _, _, _ = np.linalg.lstsq(A, pts_fit[:, 2], rcond=None)
    return round(float(np.degrees(np.arctan(np.hypot(abc[0], abc[1])))), 2)


def run_self_test() -> int:
    """
    Kiểm chứng tự động SVD-ICP (khôi phục góc nghiêng 8.7° + tịnh tiến [0.4, -0.3, 0.2]m)
    và phép chiếu nhãn 6 lớp trên đám mây 3DGS thật của room2.
    """
    loader = ReplicaGSLoader()
    gmap = loader.load_scene("room2")
    dst_pts = gmap.means.astype(np.float64)

    # Tạo mesh giả lập đã bị xoay nghiêng 8.7 độ và tịnh tiến so với ReplicaOcc
    ang = math.radians(8.7)
    R_true = np.array([
        [math.cos(ang), 0.0, math.sin(ang)],
        [0.0, 1.0, 0.0],
        [-math.sin(ang), 0.0, math.cos(ang)],
    ], dtype=np.float64)
    t_true = np.array([0.40, -0.30, 0.20], dtype=np.float64)
    # src_pts = (dst_pts - t_true) @ R_true -> căn chỉnh ngược phải trả về R_true, t_true
    src_pts = (dst_pts - t_true) @ R_true

    R_est, t_est, rmse_before, rmse_after = rigid_icp_align(src_pts, dst_pts)
    rot_err_deg = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(R_est.T @ R_true) - 1.0), -1.0, 1.0))))

    # Kiểm chứng chiếu nhãn 6 lớp (gồm 1, 4, 5)
    aligned_src = (src_pts @ R_est.T) + t_est
    syn_labels = np.arange(len(aligned_src), dtype=np.int32) % 6
    tree = cKDTree(aligned_src)
    _, nn = tree.query(dst_pts, k=1)
    proj_labels = syn_labels[nn]
    acc = 100.0 * float(np.mean(proj_labels == syn_labels))

    ok = (rmse_after < 0.005) and (rot_err_deg < 0.2) and (acc > 99.0)
    print("=" * 86)
    print("  SELF-TEST: CAN CHINH HE TOA DO (SVD-ICP 8.7 deg) & CHIEU NHAN 6 LOP TREN room2")
    print("=" * 86)
    print(f"  RMSE before alignment : {rmse_before:.4f} m")
    print(f"  RMSE after alignment  : {rmse_after:.6f} m")
    print(f"  Rotation recovery err : {rot_err_deg:.4f} deg (ground-truth tilt = 8.70 deg)")
    print(f"  6-class projection acc: {acc:.2f}% (classes covered: {sorted(np.unique(proj_labels).tolist())})")
    print(f"  Status                : {'[V] PASS' if ok else '[-] FAIL'}")
    print("=" * 86)
    return 0 if ok else 1


def process_replica_v1_root(replica_v1_dir: str) -> int:
    """Chạy đối chiếu hệ tọa độ & gán nhãn 6 lớp thật cho toàn bộ 8 scene từ Replica-Dataset v1.0."""
    loader = ReplicaGSLoader()
    report: Dict[str, Dict] = {}

    diag_path = os.path.join(ROOT_DIR, "Sprint03", "logs", "floor_plane_diagnostics.json")
    s03_diag = {}
    if os.path.isfile(diag_path):
        with open(diag_path, "r", encoding="utf-8") as f:
            s03_diag = json.load(f)

    logs_dir = os.path.join(ROOT_DIR, "Sprint04", "logs")
    exported_mapping = False

    for sc, v1_name in REPLICA_V1_SCENE_MAP.items():
        sc_dir = os.path.join(replica_v1_dir, v1_name)
        if not os.path.isdir(sc_dir):
            print(f" [-] Bo qua {sc}: khong tim thay {sc_dir}")
            continue

        info_path = os.path.join(sc_dir, "habitat", "info_semantic.json")
        if not exported_mapping:
            export_replica_v1_mapping_table(info_path, logs_dir)
            exported_mapping = True

        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        g_raw = np.array(info.get("gravity_dir", [0.0, 0.0, -1.0]), dtype=np.float64)
        g_norm = g_raw / (np.linalg.norm(g_raw) + 1e-12)
        grav_tilt_deg = round(float(np.degrees(np.arccos(np.clip(abs(g_norm[2]), -1.0, 1.0)))), 2)

        gmap = loader.load_scene(sc)
        gs_pts = gmap.means.astype(np.float64)
        verts, v_nav, v_oid, oid_to_raw = load_replica_v1_semantic_mesh(sc_dir)
        mesh_tilt = estimate_mesh_floor_tilt_deg(verts, v_nav)

        # Kiểm tra độ khớp hệ tọa độ theo chiều 3DGS -> mesh ở tọa độ gốc
        raw_tree = cKDTree(verts)
        raw_dists, raw_nn = raw_tree.query(gs_pts, k=1)
        med_before = float(np.median(raw_dists))
        p90_before = float(np.percentile(raw_dists, 90))
        p95_before = float(np.percentile(raw_dists, 95))

        needs_align = med_before > 0.05
        if needs_align:
            R, t, _, _ = rigid_icp_align(verts, gs_pts)
            aligned_v = (verts @ R.T) + t
            rot_deg = round(float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)))), 2)
            tree = cKDTree(aligned_v)
            dists, nn = tree.query(gs_pts, k=1)
        else:
            R = np.eye(3, dtype=np.float64)
            t = np.zeros(3, dtype=np.float64)
            rot_deg = 0.0
            dists, nn = raw_dists, raw_nn

        gs_labels = v_nav[nn].astype(np.int32)
        gs_oids = v_oid[nn].astype(np.int32)
        is_picture = np.array([oid_to_raw.get(int(o), "") == "picture" for o in gs_oids], dtype=bool)
        med_after = float(np.median(dists))

        out_npz = os.path.join(ROOT_DIR, "Sprint03", "meshes_gt", f"{sc}_semantic_v1_labels.npz")
        np.savez_compressed(
            out_npz,
            sem_labels=gs_labels,
            is_picture=is_picture,
            nn_dist_m=dists.astype(np.float32),
            R=R,
            t=t,
            gravity_dir=g_norm.astype(np.float64),
        )

        cls_counts = {str(c): int(np.sum(gs_labels == c)) for c in range(6)}
        raw_cnt = Counter(oid_to_raw.get(int(o), "undefined") for o in gs_oids)
        top10_raw = {k: int(v) for k, v in raw_cnt.most_common(10)}
        gs_scale_xy = np.sqrt(np.maximum(gmap.scales[:, 0], 1e-6) * np.maximum(gmap.scales[:, 1], 1e-6))
        med_scale_by_cls = {
            str(c): round(float(np.median(gs_scale_xy[gs_labels == c])), 5)
            if int(np.sum(gs_labels == c)) > 0 else 0.0
            for c in range(6)
        }
        s03_tilt = s03_diag.get(sc, {}).get("tilt_deg", None)
        report[sc] = {
            "v1_scene_dir": v1_name,
            "v1_taxonomy_num_classes": len(info.get("classes", [])),
            "v1_num_objects": len(info.get("objects", [])),
            "gravity_dir": [round(float(x), 5) for x in g_norm.tolist()],
            "gravity_tilt_deg": grav_tilt_deg,
            "mesh_floor_tilt_deg": mesh_tilt,
            "s03_ransac_tilt_deg": s03_tilt,
            "needs_alignment": needs_align,
            "alignment_rot_deg": rot_deg,
            "gs_to_mesh_median_m": round(med_before, 4),
            "gs_to_mesh_p90_m": round(p90_before, 4),
            "gs_to_mesh_p95_m": round(p95_before, 4),
            "gs_to_mesh_median_after_m": round(med_after, 4),
            "num_gaussians": int(len(gs_labels)),
            "class_counts": cls_counts,
            "picture_gaussians": int(np.sum(is_picture)),
            "top10_raw_classes": top10_raw,
            "gs_scale_xy_formula": "sqrt(max(exp(scale_0), 1e-6) * max(exp(scale_1), 1e-6)) in meters (scales decoded via np.exp in ReplicaGSLoader)",
            "median_gs_scale_xy_by_class_m": med_scale_by_cls,
        }
        print(
            f"[+] {sc:<8} | grav_tilt={grav_tilt_deg:4.2f}deg | mesh_tilt={mesh_tilt:4.2f}deg "
            f"| align={str(needs_align):<5} | GS->mesh med={med_before*1000:4.1f}mm P90={p90_before*1000:4.1f}mm "
            f"| cls={cls_counts}"
        )

    out_json = os.path.join(ROOT_DIR, "Sprint04", "logs", "replica_v1_alignment_report.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[V] Da luu bao cao doi chieu Replica v1.0: {out_json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Align Replica-Dataset v1.0 mesh & project 6-class semantic GT")
    parser.add_argument("--replica-v1-dir", type=str, default=os.path.join(ROOT_DIR, "data", "Replica_v1"))
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm chứng SVD-ICP 8.7° và chiếu nhãn 6 lớp trên room2")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not os.path.isdir(args.replica_v1_dir):
        print(f"[-] Chua co thu muc Replica-Dataset v1.0 tai: {args.replica_v1_dir}")
        print("    Chay `bash Sprint01/Replica/download.sh data/Replica_v1` (~31.6 GB nen) roi chay lai script nay.")
        return 1
    return process_replica_v1_root(args.replica_v1_dir)


if __name__ == "__main__":
    sys.exit(main())
