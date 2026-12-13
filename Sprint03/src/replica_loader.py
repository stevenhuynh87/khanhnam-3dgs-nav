# -*- coding: utf-8 -*-
"""
replica_loader.py
Task 1 & Task 5: Loader Replica/InteriorGS & Gán nhãn GT cho Gaussian
Đọc động mọi file 3DGS nhị phân (.ply) — hỗ trợ chuẩn 62 thuộc tính SH bậc 3 (248 B/GS),
17 thuộc tính SH0, hoặc có sẵn cột `sem_class` — và gán nhãn ngữ nghĩa Ground-Truth từ
SDF/Occupancy GT hoặc Mesh GT theo taxonomy tại `docs/taxonomy.yaml`.
"""

import os
import json
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


_PLY_TYPE_MAP = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "uchar": "<u1",
    "uint8": "<u1",
}


@dataclass
class GaussianMap3D:
    scene_name: str
    means: np.ndarray        # (N, 3) float32
    scales: np.ndarray       # (N, 3) float32 (actual metric scale = exp(log_scale))
    rotations: np.ndarray    # (N, 4) float32 (normalized quaternion)
    opacities: np.ndarray    # (N,) float32 in (0, 1)
    colors: np.ndarray       # (N, 3) float32 RGB in [0, 1]
    sem_labels: np.ndarray   # (N,) int32 Ground-Truth semantic class ID (0..5)
    bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    num_ply_properties: int = 62
    z_floor: float = 0.0
    floor_plane_abc: Optional[Tuple[float, float, float]] = None
    semantic_source: str = "sdf_geometric"

    @property
    def num_gaussians(self) -> int:
        return len(self.means)

    def compute_relative_height(self, pts: Optional[np.ndarray] = None) -> np.ndarray:
        """Tính độ cao tương đối z_rel so với mặt phẳng sàn z = a*x + b*y + c (hoặc z_floor nếu phẳng)."""
        arr = self.means if pts is None else pts
        if self.floor_plane_abc is not None:
            a, b, c = self.floor_plane_abc
            return arr[:, 2] - (a * arr[:, 0] + b * arr[:, 1] + c)
        return arr[:, 2] - self.z_floor

    def get_navigation_slice(self, z_min: float = 0.05, z_max: float = 1.30) -> "GaussianMap3D":
        """Trích xuất các hạt Gaussian nằm trong độ cao thân robot [z_min, z_max] tính từ mặt phẳng sàn."""
        z_rel = self.compute_relative_height()
        mask = (z_rel >= z_min) & (z_rel <= z_max) & (self.sem_labels >= 2)
        return GaussianMap3D(
            scene_name=self.scene_name,
            means=self.means[mask],
            scales=self.scales[mask],
            rotations=self.rotations[mask],
            opacities=self.opacities[mask],
            colors=self.colors[mask],
            sem_labels=self.sem_labels[mask],
            bounds=self.bounds,
            num_ply_properties=self.num_ply_properties,
            z_floor=self.z_floor,
            floor_plane_abc=self.floor_plane_abc,
            semantic_source=self.semantic_source,
        )


class ReplicaGSLoader:
    """Bộ nạp dữ liệu chuẩn cho 8 scene Replica 3DGS (62 thuộc tính SH bậc 3) & HM3D-Semantics."""

    REPLICA_SCENES = [
        "room0", "room1", "room2",
        "office0", "office1", "office2", "office3", "office4"
    ]

    def __init__(self, models_dir: Optional[str] = None, meshes_dir: Optional[str] = None):
        s03_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.root_dir = os.path.abspath(os.path.join(s03_dir, ".."))
        canonical_models = os.path.join(self.root_dir, "models")
        legacy_models = os.path.join(s03_dir, "models")
        self.models_dir = models_dir or (canonical_models if os.path.isdir(canonical_models) else legacy_models)
        self.meshes_dir = meshes_dir or os.path.join(s03_dir, "meshes_gt")

    def load_scene(
        self,
        scene_name: str,
        reassign_gt: bool = False,
        use_v1_semantic: bool = False,
    ) -> GaussianMap3D:
        ply_path = os.path.join(self.models_dir, f"{scene_name}.ply")
        if not os.path.isfile(ply_path):
            raise FileNotFoundError(f"Không tìm thấy mô hình 3DGS: {ply_path}")

        with open(ply_path, "rb") as f:
            vertex_count = 0
            fields: List[Tuple[str, str]] = []
            while True:
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex "):
                    vertex_count = int(line.split()[2])
                elif line.startswith("property "):
                    parts = line.split()
                    if len(parts) >= 3 and parts[1] in _PLY_TYPE_MAP:
                        fields.append((parts[2], _PLY_TYPE_MAP[parts[1]]))
                elif line == "end_header":
                    break

            dtype = np.dtype(fields)
            raw_bytes = f.read(vertex_count * dtype.itemsize)
            arr = np.frombuffer(raw_bytes, dtype=dtype, count=vertex_count)

        prop_names = set(arr.dtype.names or ())
        means = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
        scales = np.exp(np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=-1)).astype(np.float32)
        rots = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=-1).astype(np.float32)
        norms = np.linalg.norm(rots, axis=-1, keepdims=True)
        rots = rots / np.clip(norms, 1e-8, None)

        opacities = (1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float32)))).astype(np.float32)
        C0 = 0.28209479177387814
        colors = np.clip(
            0.5 + C0 * np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=-1).astype(np.float32),
            0.0, 1.0,
        )

        gt_json_path = os.path.join(self.meshes_dir, f"{scene_name}_gt.json")
        gt_meta = None
        z_floor = float(np.percentile(means[:, 2], 5))
        floor_plane_abc: Optional[Tuple[float, float, float]] = None
        bounds = (
            float(np.percentile(means[:, 0], 1)),
            float(np.percentile(means[:, 0], 99)),
            float(np.percentile(means[:, 1], 1)),
            float(np.percentile(means[:, 1], 99)),
        )
        if os.path.isfile(gt_json_path):
            with open(gt_json_path, "r", encoding="utf-8") as jf:
                gt_meta = json.load(jf)
                bounds = tuple(float(v) for v in gt_meta["bounds"])
                if "z_floor" in gt_meta:
                    z_floor = float(gt_meta["z_floor"])
                if "floor_plane_abc" in gt_meta and len(gt_meta["floor_plane_abc"]) == 3:
                    floor_plane_abc = tuple(float(v) for v in gt_meta["floor_plane_abc"])

        has_sem_class = "sem_class" in prop_names
        v1_npz_path = os.path.join(self.meshes_dir, f"{scene_name}_semantic_v1_labels.npz")
        semantic_source = "sdf_geometric"
        if use_v1_semantic and os.path.isfile(v1_npz_path):
            v1_data = np.load(v1_npz_path)
            v1_labels = v1_data["sem_labels"].astype(np.int32)
            if len(v1_labels) == len(means):
                sem_labels = v1_labels.copy()
                semantic_source = "replica_v1_mesh"
            else:
                sem_labels = self.assign_gt_labels(
                    means, gt_meta, z_floor=z_floor, floor_plane_abc=floor_plane_abc
                )
        elif has_sem_class and not reassign_gt:
            sem_labels = arr["sem_class"].astype(np.int32).copy()
            semantic_source = "ply_sem_class"
        else:
            sem_labels = self.assign_gt_labels(
                means, gt_meta, z_floor=z_floor, floor_plane_abc=floor_plane_abc
            )

        return GaussianMap3D(
            scene_name=scene_name,
            means=means,
            scales=scales,
            rotations=rots,
            opacities=opacities,
            colors=colors,
            sem_labels=sem_labels,
            bounds=bounds,
            num_ply_properties=len(fields),
            z_floor=z_floor,
            floor_plane_abc=floor_plane_abc,
            semantic_source=semantic_source,
        )

    def assign_gt_labels(
        self,
        means: np.ndarray,
        gt_meta: Optional[Dict],
        z_floor: float = 0.0,
        floor_plane_abc: Optional[Tuple[float, float, float]] = None,
    ) -> np.ndarray:
        """
        Task 5: Gán nhãn ngữ nghĩa Ground-Truth (sem_class 0..5 theo docs/taxonomy.yaml)
        cho từng hạt Gaussian:
        - Nếu scene có SDF GT 2D (từ mesh thực HM3D hoặc depth fusion thực Replica):
          tính độ cao tương đối z_rel theo mặt phẳng sàn a*x + b*y + c (khi có floor_plane_abc),
          gán sàn (0) cho vùng sát mặt sàn, tường biên (2) và nội thất/vật cản (3..5) theo SDF & độ cao.
        - Nếu scene có AABB boxes trong gt_meta: gán theo các hộp vật cản GT.
        """
        N = len(means)
        labels = np.zeros(N, dtype=np.int32)  # 0: floor

        plane = floor_plane_abc
        if plane is None and gt_meta is not None:
            raw_abc = gt_meta.get("floor_plane_abc")
            if raw_abc is not None and len(raw_abc) == 3:
                plane = tuple(float(v) for v in raw_abc)

        if plane is not None:
            a, b, c = plane
            z_rel = means[:, 2] - (a * means[:, 0] + b * means[:, 1] + c)
        else:
            z_rel = means[:, 2] - z_floor

        if gt_meta is None:
            labels[z_rel > 0.10] = 3
            return labels

        if gt_meta.get("gt_mode") == "sdf_grid" and "sdf_npz" in gt_meta:
            sdf_path = os.path.join(self.meshes_dir, gt_meta["sdf_npz"])
            if os.path.isfile(sdf_path):
                npz = np.load(sdf_path, allow_pickle=True)
                nearest_cls = npz["nearest_class"].astype(np.int32)
                origin = npz["origin_xy"].astype(np.float32)
                res = float(npz["resolution"])
                h, w = nearest_cls.shape

                ix = np.clip(((means[:, 0] - origin[0]) / res).astype(np.int32), 0, w - 1)
                iy = np.clip(((means[:, 1] - origin[1]) / res).astype(np.int32), 0, h - 1)

                # Sàn nhà: z_rel <= 0.08m -> 0 (floor)
                # Vật cản trong khoảng chiều cao thân robot & trần: lấy lớp từ lưới SDF GT
                above_floor = z_rel > 0.08
                grid_cls = nearest_cls[iy, ix]
                labels[above_floor] = np.where(grid_cls[above_floor] >= 2, grid_cls[above_floor], 3)
                # Trần nhà (z_rel > 2.1m) gán lớp 2 (cấu trúc/wall)
                labels[z_rel > 2.10] = 2
                return labels

        # Chế độ AABB boxes (tương thích ngược)
        if "rug_box" in gt_meta:
            rx0, rx1, ry0, ry1 = gt_meta["rug_box"]
            rug_mask = (
                (means[:, 0] >= rx0) & (means[:, 0] <= rx1) &
                (means[:, 1] >= ry0) & (means[:, 1] <= ry1) &
                (z_rel <= 0.06)
            )
            labels[rug_mask] = 1

        for obs in gt_meta.get("obstacles", []):
            bx0, bx1, by0, by1, bz0, bz1 = obs["box"]
            margin = 0.04
            obs_mask = (
                (means[:, 0] >= bx0 - margin) & (means[:, 0] <= bx1 + margin) &
                (means[:, 1] >= by0 - margin) & (means[:, 1] <= by1 + margin) &
                (means[:, 2] >= max(z_floor + 0.03, bz0)) & (means[:, 2] <= bz1 + margin)
            )
            labels[obs_mask] = int(obs["class_id"])

        for w_box in gt_meta.get("walls", []):
            bx0, bx1, by0, by1, bz0, bz1 = w_box["box"]
            margin = 0.05
            w_mask = (
                (means[:, 0] >= bx0 - margin) & (means[:, 0] <= bx1 + margin) &
                (means[:, 1] >= by0 - margin) & (means[:, 1] <= by1 + margin) &
                (z_rel >= 0.03)
            )
            labels[w_mask] = 2

        return labels

    @staticmethod
    def assign_gt_labels_from_mesh(means: np.ndarray, gt_meta: Optional[Dict]) -> np.ndarray:
        """Alias tương thích ngược cho gọi tĩnh."""
        return ReplicaGSLoader().assign_gt_labels(means, gt_meta, z_floor=0.0)
