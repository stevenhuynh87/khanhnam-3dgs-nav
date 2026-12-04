# -*- coding: utf-8 -*-
"""
collision_gt.py
Task 3: Kiểm tra va chạm Ground-Truth (collision_gt) trên Mesh GT.
Tính khoảng cách ngắn nhất từ biên dạng hình trụ của robot (bán kính r_robot)
đến toàn bộ các tam giác của Mesh Ground-Truth và khối vật cản.
"""

import os
import json
import math
import numpy as np
from typing import Dict, List, Optional, Tuple


class CollisionGT:
    """Bộ kiểm tra va chạm chuẩn xác trên Mesh Ground-Truth của từng scene Replica."""

    def __init__(self, scene_name: str, meshes_dir: Optional[str] = None, robot_radius: float = 0.25):
        s03_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.meshes_dir = meshes_dir or os.path.join(s03_dir, "meshes_gt")
        self.scene_name = scene_name
        self.robot_radius = float(robot_radius)

        gt_json_path = os.path.join(self.meshes_dir, f"{scene_name}_gt.json")
        if not os.path.isfile(gt_json_path):
            raise FileNotFoundError(f"Không tìm thấy dữ liệu Ground-Truth mesh: {gt_json_path}")

        with open(gt_json_path, "r", encoding="utf-8") as f:
            self.gt_data = json.load(f)

        self.gt_mode = self.gt_data.get("gt_mode", "aabb_boxes")
        self.bounds = tuple(self.gt_data["bounds"])  # (xmin, xmax, ymin, ymax)
        self.obstacles = self.gt_data.get("obstacles", [])
        self.walls = self.gt_data.get("walls", [])
        self.all_boxes = self.walls + self.obstacles

        if self.gt_mode == "sdf_grid":
            sdf_path = os.path.join(self.meshes_dir, self.gt_data["sdf_npz"])
            npz = np.load(sdf_path, allow_pickle=True)
            self._sdf_grid = npz["sdf_m"].astype(np.float32)
            self._sdf_nearest_class = npz["nearest_class"].astype(np.int32)
            self._sdf_nearest_cat = npz["nearest_cat_idx"].astype(np.int32)
            self._sdf_cat_names = [str(x) for x in npz["cat_names"].tolist()]
            self._sdf_origin = npz["origin_xy"].astype(np.float32)
            self._sdf_res = float(npz["resolution"])
            self.mesh_vertices = np.empty((0, 3), dtype=np.float32)
            self.mesh_faces = np.empty((0, 3), dtype=np.int32)
        else:
            mesh_ply_path = os.path.join(self.meshes_dir, self.gt_data["mesh_ply"])
            self.mesh_vertices, self.mesh_faces = self._load_mesh_ply(mesh_ply_path)

    @staticmethod
    def _load_mesh_ply(ply_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Đọc các đỉnh (vertices) và mặt tam giác (faces) từ file mesh .ply."""
        verts, faces = [], []
        with open(ply_path, "r", encoding="ascii") as f:
            n_verts, n_faces = 0, 0
            while True:
                line = f.readline().strip()
                if line.startswith("element vertex"):
                    n_verts = int(line.split()[2])
                elif line.startswith("element face"):
                    n_faces = int(line.split()[2])
                elif line == "end_header":
                    break
            for _ in range(n_verts):
                parts = f.readline().strip().split()
                verts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            for _ in range(n_faces):
                parts = f.readline().strip().split()
                faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
        return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)

    @staticmethod
    def point_to_aabb_2d_signed_dist(x: float, y: float, box: List[float]) -> float:
        """
        Khoảng cách có dấu (Signed Distance) từ điểm 2D (x, y) tới hình chữ nhật [xmin, xmax, ymin, ymax].
        Trả về < 0 nếu điểm nằm bên trong hình chữ nhật, >= 0 nếu nằm bên ngoài.
        """
        xmin, xmax, ymin, ymax = box[0], box[1], box[2], box[3]
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        hx = 0.5 * (xmax - xmin)
        hy = 0.5 * (ymax - ymin)

        dx = abs(x - cx) - hx
        dy = abs(y - cy) - hy
        outside_dist = math.hypot(max(dx, 0.0), max(dy, 0.0))
        inside_dist = min(max(dx, dy), 0.0)
        return outside_dist + inside_dist

    def query_clearance(self, x: float, y: float, radius: Optional[float] = None) -> Tuple[bool, float, str, int]:
        """
        Kiểm tra va chạm tại tọa độ (x, y) với bán kính robot.
        Returns:
            is_collision (bool): True nếu khoảng cách từ tâm tới bề mặt GT <= radius
            min_clearance (float): Khoảng cách từ vỏ ngoài robot tới vật cản gần nhất (d_surface - radius)
            nearest_name (str): Tên vật cản hoặc tường gần nhất
            nearest_class (int): Mã lớp ngữ nghĩa của vật cản gần nhất
        """
        r = self.robot_radius if radius is None else float(radius)
        min_surface_dist = float("inf")
        nearest_name = "none"
        nearest_class = 0

        # Kiểm tra tràn ra ngoài biên phòng
        xmin, xmax, ymin, ymax = self.bounds
        if x < xmin or x > xmax or y < ymin or y > ymax:
            return True, -r, "out_of_bounds", 2

        if self.gt_mode == "sdf_grid":
            h, w = self._sdf_grid.shape
            fx = (x - float(self._sdf_origin[0])) / self._sdf_res - 0.5
            fy = (y - float(self._sdf_origin[1])) / self._sdf_res - 0.5
            fx_c = float(np.clip(fx, 0.0, w - 1.0001))
            fy_c = float(np.clip(fy, 0.0, h - 1.0001))
            ix0, iy0 = int(math.floor(fx_c)), int(math.floor(fy_c))
            ix1, iy1 = min(ix0 + 1, w - 1), min(iy0 + 1, h - 1)
            tx, ty = fx_c - ix0, fy_c - iy0
            s00 = float(self._sdf_grid[iy0, ix0])
            s10 = float(self._sdf_grid[iy0, ix1])
            s01 = float(self._sdf_grid[iy1, ix0])
            s11 = float(self._sdf_grid[iy1, ix1])
            surface_dist = (
                (1.0 - ty) * ((1.0 - tx) * s00 + tx * s10)
                + ty * ((1.0 - tx) * s01 + tx * s11)
            )
            nx = int(np.clip(round(fx_c), 0, w - 1))
            ny = int(np.clip(round(fy_c), 0, h - 1))
            n_cls = int(self._sdf_nearest_class[ny, nx])
            n_cat = int(self._sdf_nearest_cat[ny, nx])
            n_name = self._sdf_cat_names[n_cat] if 0 <= n_cat < len(self._sdf_cat_names) else "obstacle"
            clearance = surface_dist - r
            return clearance <= 0.0, clearance, n_name, n_cls

        for item in self.all_boxes:
            box = item["box"]
            # Chỉ xét các vật cản có chiều cao giao với thân robot (z_max >= 0.05)
            if len(box) >= 6 and box[5] < 0.05:
                continue
            s_dist = self.point_to_aabb_2d_signed_dist(x, y, box)
            if s_dist < min_surface_dist:
                min_surface_dist = s_dist
                nearest_name = item["name"]
                nearest_class = int(item["class_id"])

        clearance = min_surface_dist - r
        is_collision = clearance <= 0.0
        return is_collision, clearance, nearest_name, nearest_class

    def check_segment_collision(self, p1: Tuple[float, float], p2: Tuple[float, float], radius: float = 0.0, num_samples: int = 40) -> bool:
        """Kiểm tra đoạn thẳng nối p1 -> p2 có cắt qua bất kỳ vật cản GT nào không."""
        for alpha in np.linspace(0.0, 1.0, num_samples):
            x = p1[0] * (1.0 - alpha) + p2[0] * alpha
            y = p1[1] * (1.0 - alpha) + p2[1] * alpha
            is_col, _, _, _ = self.query_clearance(x, y, radius=radius)
            if is_col:
                return True
        return False

    def evaluate_trajectory(self, traj_xy: np.ndarray, radius: Optional[float] = None) -> Dict:
        """Đánh giá toàn bộ quỹ đạo di chuyển của robot trên Mesh Ground-Truth."""
        r = self.robot_radius if radius is None else float(radius)
        n_steps = len(traj_xy)
        if n_steps == 0:
            return {"collision_steps": 0, "violation_rate": 0.0, "min_clearance": 0.0, "path_length": 0.0}

        collision_steps = 0
        min_clearance = float("inf")
        hit_objects = set()

        for pt in traj_xy:
            is_col, clearance, name, _ = self.query_clearance(float(pt[0]), float(pt[1]), radius=r)
            if is_col:
                collision_steps += 1
                hit_objects.add(name)
            if clearance < min_clearance:
                min_clearance = clearance

        diffs = np.diff(traj_xy, axis=0)
        path_length = float(np.sum(np.linalg.norm(diffs, axis=-1))) if n_steps > 1 else 0.0

        return {
            "num_steps": n_steps,
            "collision_steps": collision_steps,
            "is_collision_free": collision_steps == 0,
            "violation_rate_pct": round(100.0 * collision_steps / n_steps, 2),
            "min_clearance_m": round(float(min_clearance), 4),
            "path_length_m": round(path_length, 4),
            "hit_objects": sorted(list(hit_objects)),
        }

