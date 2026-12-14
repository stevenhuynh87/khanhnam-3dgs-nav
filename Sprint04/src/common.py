# -*- coding: utf-8 -*-
"""
common.py
Hạ tầng dùng chung cho Sprint S04:
- Nạp cấu hình chuẩn & kết nối các module Sprint03 (ReplicaGSLoader, UnicycleSim, CollisionGT)
- Biểu diễn lưới 2D (Grid2D), thuật toán A* 8 hướng, rút gọn đường đi (Line-of-Sight)
- Bộ bám quỹ đạo Unicycle (WaypointTracker) và tính chỉ số SPL chuẩn (Anderson et al. 2018)
"""

import os
import sys
import json
import heapq
import math
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
S04_DIR = os.path.join(ROOT_DIR, "Sprint04")

if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import GaussianMap3D, ReplicaGSLoader  # noqa: E402
from Sprint03.src.unicycle_sim import UnicycleSim, wrap_angle  # noqa: E402
from Sprint03.src.collision_gt import CollisionGT  # noqa: E402


def load_s04_config(config_path: Optional[str] = None) -> Dict:
    path = config_path or os.path.join(S04_DIR, "configs", "s04_benchmark.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scene_episodes(scene_name: str, limit: Optional[int] = None) -> List[Dict]:
    ep_path = os.path.join(S03_DIR, "episodes", f"{scene_name}_episodes.json")
    if not os.path.isfile(ep_path):
        raise FileNotFoundError(f"Không tìm thấy tập episode: {ep_path}")
    with open(ep_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    episodes = data["episodes"]
    return episodes[:limit] if limit is not None else episodes


def compute_spl(success: bool, path_length_m: float, shortest_path_m: float) -> float:
    """Tính Success weighted by Path Length (Anderson et al., 2018)."""
    if not success:
        return 0.0
    if shortest_path_m <= 1e-6:
        return 1.0
    denom = max(float(path_length_m), float(shortest_path_m), 1e-6)
    return float(shortest_path_m) / denom


def _trim_polyline_to_goal_circle(
    pts: List[Tuple[float, float]],
    goal_xy: Tuple[float, float],
    goal_tolerance_m: float,
) -> float:
    """Tính độ dài liên tục của đường gấp khúc từ pts[0] đến điểm đầu tiên chạm vùng goal (bán kính goal_tolerance_m)."""
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    r = max(0.0, float(goal_tolerance_m))
    if not pts:
        return 0.0
    if math.hypot(pts[0][0] - gx, pts[0][1] - gy) <= r:
        return 0.0

    total_len = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            continue

        # Giải phương trình |(p0 + t*d) - g|^2 = r^2 cho t in [0, 1]
        fx, fy = x0 - gx, y0 - gy
        a = dx * dx + dy * dy
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - r * r
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            t1 = (-b - sqrt_d) / (2.0 * a)
            t2 = (-b + sqrt_d) / (2.0 * a)
            for t in (t1, t2):
                if 0.0 <= t <= 1.0:
                    return total_len + t * seg_len

        if math.hypot(x1 - gx, y1 - gy) <= r:
            return total_len + seg_len
        total_len += seg_len

    return max(0.0, total_len - r)


def compute_continuous_geodesic_to_goal_zone(
    col_gt: CollisionGT,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    robot_radius: float = 0.25,
    goal_tolerance_m: float = 0.25,
) -> float:
    """
    Tính đường đi ngắn nhất geodesic liên tục (mét) trên không gian tự do của SDF GT (sdf > robot_radius)
    từ tâm start_xy tới biên vùng chấp nhận đích (bán kính goal_tolerance_m quanh goal_xy):
      1. Chạy A* 8 hướng trên lưới free-space (sdf > robot_radius) nối start -> goal.
      2. Rút gọn tầm nhìn thẳng (Line-of-Sight string-pulling) trực tiếp trên CollisionGT liên tục
         để loại bỏ sai số phóng đại octile của lưới 8 hướng.
      3. Cắt chính xác tại giao điểm đầu tiên với hình tròn goal_tolerance_m quanh goal_xy để khớp
         điều kiện dừng của UnicycleSim (tránh path_length_m < shortest_path_m và SPL == SR giả).
    """
    sx, sy = float(start_xy[0]), float(start_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    euclid = math.hypot(gx - sx, gy - sy)
    if euclid <= goal_tolerance_m:
        return 0.0

    # Nếu đoạn thẳng start -> goal hoàn toàn tự do trên CollisionGT liên tục
    n_los = max(25, int(math.ceil(euclid / 0.02)) + 2)
    if not col_gt.check_segment_collision((sx, sy), (gx, gy), radius=robot_radius, num_samples=n_los):
        return max(0.0, euclid - goal_tolerance_m)

    if col_gt.gt_mode != "sdf_grid":
        return max(0.0, euclid - goal_tolerance_m)

    sdf = col_gt._sdf_grid
    res = float(col_gt._sdf_res)
    ox, oy = float(col_gt._sdf_origin[0]), float(col_gt._sdf_origin[1])
    h, w = sdf.shape
    free = sdf > robot_radius

    s_ix = int(np.clip(round((sx - ox) / res - 0.5), 0, w - 1))
    s_iy = int(np.clip(round((sy - oy) / res - 0.5), 0, h - 1))
    g_ix = int(np.clip(round((gx - ox) / res - 0.5), 0, w - 1))
    g_iy = int(np.clip(round((gy - oy) / res - 0.5), 0, h - 1))

    if not free[s_iy, s_ix] or not free[g_iy, g_ix]:
        return max(0.0, euclid - goal_tolerance_m)

    nbrs = [
        (1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
        (1, 1, res * math.sqrt(2.0)), (1, -1, res * math.sqrt(2.0)),
        (-1, 1, res * math.sqrt(2.0)), (-1, -1, res * math.sqrt(2.0)),
    ]
    g_score = {(s_ix, s_iy): 0.0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq = [(math.hypot(g_ix - s_ix, g_iy - s_iy) * res, 0.0, s_ix, s_iy)]
    visited = set()

    found = False
    while pq:
        _, g_val, cx, cy = heapq.heappop(pq)
        if (cx, cy) in visited:
            continue
        visited.add((cx, cy))
        if cx == g_ix and cy == g_iy:
            found = True
            break
        for dx, dy, step_cost in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and (nx, ny) not in visited:
                ng = g_val + step_cost
                if ng < g_score.get((nx, ny), 1e9):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    heapq.heappush(pq, (ng + math.hypot(g_ix - nx, g_iy - ny) * res, ng, nx, ny))

    if not found:
        return max(0.0, euclid - goal_tolerance_m)

    cells = [(g_ix, g_iy)]
    cur = (g_ix, g_iy)
    while cur in came_from:
        cur = came_from[cur]
        cells.append(cur)
    cells.reverse()

    pts = [(ox + (ix + 0.5) * res, oy + (iy + 0.5) * res) for ix, iy in cells]
    pts[0] = (sx, sy)
    pts[-1] = (gx, gy)

    # Line-of-Sight string-pulling trực tiếp trên CollisionGT liên tục
    pulled = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1:
            seg_d = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            n_s = max(12, int(math.ceil(seg_d / 0.025)) + 2)
            if not col_gt.check_segment_collision(pts[i], pts[j], radius=robot_radius, num_samples=n_s):
                break
            j -= 1
        pulled.append(pts[j])
        i = j

    return _trim_polyline_to_goal_circle(pulled, (gx, gy), goal_tolerance_m)


@dataclass
class EpisodeResult:
    baseline_id: str
    baseline_name: str
    scene_name: str
    episode_id: str
    success: bool
    goal_reached: bool
    is_collision_free: bool
    spl: float
    path_length_m: float
    shortest_path_m: float
    shortest_path_s03_grid_m: float
    collision_steps: int
    violation_rate_pct: float
    min_clearance_m: float
    num_steps: int
    sim_time_s: float
    plan_latency_p50_ms: float
    plan_latency_p95_ms: float
    plan_latency_p99_ms: float
    planner_status: str = "ok"

    def to_dict(self) -> Dict:
        return asdict(self)


class Grid2D:
    """Lưới bản đồ 2D phục vụ lập kế hoạch A* (B1 Occupancy & B3 Semantic Costmap)."""

    def __init__(self, bounds: Tuple[float, float, float, float], resolution: float = 0.05):
        self.xmin, self.xmax, self.ymin, self.ymax = [float(v) for v in bounds]
        self.resolution = float(resolution)
        self.width = int(math.ceil((self.xmax - self.xmin) / self.resolution))
        self.height = int(math.ceil((self.ymax - self.ymin) / self.resolution))

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(math.floor((x - self.xmin) / self.resolution), 0, self.width - 1))
        iy = int(np.clip(math.floor((y - self.ymin) / self.resolution), 0, self.height - 1))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        x = self.xmin + (ix + 0.5) * self.resolution
        y = self.ymin + (iy + 0.5) * self.resolution
        return float(x), float(y)

    def inflate_mask(self, occ_mask: np.ndarray, radius_m: float) -> np.ndarray:
        """Nở chướng ngại vật trên lưới bằng phần tử cấu trúc hình đĩa."""
        r_cells = max(1, int(math.ceil(radius_m / self.resolution)))
        yy, xx = np.ogrid[-r_cells : r_cells + 1, -r_cells : r_cells + 1]
        disk = (xx * xx + yy * yy) <= (r_cells * r_cells)
        return binary_dilation(occ_mask, structure=disk)

    def _find_nearest_free(self, blocked: np.ndarray, ix: int, iy: int, max_r: int = 8) -> Tuple[int, int]:
        if not blocked[iy, ix]:
            return ix, iy
        for r in range(1, max_r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height and not blocked[ny, nx]:
                        return nx, ny
        return ix, iy

    def astar_search(
        self,
        blocked: np.ndarray,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        cell_cost: Optional[np.ndarray] = None,
    ) -> Optional[List[Tuple[float, float]]]:
        """Tìm đường A* 8 hướng từ start_xy đến goal_xy trên lưới 2D."""
        sx, sy = self._find_nearest_free(blocked, *self.world_to_grid(*start_xy))
        gx, gy = self._find_nearest_free(blocked, *self.world_to_grid(*goal_xy))

        if blocked[sy, sx] or blocked[gy, gx]:
            return None

        if (sx, sy) == (gx, gy):
            return [start_xy, goal_xy]

        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
        ]

        g_score = np.full((self.height, self.width), np.inf, dtype=np.float64)
        g_score[sy, sx] = 0.0
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}

        h0 = math.hypot(gx - sx, gy - sy)
        open_heap: List[Tuple[float, float, int, int]] = [(h0, 0.0, sx, sy)]
        closed = np.zeros((self.height, self.width), dtype=bool)

        while open_heap:
            _, g_cur, cx, cy = heapq.heappop(open_heap)
            if closed[cy, cx]:
                continue
            if (cx, cy) == (gx, gy):
                path_cells = [(cx, cy)]
                while (cx, cy) in came_from:
                    cx, cy = came_from[(cx, cy)]
                    path_cells.append((cx, cy))
                path_cells.reverse()
                pts = [self.grid_to_world(ix, iy) for ix, iy in path_cells]
                pts[0] = (float(start_xy[0]), float(start_xy[1]))
                pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))
                return self.shortcut_path(blocked, pts, cell_cost=cell_cost)

            closed[cy, cx] = True
            for dx, dy, step_len in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                if blocked[ny, nx] or closed[ny, nx]:
                    continue
                # Tránh cắt góc xuyên vật cản chéo
                if dx != 0 and dy != 0 and (blocked[cy, nx] or blocked[ny, cx]):
                    continue

                extra = float(cell_cost[ny, nx]) if cell_cost is not None else 0.0
                tentative_g = g_cur + step_len * (1.0 + extra)
                if tentative_g < g_score[ny, nx]:
                    g_score[ny, nx] = tentative_g
                    came_from[(nx, ny)] = (cx, cy)
                    f_val = tentative_g + math.hypot(gx - nx, gy - ny)
                    heapq.heappush(open_heap, (f_val, tentative_g, nx, ny))

        return None

    def line_of_sight_free(
        self,
        blocked: np.ndarray,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        cell_cost: Optional[np.ndarray] = None,
        max_cost: float = 0.25,
    ) -> bool:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        n_samples = max(2, int(math.ceil(dist / (0.5 * self.resolution))))
        for a in np.linspace(0.0, 1.0, n_samples):
            x = p1[0] * (1.0 - a) + p2[0] * a
            y = p1[1] * (1.0 - a) + p2[1] * a
            ix, iy = self.world_to_grid(x, y)
            if blocked[iy, ix]:
                return False
            if cell_cost is not None and cell_cost[iy, ix] > max_cost:
                return False
        return True

    def shortcut_path(
        self,
        blocked: np.ndarray,
        waypoints: List[Tuple[float, float]],
        cell_cost: Optional[np.ndarray] = None,
    ) -> List[Tuple[float, float]]:
        """Rút gọn đường đi A* bằng kiểm tra tầm nhìn thẳng (Line-of-Sight)."""
        if len(waypoints) <= 2:
            return waypoints
        simplified = [waypoints[0]]
        i = 0
        while i < len(waypoints) - 1:
            j = len(waypoints) - 1
            while j > i + 1:
                if self.line_of_sight_free(blocked, waypoints[i], waypoints[j], cell_cost=cell_cost):
                    break
                j -= 1
            simplified.append(waypoints[j])
            i = j
        return simplified


def slice_gaussians_for_navigation(
    gmap: GaussianMap3D,
    z_min: float = 0.15,
    z_max: float = 1.30,
    opacity_threshold: float = 0.20,
    max_splat_radius: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lọc các hạt Gaussian nằm trong dải chiều cao thân robot [z_min, z_max] tính từ mặt phẳng sàn
    (hỗ trợ cả mặt sàn ngang z_floor lẫn mặt sàn nghiêng floor_plane_abc như room2) và đủ độ mờ.
    Dùng bán kính hiệu dụng 2D sqrt(scale_x * scale_y) giới hạn bởi max_splat_radius để tránh
    các hạt anisotropic mảnh trải dọc tường trên 3DGS thật bị phồng thành hình vuông cản lối.
    Returns:
        xy: (M, 2) tọa độ tâm Gaussian
        radii: (M,) bán kính hình chiếu 2D hiệu dụng (m)
        sem_labels: (M,) nhãn ngữ nghĩa (chỉ dùng cho baseline có ngữ nghĩa như B3)
    """
    z_rel = gmap.compute_relative_height()
    mask = (
        (z_rel >= z_min)
        & (z_rel <= z_max)
        & (gmap.opacities > opacity_threshold)
    )
    xy = gmap.means[mask, :2].astype(np.float64)
    geom_r = np.sqrt(np.maximum(gmap.scales[mask, 0], 1e-6) * np.maximum(gmap.scales[mask, 1], 1e-6))
    radii = np.clip(geom_r, 0.005, max_splat_radius).astype(np.float64)
    sem = gmap.sem_labels[mask].astype(np.int32)
    return xy, radii, sem


def rasterize_gaussians_to_mask(
    grid: Grid2D,
    xy: np.ndarray,
    radii: np.ndarray,
    selected_mask: Optional[np.ndarray] = None,
    min_count: int = 2,
) -> np.ndarray:
    """Chiếu các hạt Gaussian lên mặt nạ lưới 2D (lọc nhiễu floater đơn lẻ bằng min_count)."""
    occ = np.zeros((grid.height, grid.width), dtype=bool)
    if selected_mask is not None:
        xy = xy[selected_mask]
        radii = radii[selected_mask]
    if len(xy) == 0:
        return occ

    ix = np.clip(np.floor((xy[:, 0] - grid.xmin) / grid.resolution).astype(np.int32), 0, grid.width - 1)
    iy = np.clip(np.floor((xy[:, 1] - grid.ymin) / grid.resolution).astype(np.int32), 0, grid.height - 1)
    cnt = np.zeros((grid.height, grid.width), dtype=np.int32)
    np.add.at(cnt, (iy, ix), 1)
    eff_min = min_count if len(xy) >= 500 else 1
    occ = cnt >= eff_min
    return occ


class WaypointTracker:
    """Bộ bám danh sách waypoint cho UnicycleSim ở 20 Hz."""

    def __init__(self, waypoints: List[Tuple[float, float]], lookahead_m: float = 0.35):
        self.waypoints = waypoints
        self.lookahead_m = float(lookahead_m)
        self.idx = 0

    def get_target_and_control(self, sim: UnicycleSim) -> Tuple[float, float]:
        x, y, th = sim.state.x, sim.state.y, sim.state.theta
        while self.idx < len(self.waypoints) - 1:
            wx, wy = self.waypoints[self.idx]
            nx, ny = self.waypoints[self.idx + 1]
            if math.hypot(wx - x, wy - y) <= self.lookahead_m:
                self.idx += 1
                continue
            # Nếu robot đã vượt qua mặt phẳng vuông góc tại waypoint hiện tại hướng về waypoint kế tiếp
            seg_dx, seg_dy = nx - wx, ny - wy
            seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
            if seg_len2 > 1e-6:
                proj = ((x - wx) * seg_dx + (y - wy) * seg_dy) / seg_len2
                if proj > 0.0 and math.hypot(nx - x, ny - y) < math.hypot(nx - wx, ny - wy) + 0.15:
                    self.idx += 1
                    continue
            break

        tx, ty = self.waypoints[min(self.idx, len(self.waypoints) - 1)]
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return 0.0, 0.0

        desired_th = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_th - th)
        # Xoay tại chỗ nếu lệch hướng quá lớn (> 75 độ) để bám quỹ đạo hẹp chính xác
        if abs(heading_err) > 1.30:
            v_cmd = 0.05
            w_cmd = 2.0 * np.sign(heading_err)
        else:
            v_cmd = min(sim.v_max, max(0.15, 1.1 * dist) * max(0.15, math.cos(heading_err)))
            w_cmd = 2.4 * heading_err
        return sim.clamp_control(v_cmd, w_cmd)


def run_closed_loop_episode(
    baseline_id: str,
    baseline_name: str,
    episode: Dict,
    col_gt: CollisionGT,
    sim: UnicycleSim,
    control_fn,
    setup_time_ms: float = 0.0,
    planner_status: str = "ok",
) -> EpisodeResult:
    """Chạy mô phỏng khép kín một episode trên UnicycleSim và đánh giá bằng CollisionGT."""
    sx, sy, stheta = episode["start"]
    gx, gy = episode["goal"]
    max_steps = int(episode.get("max_steps", 400))
    goal_tol = float(episode.get("goal_tolerance_m", 0.25))
    shortest_path_s03_grid_m = float(episode.get("shortest_path_m", episode["euclidean_dist_m"]))
    # Tính lại geodesic liên tục (string-pulled trên SDF GT) tới biên vùng goal_tolerance_m
    shortest_path_m = compute_continuous_geodesic_to_goal_zone(
        col_gt,
        (float(sx), float(sy)),
        (float(gx), float(gy)),
        robot_radius=sim.robot_radius,
        goal_tolerance_m=goal_tol,
    )

    sim.reset(sx, sy, stheta)
    step_latencies_ms: List[float] = []
    goal_reached = False

    for step_idx in range(max_steps):
        if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
            goal_reached = True
            break

        t0 = time.perf_counter()
        v_cmd, w_cmd = control_fn(sim, step_idx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step_idx == 0 and setup_time_ms > 0.0:
            step_latencies_ms.append(dt_ms + setup_time_ms)
        else:
            step_latencies_ms.append(dt_ms)

        sim.step(v_cmd, w_cmd)

    if math.hypot(gx - sim.state.x, gy - sim.state.y) <= goal_tol:
        goal_reached = True

    traj_xy = sim.get_trajectory_xy()
    eval_metrics = col_gt.evaluate_trajectory(traj_xy, radius=sim.robot_radius)
    is_collision_free = bool(eval_metrics["is_collision_free"])
    success = bool(goal_reached and is_collision_free)
    path_length_m = float(eval_metrics["path_length_m"])
    spl = compute_spl(success, path_length_m, shortest_path_m)

    if step_latencies_ms:
        lat_arr = np.asarray(step_latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(lat_arr, 50))
        p95 = float(np.percentile(lat_arr, 95))
        p99 = float(np.percentile(lat_arr, 99))
    else:
        p50 = p95 = p99 = float(setup_time_ms)

    return EpisodeResult(
        baseline_id=baseline_id,
        baseline_name=baseline_name,
        scene_name=episode["scene_name"],
        episode_id=episode["episode_id"],
        success=success,
        goal_reached=goal_reached,
        is_collision_free=is_collision_free,
        spl=round(spl, 4),
        path_length_m=round(path_length_m, 4),
        shortest_path_m=round(shortest_path_m, 4),
        shortest_path_s03_grid_m=round(shortest_path_s03_grid_m, 4),
        collision_steps=int(eval_metrics["collision_steps"]),
        violation_rate_pct=float(eval_metrics["violation_rate_pct"]),
        min_clearance_m=float(eval_metrics["min_clearance_m"]),
        num_steps=int(eval_metrics["num_steps"]),
        sim_time_s=round(float(sim.state.t), 3),
        plan_latency_p50_ms=round(p50, 4),
        plan_latency_p95_ms=round(p95, 4),
        plan_latency_p99_ms=round(p99, 4),
        planner_status=planner_status,
    )
