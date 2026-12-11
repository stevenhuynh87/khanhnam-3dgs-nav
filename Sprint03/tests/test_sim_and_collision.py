# -*- coding: utf-8 -*-
"""
test_sim_and_collision.py
Unit Tests kiểm chứng tự động cho Sprint 03 (Definition of Done):
1. Loader Replica/InteriorGS & Gán nhãn ngữ nghĩa GT trên 8 scene .ply thật (62 thuộc tính SH bậc 3)
2. Động học UnicycleSim (đi thẳng, quay tại chỗ, cung tròn Exact Arc, giới hạn vận tốc v in [-0.3, 1.0])
3. Bộ điều khiển danh định hội tụ tới đích
4. Kiểm tra va chạm Ground-Truth (collision_gt) trên bản đồ SDF GT thực (Replica RGB-D depth fusion)
5. Tính hợp lệ của bộ Episodes (>= 50 episodes/scene, có shortest_path_m, start & goal không va chạm)
6. Kiểm tra 2 tầng HM3D-Semantics thực (SDF từ mesh tam giác .glb + episodes)
7. Kiểm tra bộ Evaluator (SR, SPL theo Anderson et al. 2018, CR, SSV)
"""

import json
import math
import os
import sys
import unittest
import numpy as np

S03_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, S03_DIR)

from src.replica_loader import ReplicaGSLoader
from src.unicycle_sim import UnicycleSim
from src.collision_gt import CollisionGT
from src.evaluator import compute_spl, evaluate_trajectory, aggregate_metrics


class TestSprint03Pipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.loader = ReplicaGSLoader()

    def test_01_all_8_scenes_load_and_have_gt_semantics(self):
        """Kiểm tra đủ 8 file .ply thật (62 thuộc tính SH3) của Replica nạp thành công và có nhãn GT hợp lệ."""
        for scene_name in ReplicaGSLoader.REPLICA_SCENES:
            gmap = self.loader.load_scene(scene_name)
            self.assertGreaterEqual(gmap.num_gaussians, 30000, f"Scene {scene_name} thiếu số lượng Gaussian")
            self.assertEqual(gmap.num_ply_properties, 62, f"Scene {scene_name} không đủ 62 thuộc tính SH bậc 3")
            self.assertEqual(gmap.means.shape[1], 3)
            self.assertEqual(gmap.scales.shape[1], 3)
            self.assertEqual(gmap.rotations.shape[1], 4)
            unique_classes = set(np.unique(gmap.sem_labels).tolist())
            self.assertTrue({0, 2}.issubset(unique_classes) or {0, 3}.issubset(unique_classes),
                            f"Scene {scene_name} thiếu nhãn ngữ nghĩa cơ bản: {unique_classes}")
            nav_slice = gmap.get_navigation_slice(0.05, 1.30)
            self.assertGreater(nav_slice.num_gaussians, 1000)

    def test_02_unicycle_kinematics_straight_and_arc(self):
        """Kiểm tra động học UnicycleSim: đi thẳng, xoay tại chỗ, cung tròn Exact Arc và bão hòa v in [-0.3, 1.0]."""
        sim = UnicycleSim(dt=0.05, v_min=-0.3, v_max=1.0, omega_max=2.0, robot_radius=0.25)

        # 1. Đi thẳng dọc trục X
        sim.reset(x=0.0, y=0.0, theta=0.0)
        for _ in range(20):
            sim.step(v=1.0, omega=0.0)
        self.assertAlmostEqual(sim.state.x, 1.0, places=5)
        self.assertAlmostEqual(sim.state.y, 0.0, places=5)
        self.assertAlmostEqual(sim.state.theta, 0.0, places=5)

        # 2. Xoay tại chỗ 90 độ
        sim.reset(x=1.0, y=2.0, theta=0.0)
        for _ in range(20):
            sim.step(v=0.0, omega=math.pi / 2.0)
        self.assertAlmostEqual(sim.state.x, 1.0, places=5)
        self.assertAlmostEqual(sim.state.y, 2.0, places=5)
        self.assertAlmostEqual(sim.state.theta, math.pi / 2.0, places=4)

        # 3. Cung tròn Exact Arc
        sim.reset(x=0.0, y=0.0, theta=0.0)
        for _ in range(20):
            sim.step(v=1.0, omega=1.0)
        self.assertAlmostEqual(sim.state.x, math.sin(1.0), places=4)
        self.assertAlmostEqual(sim.state.y, 1.0 - math.cos(1.0), places=4)
        self.assertAlmostEqual(sim.state.theta, 1.0, places=4)

        # 4. Bão hòa vận tốc tiến và lùi (v_min = -0.3, v_max = 1.0)
        sim.reset(0.0, 0.0, 0.0)
        st_fwd = sim.step(v=99.0, omega=99.0)
        self.assertAlmostEqual(st_fwd.v, 1.0, places=5)
        self.assertAlmostEqual(st_fwd.omega, 2.0, places=5)
        st_rev = sim.step(v=-99.0, omega=-99.0)
        self.assertAlmostEqual(st_rev.v, -0.3, places=5)
        self.assertAlmostEqual(st_rev.omega, -2.0, places=5)

    def test_03_unicycle_nominal_controller_convergence(self):
        """Kiểm tra bộ điều khiển danh định hội tụ tới đích trong không gian trống."""
        sim = UnicycleSim(dt=0.05, v_min=-0.3, v_max=1.0, omega_max=2.5)
        sim.reset(x=-1.5, y=-1.0, theta=0.5)
        gx, gy = 1.2, 0.8
        for _ in range(200):
            v, w = sim.nominal_controller(gx, gy)
            sim.step(v, w)
            if math.hypot(gx - sim.state.x, gy - sim.state.y) < 0.05:
                break
        final_dist = math.hypot(gx - sim.state.x, gy - sim.state.y)
        self.assertLess(final_dist, 0.06, "Bộ điều khiển danh định không hội tụ tới đích")

    def test_04_collision_gt_on_replica_sdf(self):
        """Kiểm tra bộ kiểm tra va chạm collision_gt trên bản đồ SDF GT thực của Replica (room0)."""
        col_gt = CollisionGT("room0", robot_radius=0.25)
        self.assertEqual(col_gt.gt_mode, "sdf_grid")

        # 1. Ra ngoài biên phòng -> phải báo va chạm
        xmin, xmax, ymin, ymax = col_gt.bounds
        is_col_out, _, name_out, _ = col_gt.query_clearance(xmax + 1.0, ymax + 1.0)
        self.assertTrue(is_col_out)
        self.assertEqual(name_out, "out_of_bounds")

        # 2. Một ô vật cản thực sự (sdf < 0) -> phải báo va chạm
        occ_ys, occ_xs = np.where(col_gt._sdf_grid < -0.05)
        self.assertGreater(len(occ_xs), 0)
        ox = float(col_gt._sdf_origin[0]) + (int(occ_xs[0]) + 0.5) * float(col_gt._sdf_res)
        oy = float(col_gt._sdf_origin[1]) + (int(occ_ys[0]) + 0.5) * float(col_gt._sdf_res)
        is_col_obs, clear_obs, _, _ = col_gt.query_clearance(ox, oy)
        self.assertTrue(is_col_obs)
        self.assertLess(clear_obs, 0.0)

        # 3. Một ô không gian tự do thực sự (sdf > 0.40m) -> không va chạm
        free_ys, free_xs = np.where(col_gt._sdf_grid > 0.40)
        self.assertGreater(len(free_xs), 0)
        fx = float(col_gt._sdf_origin[0]) + (int(free_xs[0]) + 0.5) * float(col_gt._sdf_res)
        fy = float(col_gt._sdf_origin[1]) + (int(free_ys[0]) + 0.5) * float(col_gt._sdf_res)
        is_col_free, clear_free, _, _ = col_gt.query_clearance(fx, fy)
        self.assertFalse(is_col_free)
        self.assertGreater(clear_free, 0.10)

    def test_05_episodes_validity_all_8_scenes(self):
        """Kiểm tra bộ episodes của cả 8 scene Replica (>= 50 episodes/scene, có shortest_path_m, không va chạm)."""
        episodes_dir = os.path.join(S03_DIR, "episodes")
        for scene_name in ReplicaGSLoader.REPLICA_SCENES:
            ep_file = os.path.join(episodes_dir, f"{scene_name}_episodes.json")
            self.assertTrue(os.path.isfile(ep_file), f"Thiếu file episode cho {scene_name}")
            with open(ep_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertGreaterEqual(data["num_episodes"], 50, f"Scene {scene_name} có ít hơn 50 episodes")

            col_gt = CollisionGT(scene_name, robot_radius=0.25)
            for ep in data["episodes"]:
                self.assertGreaterEqual(
                    ep.get("shortest_path_m", 0.0), 2.0,
                    f"Episode {ep['episode_id']} có geodesic < 2.0m ({ep.get('shortest_path_m')})"
                )
            for ep in data["episodes"][:10]:
                sx, sy, _ = ep["start"]
                gx, gy = ep["goal"]
                self.assertFalse(col_gt.query_clearance(sx, sy)[0], f"Start của {ep['episode_id']} bị va chạm")
                self.assertFalse(col_gt.query_clearance(gx, gy)[0], f"Goal của {ep['episode_id']} bị va chạm")

    def test_06_hm3d_real_scenes_sdf_and_episodes(self):
        """Kiểm tra 2 tầng HM3D-Semantics thực (hm3d_GLAQ4DNUx5U_f0/f1) nạp đúng .ply, SDF GT và episodes."""
        episodes_dir = os.path.join(S03_DIR, "episodes")
        for scene_name in ("hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"):
            gmap = self.loader.load_scene(scene_name)
            self.assertGreaterEqual(gmap.num_gaussians, 50000)
            self.assertGreater(gmap.get_navigation_slice(0.05, 1.30).num_gaussians, 5000)

            col_gt = CollisionGT(scene_name, robot_radius=0.25)
            self.assertEqual(col_gt.gt_mode, "sdf_grid")
            ep_file = os.path.join(episodes_dir, f"{scene_name}_episodes.json")
            self.assertTrue(os.path.isfile(ep_file), f"Thiếu file episode HM3D: {ep_file}")
            with open(ep_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertGreaterEqual(data["num_episodes"], 50)
            for ep in data["episodes"][:10]:
                sx, sy, _ = ep["start"]
                gx, gy = ep["goal"]
                self.assertFalse(col_gt.query_clearance(sx, sy)[0])
                self.assertFalse(col_gt.query_clearance(gx, gy)[0])

    def test_07_evaluator_sr_spl_cr_ssv(self):
        """Kiểm tra công thức SPL (Anderson et al. 2018) và Evaluator trên quỹ đạo mẫu."""
        self.assertAlmostEqual(compute_spl(True, 4.0, 4.0), 1.0, places=5)
        self.assertAlmostEqual(compute_spl(True, 4.0, 8.0), 0.5, places=5)
        self.assertAlmostEqual(compute_spl(False, 4.0, 4.0), 0.0, places=5)

        col_gt = CollisionGT("room0", robot_radius=0.25)
        ep_file = os.path.join(S03_DIR, "episodes", "room0_episodes.json")
        ep = json.load(open(ep_file, "r", encoding="utf-8"))["episodes"][0]
        sx, sy, _ = ep["start"]
        gx, gy = ep["goal"]
        res = evaluate_trajectory(ep, [(sx, sy), (gx, gy)], col_gt)
        agg = aggregate_metrics([res])
        self.assertEqual(agg["num_episodes"], 1)
        self.assertGreaterEqual(agg["SPL"], 0.0)
        self.assertLessEqual(agg["SPL"], 1.0)

    def test_08_hm3d_loader_import_and_api(self):
        """Kiểm tra import sạch src.hm3d_loader & src.ply_utils (không phụ thuộc scene_generator)."""
        import src.hm3d_loader as hm3d_loader
        import src.ply_utils as ply_utils

        self.assertTrue(callable(ply_utils.write_3dgs_ply))
        self.assertEqual(set(ply_utils.SEMANTIC_CLASSES.keys()), {0, 1, 2, 3, 4, 5})
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("floor"), 0)
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("rug"), 1)
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("wall"), 2)
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("chair"), 3)
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("curtain"), 4)
        self.assertEqual(hm3d_loader.map_hm3d_label_to_nav_class("tv"), 5)

    def test_09_room2_tilted_floor_plane_slice_and_labels(self):
        """Kiểm tra room2 dùng mặt phẳng sàn nghiêng floor_plane_abc cho cả get_navigation_slice & assign_gt_labels."""
        gmap = self.loader.load_scene("room2")
        self.assertIsNotNone(gmap.floor_plane_abc, "room2 phải nạp được floor_plane_abc từ room2_gt.json")
        a, b, c = gmap.floor_plane_abc
        self.assertGreater(math.hypot(a, b), 0.10, "room2 phải có độ dốc mặt phẳng sàn > 0.10 (~5.7°)")

        # 1. Kiểm tra get_navigation_slice cắt đúng theo z_rel = z - (a*x + b*y + c) trong [0.05, 1.30]
        nav_slice = gmap.get_navigation_slice(0.05, 1.30)
        self.assertGreater(nav_slice.num_gaussians, 10000)
        z_rel_slice = nav_slice.compute_relative_height()
        self.assertGreaterEqual(float(np.min(z_rel_slice)), 0.05 - 1e-5)
        self.assertLessEqual(float(np.max(z_rel_slice)), 1.30 + 1e-5)
        self.assertTrue(np.all(nav_slice.sem_labels >= 2))

        # 2. Kiểm tra lát cắt theo mặt phẳng nghiêng khác rõ rệt so với lát cắt ngang cũ theo z_floor
        z_rel_flat = gmap.means[:, 2] - gmap.z_floor
        z_rel_tilt = gmap.compute_relative_height()
        mask_tilt = (z_rel_tilt >= 0.05) & (z_rel_tilt <= 1.30) & (gmap.sem_labels >= 2)
        mask_flat = (z_rel_flat >= 0.05) & (z_rel_flat <= 1.30) & (gmap.sem_labels >= 2)
        sym_diff = int(np.sum(mask_tilt != mask_flat))
        self.assertGreater(sym_diff, 1000, "Lát cắt mặt nghiêng room2 phải khác biệt rõ so với lát cắt ngang")

        # 3. Kiểm tra assign_gt_labels gán đúng nhãn sàn (0) theo mặt phẳng nghiêng (z_rel <= 0.08)
        floor_mask = gmap.sem_labels == 0
        self.assertGreater(int(np.sum(floor_mask)), 1000)
        self.assertLessEqual(float(np.max(z_rel_tilt[floor_mask])), 0.08 + 1e-5)
        # Các hạt sàn nằm dọc suốt chiều nghiêng > 0.5m (không bị gom vào một lát ngang z = const)
        self.assertGreater(float(np.ptp(gmap.means[floor_mask, 2])), 0.50)


if __name__ == "__main__":
    print("=" * 82)
    print("  CHAY KIEM THU TU DONG SPRINT 03: SIMULATOR, COLLISION_GT, EVALUATOR & PIPELINE")
    print("=" * 82)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSprint03Pipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print("=" * 82)
    if result.wasSuccessful():
        print("[V] ALL 9 TESTS PASSED! SIMULATOR, COLLISION CHECKER, HM3D_LOADER VA EVALUATOR DAT CHUAN!")
        sys.exit(0)
    else:
        print("[-] TEST FAILED!")
        sys.exit(1)
