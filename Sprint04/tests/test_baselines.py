# -*- coding: utf-8 -*-
"""
test_baselines.py
Unit tests kiểm chứng các thuật toán Baseline B1, B3, B4, B5 và schema Parquet của Sprint S04.
"""

import os
import sys
import unittest

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    compute_continuous_geodesic_to_goal_zone,
    compute_spl,
    load_s04_config,
    load_scene_episodes,
    CollisionGT,
    ReplicaGSLoader,
    UnicycleSim,
)
from Sprint04.src.align_and_label_replica_v1 import map_replica_v1_class_to_nav  # noqa: E402
from Sprint04.src.baseline_b1_occupancy_astar import OccupancyAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b3_semantic_astar import HardSemanticAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b4_splatnav import SplatNavOrPlanBPlanner  # noqa: E402
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner  # noqa: E402


class TestSprint04Baselines(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_s04_config()
        cls.loader = ReplicaGSLoader()
        cls.gmap = cls.loader.load_scene("room0", use_v1_semantic=True)
        cls.col_gt = CollisionGT("room0", robot_radius=cls.cfg["robot"]["radius_m"])
        cls.episodes = load_scene_episodes("room0", limit=3)

    def _make_sim(self) -> UnicycleSim:
        r = self.cfg["robot"]
        return UnicycleSim(
            dt=r["dt_s"],
            v_max=r["v_max_mps"],
            omega_max=r["omega_max_radps"],
            robot_radius=r["radius_m"],
        )

    def test_01_spl_formula(self):
        self.assertEqual(compute_spl(False, 3.0, 2.0), 0.0)
        self.assertAlmostEqual(compute_spl(True, 4.0, 2.0), 0.5, places=6)
        self.assertAlmostEqual(compute_spl(True, 1.8, 2.0), 1.0, places=6)

    def test_02_b1_occupancy_astar_runs(self):
        planner = OccupancyAStarPlanner(self.gmap)
        res = planner.run_episode(self.episodes[0], self.col_gt, self._make_sim())
        self.assertEqual(res.baseline_id, "B1")
        self.assertGreater(res.num_steps, 1)
        self.assertGreaterEqual(res.spl, 0.0)

    def test_03_b3_hard_semantic_astar_runs(self):
        planner = HardSemanticAStarPlanner(self.gmap)
        res = planner.run_episode(self.episodes[0], self.col_gt, self._make_sim())
        self.assertEqual(res.baseline_id, "B3")
        self.assertGreater(res.num_steps, 1)

    def test_04_b5_geometric_cbf_qp_runs(self):
        planner = GeometricCBFPlanner(self.gmap)
        res = planner.run_episode(self.episodes[0], self.col_gt, self._make_sim())
        self.assertEqual(res.baseline_id, "B5")
        self.assertGreater(res.num_steps, 1)
        self.assertGreaterEqual(res.plan_latency_p50_ms, 0.0)

    def test_05_b4_splatnav_or_plan_b_runs(self):
        planner = SplatNavOrPlanBPlanner(self.gmap)
        res = planner.run_episode(self.episodes[0], self.col_gt, self._make_sim())
        if planner.external_available:
            self.assertEqual(res.baseline_id, "B4")
        else:
            self.assertEqual(res.baseline_id, "B5")
            self.assertEqual(res.planner_status, "b4_unavailable_fallback_to_b5")
        self.assertGreater(res.num_steps, 1)

    def test_06_hm3d_real_scene_baselines_run(self):
        hm3d_gmap = self.loader.load_scene("hm3d_GLAQ4DNUx5U_f0")
        hm3d_col = CollisionGT("hm3d_GLAQ4DNUx5U_f0", robot_radius=self.cfg["robot"]["radius_m"])
        hm3d_ep = load_scene_episodes("hm3d_GLAQ4DNUx5U_f0", limit=1)[0]
        for cls_planner, bid in [
            (OccupancyAStarPlanner, "B1"),
            (HardSemanticAStarPlanner, "B3"),
        ]:
            planner = cls_planner(hm3d_gmap)
            res = planner.run_episode(hm3d_ep, hm3d_col, self._make_sim())
            self.assertEqual(res.baseline_id, bid)
            self.assertEqual(res.scene_name, "hm3d_GLAQ4DNUx5U_f0")

    def test_07_replica_v1_6class_gt_and_b3_uses_semantics(self):
        self.assertEqual(self.gmap.semantic_source, "replica_v1_mesh")
        uniq_classes = sorted(np.unique(self.gmap.sem_labels).tolist())
        self.assertEqual(uniq_classes, [0, 1, 2, 3, 4, 5])
        b1 = OccupancyAStarPlanner(self.gmap)
        b3 = HardSemanticAStarPlanner(self.gmap)
        # B3 phải sinh trường chi phí ngữ nghĩa khác 0 quanh lớp 4 (curtain_plant) & 5 (fragile_electronic)
        self.assertGreater(float(np.max(b3.cell_cost)), 0.0)
        self.assertFalse(np.array_equal(b1.blocked, b3.blocked))

    def test_08_exact_101_mapping_and_continuous_geodesic(self):
        # Kiểm tra so khớp chính xác (không bị lỗi chuỗi con)
        self.assertEqual(map_replica_v1_class_to_nav("tv-stand"), 3)
        self.assertEqual(map_replica_v1_class_to_nav("cupboard"), 3)
        self.assertEqual(map_replica_v1_class_to_nav("mattress"), 3)
        self.assertEqual(map_replica_v1_class_to_nav("stair"), 2)
        self.assertEqual(map_replica_v1_class_to_nav("picture"), 2)
        self.assertEqual(map_replica_v1_class_to_nav("picture", include_picture_in_fragile=True), 5)
        self.assertEqual(map_replica_v1_class_to_nav("mat"), 1)
        self.assertEqual(map_replica_v1_class_to_nav("cup"), 5)
        self.assertEqual(map_replica_v1_class_to_nav("refrigerator"), 3)
        self.assertEqual(map_replica_v1_class_to_nav("major-appliance"), 3)
        # Kiểm tra geodesic liên tục tới biên vùng goal 0.25m nhỏ hơn lưới 8-hướng tới tâm
        ep = self.episodes[0]
        sx, sy, _ = ep["start"]
        gx, gy = ep["goal"]
        geo_zone = compute_continuous_geodesic_to_goal_zone(
            self.col_gt, (sx, sy), (gx, gy), robot_radius=0.25, goal_tolerance_m=0.25
        )
        self.assertGreater(geo_zone, 0.5)
        self.assertLess(geo_zone, float(ep["shortest_path_m"]))

    def test_09_empty_room_geodesic_equals_euclid_minus_goal_tol(self):
        """Test phòng trống, đi thẳng: geodesic tới biên vùng đích phải bằng khoảng cách Euclid trừ 0.25 m."""
        empty_gt = CollisionGT.__new__(CollisionGT)
        empty_gt.scene_name = "synthetic_empty_room"
        empty_gt.robot_radius = 0.25
        empty_gt.gt_mode = "sdf_grid"
        empty_gt.bounds = (-5.0, 10.0, -5.0, 10.0)
        empty_gt._sdf_res = 0.05
        empty_gt._sdf_origin = np.array([-5.0, -5.0], dtype=np.float32)
        empty_gt._sdf_grid = np.full((300, 300), 5.0, dtype=np.float32)
        empty_gt._sdf_nearest_class = np.zeros((300, 300), dtype=np.int32)
        empty_gt._sdf_nearest_cat = np.zeros((300, 300), dtype=np.int32)
        empty_gt._sdf_cat_names = ["floor"]

        # Đường chéo 3-4-5: Euclid = 5.00 m -> geodesic = 5.00 - 0.25 = 4.75 m
        d_diag = compute_continuous_geodesic_to_goal_zone(
            empty_gt, (0.0, 0.0), (3.0, 4.0), robot_radius=0.25, goal_tolerance_m=0.25
        )
        self.assertAlmostEqual(d_diag, 5.0 - 0.25, places=6)

        # Đường thẳng ngang: Euclid = 2.50 m -> geodesic = 2.50 - 0.25 = 2.25 m
        d_horiz = compute_continuous_geodesic_to_goal_zone(
            empty_gt, (1.0, 1.0), (3.5, 1.0), robot_radius=0.25, goal_tolerance_m=0.25
        )
        self.assertAlmostEqual(d_horiz, 2.5 - 0.25, places=6)

        # Đã nằm trong vùng chấp nhận đích (<= 0.25 m) -> geodesic = 0.0 m
        d_inside = compute_continuous_geodesic_to_goal_zone(
            empty_gt, (0.0, 0.0), (0.20, 0.0), robot_radius=0.25, goal_tolerance_m=0.25
        )
        self.assertAlmostEqual(d_inside, 0.0, places=6)


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSprint04Baselines)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
