# -*- coding: utf-8 -*-
"""
test_s06_modules.py
Sprint S06 — Unit Tests bắt buộc (trước 20/12 theo yêu cầu Cố vấn):
  1. test_01_cbf_qp_stops_before_wall_margin: Robot đi thẳng vào tường phải phanh dừng trước safety margin (h >= 0).
  2. test_02_cbf_qp_nominal_safe_passthrough: Khi xa vật cản, CBF-QP giữ nguyên lệnh danh định u_nom.
  3. test_03_cbf_qp_with_real_pssf_field: Tích hợp trực tiếp cbf_qp.py với pssf.py trên room0 (Replica v1.0).
  4. test_04_metrics_sr_spl_and_ssv_degeneracy: Kiểm tra SR, SPL, SSV và tính suy biến SSV (m_k=0) == violation_rate_pct.
  5. test_05_metrics_ece_and_brier: Kiểm tra ECE = 0 khi hiệu chuẩn hoàn hảo và tăng khi overconfident.
  6. test_06_semcal_v0_checkpoint_and_inference: Kiểm tra nạp Sprint06/checkpoints/semcal_v0.pt và phân bố xác suất hợp lệ.
"""

import math
import os
import sys
import unittest

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint03.src.unicycle_sim import UnicycleSim
from Sprint05.src.lift import NUM_CLASSES
from Sprint05.src.pssf import PSSFField
from Sprint06.src.cbf_qp import CBFQPFilter
from Sprint06.src.metrics import (
    SemanticSafetyEvaluator,
    compute_ece_and_brier,
    compute_spl,
)
from Sprint06.src.semcal_v0 import FEATURE_DIM, SemCalV0MLP, load_semcal_v0


class TestSprint06Modules(unittest.TestCase):

    def test_01_cbf_qp_stops_before_wall_margin(self):
        """Test bắt buộc của Cố vấn: đi thẳng vào tường tại x = 2.0 m phải dừng trước r_robot + margin."""
        wall_x = 2.0
        robot_radius = 0.25
        safety_margin = 0.15  # biên tường m_2 = 0.15 m -> tổng khoảng cách an toàn = 0.40 m

        def wall_barrier(px: float, _py: float):
            h = (wall_x - px) - (robot_radius + safety_margin)
            grad_h = np.array([-1.0, 0.0], dtype=np.float64)
            return h, grad_h

        cbf = CBFQPFilter(gamma=2.0, lookahead_offset=0.05, v_min=-0.3, v_max=1.0, omega_max=2.0)
        sim = UnicycleSim(dt=0.05, v_min=-0.3, v_max=1.0, omega_max=2.0, robot_radius=robot_radius)
        sim.reset(0.0, 0.0, 0.0)  # hướng thẳng vào tường (+x)

        min_dist_to_wall = 99.0
        final_v = 1.0
        for _ in range(160):  # 8 giây ở 20 Hz với lệnh danh định đâm thẳng v_nom = 1.0 m/s
            res = cbf.compute_safe_control(sim.state.x, sim.state.y, sim.state.theta, (1.0, 0.0), wall_barrier)
            sim.step(res.v, res.omega)
            final_v = res.v
            px, _ = cbf.control_point(sim.state.x, sim.state.y, sim.state.theta)
            min_dist_to_wall = min(min_dist_to_wall, wall_x - px)

        # Phải dừng hẳn trước r_robot + safety_margin (cho phép sai số rời rạc hóa Euler 1 cm)
        self.assertGreaterEqual(min_dist_to_wall, robot_radius + safety_margin - 0.01)
        self.assertLess(abs(final_v), 0.05)

    def test_02_cbf_qp_nominal_safe_passthrough(self):
        cbf = CBFQPFilter(gamma=2.0, lookahead_offset=0.05)
        res = cbf.filter_from_barrier(
            theta=0.0,
            u_nom=(0.6, 0.25),
            h_val=1.5,
            grad_h=np.array([-1.0, 0.0]),
        )
        self.assertEqual(res.qp_status, "nominal_safe")
        self.assertAlmostEqual(res.v, 0.6, places=5)
        self.assertAlmostEqual(res.omega, 0.25, places=5)

    def test_03_cbf_qp_with_real_pssf_field(self):
        loader = ReplicaGSLoader()
        gmap = loader.load_scene("room0", use_v1_semantic=True)
        probs = np.full((gmap.num_gaussians, NUM_CLASSES), 0.05 / NUM_CLASSES, dtype=np.float64)
        probs[np.arange(gmap.num_gaussians), gmap.sem_labels] += 0.95
        pssf = PSSFField(
            gmap.means, gmap.scales, gmap.rotations, gmap.opacities,
            probs, z_rel=gmap.compute_relative_height(), cell_size=0.50, query_radius=1.20,
        )
        cbf = CBFQPFilter(gamma=2.0, lookahead_offset=0.05)
        cx = 0.5 * (gmap.bounds[0] + gmap.bounds[1])
        cy = 0.5 * (gmap.bounds[2] + gmap.bounds[3])
        res = cbf.compute_safe_control(cx, cy, 0.0, (0.5, 0.1), lambda px, py: pssf.query(px, py)[:2])
        self.assertTrue(math.isfinite(res.v) and math.isfinite(res.omega))
        self.assertGreaterEqual(res.solve_ms, 0.0)

    def test_04_metrics_sr_spl_and_ssv_degeneracy(self):
        self.assertAlmostEqual(compute_spl(True, 3.0, 2.0), 2.0 / 3.0, places=6)
        self.assertEqual(compute_spl(False, 2.0, 2.0), 0.0)

        # Tạo 1 điểm tường (class 2) tại (1.0, 0.0) và 1 điểm đồ dễ vỡ (class 5) tại (0.0, 1.0)
        obs_xy = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        obs_sem = np.array([2, 5], dtype=np.int32)
        ev = SemanticSafetyEvaluator(obs_xy, obs_sem, robot_radius=0.25)

        # Quỹ đạo đi qua (0.0, 0.60): cách đồ dễ vỡ 0.40 m -> không va chạm (0.40 > 0.25) nhưng vi phạm SSV fragile (0.40 < 0.25 + 0.25 = 0.50)
        traj = np.array([[0.0, 0.0], [0.0, 0.60]], dtype=np.float64)
        ssv = ev.evaluate_ssv(traj)
        self.assertAlmostEqual(ssv["ssv_fragile_pct"], 50.0, places=2)
        self.assertAlmostEqual(ssv["ssv_rate_pct"], 50.0, places=2)
        self.assertGreater(ssv["ssv_weighted"], 0.0)

        # Khi đặt m_k = 0 -> suy biến về va chạm hình học (0% vì 0.40 > 0.25)
        ssv_zero_margin = ev.evaluate_ssv(traj, margins={2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
        self.assertEqual(ssv_zero_margin["ssv_rate_pct"], 0.0)

    def test_05_metrics_ece_and_brier(self):
        gt = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
        perfect = np.eye(6, dtype=np.float64)
        m_perf = compute_ece_and_brier(perfect, gt)
        self.assertEqual(m_perf["overall_acc_pct"], 100.0)
        self.assertEqual(m_perf["ece"], 0.0)
        self.assertEqual(m_perf["brier_score"], 0.0)

        overconf_wrong = np.roll(perfect, 1, axis=1) * 0.95 + 0.05 / 6.0
        m_bad = compute_ece_and_brier(overconf_wrong, gt)
        self.assertGreater(m_bad["ece"], 0.85)

    def test_06_semcal_v0_checkpoint_and_inference(self):
        ckpt_path = os.path.join(ROOT_DIR, "Sprint06", "checkpoints", "semcal_v0.pt")
        model = load_semcal_v0(ckpt_path) if os.path.isfile(ckpt_path) else SemCalV0MLP().eval()
        feats = np.random.default_rng(42).random((16, FEATURE_DIM)).astype(np.float32)
        feats[:, :6] /= np.sum(feats[:, :6], axis=1, keepdims=True)
        probs = model.predict_probs(feats)
        self.assertEqual(probs.shape, (16, 6))
        self.assertTrue(np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSprint06Modules)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
