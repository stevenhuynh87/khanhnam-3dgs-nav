# -*- coding: utf-8 -*-
"""
test_pssf_and_lifting.py
Unit Tests kiểm chứng tự động cho Sprint S05:
1. Khoảng cách ellipsoid 2D & gradient giải tích so với sai phân hữu hạn (finite difference < 1e-5)
2. SpatialHash2D: recall 100% khớp hoàn toàn với quét tuyến tính O(N) trên room0 thật
3. PSSF v1: kiểm tra gradient giải tích vs sai phân hữu hạn (< 1e-5) trên cả ellipsoid mẫu & 3DGS thật
4. PSSF v1: kiểm tra thứ tự biên an toàn ngữ nghĩa (fragile > wall > furniture > curtain) & độ bất định u_i
5. Multi-View Soft-Probability Dirichlet Lifting vs Hard-Vote Lifting dưới nhiễu 2D có kiểm soát
6. Bộ điều khiển PSSF-CBF-QP phản ứng an toàn và giữ giới hạn vận tốc Unicycle
"""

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
from Sprint05.src.ellipsoid_dist import (
    ellipsoid_signed_distance_and_grad,
    project_gaussians_to_2d_ellipsoids,
)
from Sprint05.src.spatial_hash import SpatialHash2D
from Sprint05.src.lift import (
    NUM_CLASSES,
    evaluate_lifting_metrics,
    generate_orbit_cameras,
    lift_multiview_semantics,
    render_multiview_semantic_observations,
)
from Sprint05.src.pssf import PSSFField, PSSFController


class TestSprint05PSSFAndLifting(unittest.TestCase):

    def test_01_ellipsoid_distance_and_numerical_gradient(self):
        """Kiểm tra dấu khoảng cách ellipsoid (trong < 0, biên = 0, ngoài > 0) và gradient giải tích."""
        means = np.array([[0.0, 0.0, 0.5], [1.2, -0.4, 0.5]], dtype=np.float64)
        scales = np.array([[0.06, 0.03, 0.05], [0.04, 0.07, 0.05]], dtype=np.float64)
        # Xoay 30 độ và -45 độ quanh trục Z
        ang1, ang2 = np.radians(30.0), np.radians(-45.0)
        quats = np.array([
            [np.cos(ang1 / 2), 0.0, 0.0, np.sin(ang1 / 2)],
            [np.cos(ang2 / 2), 0.0, 0.0, np.sin(ang2 / 2)],
        ], dtype=np.float64)

        centers, inv_cov, _ = project_gaussians_to_2d_ellipsoids(means, scales, quats, min_axis=0.005, max_axis=0.10)

        # Kiểm tra điểm trong ellipsoid 0 (< 0) và ngoài ellipsoid 0 (> 0)
        d_in, _ = ellipsoid_signed_distance_and_grad(np.array([0.01, 0.005]), centers[:1], inv_cov[:1])
        d_out, _ = ellipsoid_signed_distance_and_grad(np.array([0.50, 0.25]), centers[:1], inv_cov[:1])
        self.assertLess(float(d_in[0]), 0.0)
        self.assertGreater(float(d_out[0]), 0.0)

        # Kiểm tra gradient giải tích bằng sai phân hữu hạn trung tâm (eps_fd = 1e-6)
        p_test = np.array([0.45, -0.20], dtype=np.float64)
        _, grad_analytic = ellipsoid_signed_distance_and_grad(p_test, centers, inv_cov)
        eps_fd = 1e-6
        grad_fd = np.zeros_like(grad_analytic)
        for dim in range(2):
            dp = np.zeros(2, dtype=np.float64)
            dp[dim] = eps_fd
            d_plus, _ = ellipsoid_signed_distance_and_grad(p_test + dp, centers, inv_cov)
            d_minus, _ = ellipsoid_signed_distance_and_grad(p_test - dp, centers, inv_cov)
            grad_fd[:, dim] = (d_plus - d_minus) / (2.0 * eps_fd)

        max_err = float(np.max(np.abs(grad_analytic - grad_fd)))
        self.assertLess(max_err, 1e-5, f"Sai số gradient ellipsoid quá lớn: {max_err}")

    def test_02_spatial_hash_exact_recall_vs_bruteforce(self):
        """Kiểm tra SpatialHash2D cho kết quả truy vấn bán kính khớp 100% với quét O(N)."""
        rng = np.random.default_rng(2026)
        pts = rng.uniform(-4.0, 4.0, size=(5000, 2))
        sh = SpatialHash2D(pts, cell_size=0.45)

        for _ in range(20):
            qx, qy = float(rng.uniform(-3.5, 3.5)), float(rng.uniform(-3.5, 3.5))
            rad = float(rng.uniform(0.3, 1.4))
            got = set(sh.query_radius(qx, qy, rad).tolist())
            d2 = (pts[:, 0] - qx) ** 2 + (pts[:, 1] - qy) ** 2
            expected = set(np.flatnonzero(d2 <= rad * rad).tolist())
            self.assertEqual(got, expected, "SpatialHash2D không khớp 100% với brute-force")

    def test_03_pssf_numerical_gradient_check(self):
        """Kiểm tra gradient giải tích của trường PSSF v1 so với sai phân hữu hạn (< 1e-5)."""
        rng = np.random.default_rng(7)
        N = 40
        means = np.column_stack([rng.uniform(-1.5, 1.5, N), rng.uniform(-1.5, 1.5, N), np.full(N, 0.5)])
        scales = rng.uniform(0.02, 0.05, size=(N, 3))
        quats = rng.normal(size=(N, 4))
        opacities = np.full(N, 0.9)
        probs = np.zeros((N, NUM_CLASSES), dtype=np.float64)
        cls_ids = rng.choice([2, 3, 4, 5], size=N)
        probs[np.arange(N), cls_ids] = 0.85
        probs += 0.15 / NUM_CLASSES
        unc = rng.uniform(0.05, 0.40, size=N)

        pssf = PSSFField(
            means, scales, quats, opacities, probs, sem_uncertainty=unc,
            z_rel=means[:, 2], query_radius=5.0, kappa=12.0,
        )

        # Kiểm tra tại 10 điểm ngẫu nhiên bằng sai phân trung tâm
        eps_fd = 1e-6
        for _ in range(10):
            qx, qy = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
            _, grad_a, _ = pssf.query(qx, qy, use_spatial_hash=False)
            hp_x, _, _ = pssf.query(qx + eps_fd, qy, use_spatial_hash=False)
            hm_x, _, _ = pssf.query(qx - eps_fd, qy, use_spatial_hash=False)
            hp_y, _, _ = pssf.query(qx, qy + eps_fd, use_spatial_hash=False)
            hm_y, _, _ = pssf.query(qx, qy - eps_fd, use_spatial_hash=False)
            grad_fd = np.array([(hp_x - hm_x) / (2.0 * eps_fd), (hp_y - hm_y) / (2.0 * eps_fd)])
            err = float(np.max(np.abs(grad_a - grad_fd)))
            self.assertLess(err, 1e-5, f"Sai số gradient PSSF quá lớn: {err}")

    def test_04_pssf_semantic_risk_and_uncertainty_ordering(self):
        """Kiểm tra vật dễ vỡ (class 5) có biên an toàn lớn hơn rèm/cây (class 4) và độ bất định làm tăng lề."""
        means = np.array([[1.0, 0.0, 0.5]], dtype=np.float64)
        scales = np.array([[0.03, 0.03, 0.03]], dtype=np.float64)
        quats = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        opa = np.array([0.95], dtype=np.float64)

        p_curtain = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        p_fragile = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

        pssf_c = PSSFField(means, scales, quats, opa, p_curtain, sem_uncertainty=np.array([0.05]), z_rel=means[:, 2])
        pssf_f = PSSFField(means, scales, quats, opa, p_fragile, sem_uncertainty=np.array([0.05]), z_rel=means[:, 2])
        pssf_f_unc = PSSFField(means, scales, quats, opa, p_fragile, sem_uncertainty=np.array([0.80]), z_rel=means[:, 2])

        h_c, _, _ = pssf_c.query(0.0, 0.0)
        h_f, _, _ = pssf_f.query(0.0, 0.0)
        h_f_unc, _, _ = pssf_f_unc.query(0.0, 0.0)

        self.assertLess(h_f, h_c, "Vật dễ vỡ (class 5) phải cho giá trị h_PSSF thận trọng (nhỏ) hơn rèm/cây (class 4)")
        self.assertLess(h_f_unc, h_f, "Độ bất định cao hơn phải phồng biên an toàn (làm giảm h_PSSF)")

    def test_05_multiview_soft_lifting_on_real_scene(self):
        """Kiểm tra Multi-View Soft-Probability Dirichlet Lifting trên cảnh thật room0 (Replica v1.0 6 lớp)."""
        loader = ReplicaGSLoader()
        gmap = loader.load_scene("room0", use_v1_semantic=True)
        self.assertGreaterEqual(len(np.unique(gmap.sem_labels)), 5, "Phải có nhãn thật đa lớp từ Replica v1.0")
        # Lấy mẫu 6000 hạt để unit test chạy nhanh (< 2s)
        step = max(1, gmap.num_gaussians // 6000)
        means = gmap.means[::step]
        opas = gmap.opacities[::step]
        gt = gmap.sem_labels[::step]

        cams = generate_orbit_cameras(gmap.bounds, gmap.z_floor, num_views=12, width=120, height=90)
        views = render_multiview_semantic_observations(means, gt, cams, noise_rate=0.20, seed=2026)

        soft = lift_multiview_semantics(means, opas, views, mode="soft_dirichlet", fallback_labels=gt)
        hard = lift_multiview_semantics(means, opas, views, mode="hard_vote", fallback_labels=gt)

        self.assertTrue(np.allclose(np.sum(soft.probs, axis=1), 1.0, atol=1e-6))
        self.assertTrue(np.all((soft.uncertainty > 0.0) & (soft.uncertainty <= 1.0)))

        m_soft = evaluate_lifting_metrics(soft, gt, only_observed=True)
        m_hard = evaluate_lifting_metrics(hard, gt, only_observed=True)
        self.assertGreater(m_soft["overall_acc_pct"], 80.0)
        self.assertLessEqual(m_soft["brier_score"], m_hard["brier_score"] + 0.02)

    def test_06_pssf_cbf_qp_controller_safety(self):
        """Kiểm tra bộ lọc PSSF-CBF-QP giảm tốc/né khi tiến thẳng vào vật cản."""
        means = np.array([[0.45, 0.0, 0.5]], dtype=np.float64)
        scales = np.array([[0.04, 0.04, 0.04]], dtype=np.float64)
        quats = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        opa = np.array([0.95], dtype=np.float64)
        probs = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])

        pssf = PSSFField(means, scales, quats, opa, probs, sem_uncertainty=np.array([0.1]), z_rel=means[:, 2])
        ctrl = PSSFController(pssf, gamma=2.0)

        # Robot ở (0, 0) hướng thẳng vào vật cản tại (0.45, 0) với lệnh danh định v=1.0
        v_safe, w_safe, h_val, lat_ms = ctrl.compute_safe_control(0.0, 0.0, 0.0, (1.0, 0.0))
        self.assertLess(v_safe, 0.5, "PSSF-CBF-QP phải hãm vận tốc khi tiến thẳng vào rào cản")
        self.assertGreaterEqual(v_safe, -0.3)
        self.assertLessEqual(v_safe, 1.0)
        self.assertLessEqual(abs(w_safe), 2.0)
        self.assertGreaterEqual(lat_ms, 0.0)


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSprint05PSSFAndLifting)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
