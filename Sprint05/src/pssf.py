# -*- coding: utf-8 -*-
"""
pssf.py
Sprint S05: Probabilistic Semantic Safety Field (PSSF v1 — Contribution C1)
và bộ điều khiển PSSF-CBF-QP chạy khép kín trên UnicycleSim + CollisionGT.

Công thức PSSF v1:
  Với mỗi Gaussian i trong lát cắt điều hướng, có phân bố ngữ nghĩa p_i in Delta^{5}
  và độ bất định Dirichlet u_i in (0, 1]:
    - Trọng số rủi ro kỳ vọng:          w_bar_i = sum_k p_i^(k) * w_k
    - Lề an toàn ngữ nghĩa + bất định:  m_bar_i = sum_k p_i^(k) * m_k + beta_u * u_i * m_max
    - Rào cản từng hạt:                 h_i(p)  = d_ellip_i(p) - r_robot - m_bar_i
    - Trường an toàn trơn Log-Sum-Exp:
          h_PSSF(p) = -(1 / kappa) * log( sum_{i in N(p)} w_bar_i * exp(-kappa * h_i(p)) )
    - Gradient giải tích chính xác:
          alpha_i(p) = softmax_i( log(w_bar_i) - kappa * h_i(p) )
          grad h_PSSF(p) = sum_{i in N(p)} alpha_i(p) * grad d_ellip_i(p)
"""

import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from Sprint05.src.ellipsoid_dist import (
    ellipsoid_signed_distance_and_grad,
    project_gaussians_to_2d_ellipsoids,
)
from Sprint05.src.spatial_hash import SpatialHash2D

try:
    import osqp
    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False


# Tham số mặc định khớp chính xác docs/taxonomy.yaml (6 lớp điều hướng 0..5)
DEFAULT_RISK_WEIGHTS = np.array([0.00, 0.15, 1.00, 0.85, 0.55, 1.50], dtype=np.float64)
DEFAULT_SAFETY_MARGINS = np.array([0.00, 0.00, 0.15, 0.12, 0.10, 0.25], dtype=np.float64)


class PSSFField:
    """
    Trường An toàn Ngữ nghĩa Xác suất (Probabilistic Semantic Safety Field — PSSF v1)
    xây trên lát cắt 3DGS + SpatialHash2D cho truy vấn giá trị & gradient thời gian thực (< 2 ms).
    """

    def __init__(
        self,
        means: np.ndarray,
        scales: np.ndarray,
        rotations: np.ndarray,
        opacities: np.ndarray,
        sem_probs: np.ndarray,
        sem_uncertainty: Optional[np.ndarray] = None,
        z_rel: Optional[np.ndarray] = None,
        robot_radius: float = 0.25,
        z_min: float = 0.15,
        z_max: float = 1.30,
        opacity_threshold: float = 0.20,
        kappa: float = 12.0,
        beta_uncertainty: float = 0.20,
        cell_size: float = 0.50,
        query_radius: float = 1.50,
        min_risk_weight: float = 0.20,
        risk_weights: Optional[np.ndarray] = None,
        safety_margins: Optional[np.ndarray] = None,
        max_axis: float = 0.06,
    ):
        self.robot_radius = float(robot_radius)
        self.kappa = float(kappa)
        self.beta_uncertainty = float(beta_uncertainty)
        self.query_radius = float(query_radius)
        self.risk_weights = DEFAULT_RISK_WEIGHTS if risk_weights is None else np.asarray(risk_weights, dtype=np.float64)
        self.safety_margins = DEFAULT_SAFETY_MARGINS if safety_margins is None else np.asarray(safety_margins, dtype=np.float64)
        self.m_max = float(np.max(self.safety_margins))

        probs = np.asarray(sem_probs, dtype=np.float64)
        unc = np.zeros(len(means), dtype=np.float64) if sem_uncertainty is None else np.asarray(sem_uncertainty, dtype=np.float64)

        w_bar = probs @ self.risk_weights
        m_bar = probs @ self.safety_margins + self.beta_uncertainty * unc * self.m_max

        # Lọc các hạt trong lát cắt thân robot, đủ opacity và có rủi ro cản trở (loại sàn/thảm)
        mask = (np.asarray(opacities, dtype=np.float64) > opacity_threshold) & (w_bar >= min_risk_weight)
        if z_rel is not None:
            zr = np.asarray(z_rel, dtype=np.float64)
            mask = mask & (zr >= z_min) & (zr <= z_max)

        self.centers_xy, self.inv_cov_2d, self.max_radii = project_gaussians_to_2d_ellipsoids(
            means[mask], scales[mask], rotations[mask], min_axis=0.008, max_axis=max_axis
        )
        self.w_bar = w_bar[mask]
        self.m_bar = m_bar[mask]
        self.log_w_bar = np.log(np.clip(self.w_bar, 1e-12, None))
        self.spatial_hash = SpatialHash2D(self.centers_xy, cell_size=cell_size)

    @property
    def num_active_gaussians(self) -> int:
        return len(self.centers_xy)

    def _eval_on_indices(self, p_xy: np.ndarray, idx: np.ndarray) -> Tuple[float, np.ndarray, float]:
        """Tính (h_pssf, grad_xy, min_h_i) trên tập chỉ số `idx`."""
        if len(idx) == 0:
            return float(self.query_radius), np.zeros(2, dtype=np.float64), float(self.query_radius)

        dists, grads = ellipsoid_signed_distance_and_grad(
            p_xy, self.centers_xy[idx], self.inv_cov_2d[idx]
        )
        h_i = dists - self.robot_radius - self.m_bar[idx]

        # Log-Sum-Exp ổn định số học: z_i = log(w_bar_i) - kappa * h_i
        z = self.log_w_bar[idx] - self.kappa * h_i
        z_max = float(np.max(z))
        exp_z = np.exp(z - z_max)
        sum_exp = float(np.sum(exp_z))

        h_pssf = -(z_max + math.log(max(sum_exp, 1e-300))) / self.kappa
        weights = exp_z / max(sum_exp, 1e-300)
        grad_pssf = weights @ grads
        return float(h_pssf), grad_pssf.astype(np.float64), float(np.min(h_i))

    def query(
        self,
        x: float,
        y: float,
        use_spatial_hash: bool = True,
        query_radius: Optional[float] = None,
    ) -> Tuple[float, np.ndarray, int]:
        """
        Truy vấn giá trị trường an toàn h_PSSF(x, y) và gradient giải tích grad h_PSSF(x, y).
        Returns: (h_pssf, grad_xy, num_candidates)
        """
        p_xy = np.array([x, y], dtype=np.float64)
        if self.num_active_gaussians == 0:
            return float(self.query_radius), np.zeros(2, dtype=np.float64), 0

        if use_spatial_hash:
            r = self.query_radius if query_radius is None else float(query_radius)
            idx = self.spatial_hash.query_radius(x, y, r)
        else:
            idx = np.arange(self.num_active_gaussians, dtype=np.int32)

        h_val, grad_xy, _ = self._eval_on_indices(p_xy, idx)
        return h_val, grad_xy, int(len(idx))

    def evaluate_grid(
        self,
        bounds: Tuple[float, float, float, float],
        resolution: float = 0.08,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Tính lưới 2D giá trị h_PSSF để trực quan hóa bản đồ nhiệt an toàn."""
        xmin, xmax, ymin, ymax = [float(v) for v in bounds]
        xs = np.arange(xmin, xmax, resolution)
        ys = np.arange(ymin, ymax, resolution)
        grid = np.empty((len(ys), len(xs)), dtype=np.float32)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                h_val, _, _ = self.query(float(x), float(y), use_spatial_hash=True)
                grid[iy, ix] = h_val
        return xs, ys, grid


class PSSFController:
    """
    Bộ lọc an toàn PSSF-CBF-QP (1 ràng buộc trơn duy nhất từ trường PSSF):
      min_{v, w, s}  0.5 * ((v - v_nom)^2 + w_w * (w - w_nom)^2 + rho * s^2)
      s.t.           (grad h_PSSF^T * J) [v, w]^T + gamma * h_PSSF + s >= 0
                     v_min <= v <= v_max,  -w_max <= w <= w_max,  s >= 0
    """

    def __init__(
        self,
        pssf: PSSFField,
        gamma: float = 2.0,
        lookahead_offset: float = 0.05,
        w_omega: float = 0.35,
        rho_slack: float = 1e4,
    ):
        self.pssf = pssf
        self.gamma = float(gamma)
        self.lookahead_offset = float(lookahead_offset)
        self.w_omega = float(w_omega)
        self.rho_slack = float(rho_slack)

    def compute_safe_control(
        self,
        x: float,
        y: float,
        theta: float,
        u_nom: Tuple[float, float],
        v_min: float = -0.3,
        v_max: float = 1.0,
        omega_max: float = 2.0,
    ) -> Tuple[float, float, float, float]:
        """
        Trả về (v_safe, w_safe, h_pssf, step_latency_ms).
        """
        t0 = time.perf_counter()
        v_nom, w_nom = float(u_nom[0]), float(u_nom[1])

        l_off = self.lookahead_offset
        c_th, s_th = math.cos(theta), math.sin(theta)
        px = x + l_off * c_th
        py = y + l_off * s_th

        h_val, grad_h, _ = self.pssf.query(px, py, use_spatial_hash=True)

        # Jacobian của điểm điều khiển p_ctrl theo [v, omega]
        J = np.array([[c_th, -l_off * s_th], [s_th, l_off * c_th]], dtype=np.float64)
        a_vec = grad_h @ J  # (2,)

        # Nghiệm giải tích tức thì nếu u_nom đã thỏa ràng buộc CBF
        if float(a_vec[0] * v_nom + a_vec[1] * w_nom + self.gamma * h_val) >= 0.0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return v_nom, w_nom, h_val, dt_ms

        v_safe, w_safe = v_nom, w_nom
        solved = False
        if HAS_OSQP:
            P = sparse.diags([1.0, self.w_omega, self.rho_slack], format="csc")
            q = np.array([-v_nom, -self.w_omega * w_nom, 0.0], dtype=np.float64)
            A_mat = sparse.csc_matrix(np.array([
                [a_vec[0], a_vec[1], 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64))
            l_b = np.array([-self.gamma * h_val, v_min, -omega_max, 0.0], dtype=np.float64)
            u_b = np.array([np.inf, v_max, omega_max, np.inf], dtype=np.float64)
            prob = osqp.OSQP()
            prob.setup(P=P, q=q, A=A_mat, l=l_b, u=u_b, verbose=False, eps_abs=1e-4, eps_rel=1e-4, polish=False)
            res = prob.solve()
            if res.x is not None and not np.any(np.isnan(res.x)):
                v_safe = float(np.clip(res.x[0], v_min, v_max))
                w_safe = float(np.clip(res.x[1], -omega_max, omega_max))
                solved = True

        if not solved:
            def obj(z):
                return 0.5 * ((z[0] - v_nom) ** 2 + self.w_omega * (z[1] - w_nom) ** 2 + self.rho_slack * (z[2] ** 2))
            cons = {"type": "ineq", "fun": lambda z: a_vec[0] * z[0] + a_vec[1] * z[1] + z[2] + self.gamma * h_val}
            res = minimize(obj, x0=np.array([v_nom, w_nom, 0.0]), method="SLSQP",
                           bounds=[(v_min, v_max), (-omega_max, omega_max), (0.0, None)], constraints=cons)
            if res.success:
                v_safe = float(np.clip(res.x[0], v_min, v_max))
                w_safe = float(np.clip(res.x[1], -omega_max, omega_max))
            else:
                v_safe, w_safe = 0.0, float(np.clip(w_nom, -omega_max, omega_max))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return v_safe, w_safe, h_val, dt_ms
