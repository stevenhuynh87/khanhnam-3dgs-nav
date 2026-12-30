# -*- coding: utf-8 -*-
"""
cbf_qp.py
Sprint S06 — Task 1: Bộ lọc an toàn Control Barrier Function QP (CBF-QP) độc lập,
nhận giá trị rào cản h(p) và gradient grad_h(p) từ pssf.py (hoặc bất kỳ barrier khả vi nào).

Động học điểm tịnh tiến Unicycle (lookahead l > 0):
    p_ctrl = [x + l*cos(theta), y + l*sin(theta)]^T
    dp_ctrl/dt = J(theta) * [v, omega]^T
    J(theta) = [[cos(theta), -l*sin(theta)],
                [sin(theta),  l*cos(theta)]]

Ràng buộc CBF:
    grad_h^T J(theta) [v, omega]^T + gamma * h(p_ctrl) + slack >= 0,  slack >= 0
"""

from dataclasses import dataclass
import math
import time
from typing import Callable, Optional, Tuple

import numpy as np
import osqp
from scipy import sparse


@dataclass
class CBFQPResult:
    v: float
    omega: float
    h_value: float
    slack: float
    qp_status: str
    solve_ms: float


class CBFQPFilter:
    """Bộ lọc an toàn CBF-QP giải bằng OSQP cho robot Unicycle 20 Hz."""

    def __init__(
        self,
        gamma: float = 2.0,
        lookahead_offset: float = 0.05,
        w_omega: float = 0.25,
        slack_penalty: float = 1e4,
        v_min: float = -0.30,
        v_max: float = 1.00,
        omega_max: float = 2.00,
    ):
        self.gamma = float(gamma)
        self.lookahead_offset = float(lookahead_offset)
        self.w_omega = float(w_omega)
        self.slack_penalty = float(slack_penalty)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)

        # Ma trận Hessian P cố định (3x3: v, omega, slack)
        self._P = sparse.csc_matrix(
            np.diag([2.0, 2.0 * self.w_omega, 2.0 * self.slack_penalty])
        )
        # Pre-allocate solver cấu trúc cố định để tăng tốc warm-start
        A0 = sparse.csc_matrix(
            [
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        l0 = np.array([-np.inf, self.v_min, -self.omega_max, 0.0], dtype=np.float64)
        u0 = np.array([np.inf, self.v_max, self.omega_max, np.inf], dtype=np.float64)
        self._prob = osqp.OSQP()
        self._prob.setup(
            P=self._P,
            q=np.zeros(3, dtype=np.float64),
            A=A0,
            l=l0,
            u=u0,
            verbose=False,
            polish=False,
            warm_start=True,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=80,
        )

    def control_point(self, x: float, y: float, theta: float) -> Tuple[float, float]:
        """Tọa độ điểm điều khiển tịnh tiến p_ctrl phía trước tâm robot."""
        return (
            float(x + self.lookahead_offset * math.cos(theta)),
            float(y + self.lookahead_offset * math.sin(theta)),
        )

    def filter_from_barrier(
        self,
        theta: float,
        u_nom: Tuple[float, float],
        h_val: float,
        grad_h: np.ndarray,
        v_min: Optional[float] = None,
        v_max: Optional[float] = None,
        omega_max: Optional[float] = None,
    ) -> CBFQPResult:
        """
        Giải CBF-QP từ (h_val, grad_h) đã được tính tại p_ctrl.
        """
        t0 = time.perf_counter()
        v_lo = self.v_min if v_min is None else float(v_min)
        v_hi = self.v_max if v_max is None else float(v_max)
        w_hi = self.omega_max if omega_max is None else float(omega_max)

        v_nom = float(np.clip(u_nom[0], v_lo, v_hi))
        w_nom = float(np.clip(u_nom[1], -w_hi, w_hi))

        c_th = math.cos(theta)
        s_th = math.sin(theta)
        gx, gy = float(grad_h[0]), float(grad_h[1])

        # Lie derivatives: a_v * v + a_w * omega + s >= -gamma * h
        a_v = gx * c_th + gy * s_th
        a_w = self.lookahead_offset * (-gx * s_th + gy * c_th)

        # Kiểm tra nhanh: nếu u_nom đã thỏa ràng buộc CBF với biên an toàn -> bỏ qua QP
        cbf_lhs = a_v * v_nom + a_w * w_nom + self.gamma * float(h_val)
        if cbf_lhs >= 1e-4 and h_val > 0.0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CBFQPResult(
                v=v_nom,
                omega=w_nom,
                h_value=float(h_val),
                slack=0.0,
                qp_status="nominal_safe",
                solve_ms=dt_ms,
            )

        # Giải nhanh dạng đóng 1 ràng buộc (closed-form KKT) trước hoặc gọi OSQP
        # Dùng OSQP chuẩn để đảm bảo đúng hộp ràng buộc [v_lo, v_hi] x [-w_hi, w_hi]
        q = np.array([-2.0 * v_nom, -2.0 * self.w_omega * w_nom, 0.0], dtype=np.float64)
        # Cập nhật đúng 2 phần tử Ax[0]=a_v, Ax[2]=a_w trong cấu trúc CSC
        # Cấu trúc cột CSC của A0: col0=[row0,row1], col1=[row0,row2], col2=[row0,row3]
        Ax = np.array([a_v, 1.0, a_w, 1.0, 1.0, 1.0], dtype=np.float64)
        l_vec = np.array([-self.gamma * float(h_val), v_lo, -w_hi, 0.0], dtype=np.float64)
        u_vec = np.array([np.inf, v_hi, w_hi, np.inf], dtype=np.float64)

        self._prob.update(q=q, Ax=Ax, l=l_vec, u=u_vec)
        res = self._prob.solve()

        if res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x)):
            v_sol = float(np.clip(res.x[0], v_lo, v_hi))
            w_sol = float(np.clip(res.x[1], -w_hi, w_hi))
            s_sol = float(max(0.0, res.x[2]))
            status = "osqp_solved"
        else:
            # Fallback an toàn tuyệt đối: phanh / lùi nhẹ theo hướng gradient rời vật cản
            v_sol = float(np.clip(0.25 * a_v if a_v < 0.0 else 0.0, v_lo, 0.0))
            w_sol = float(np.clip(1.5 * np.sign(a_w), -w_hi, w_hi))
            s_sol = 0.0
            status = "fallback_brake"

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CBFQPResult(
            v=v_sol,
            omega=w_sol,
            h_value=float(h_val),
            slack=s_sol,
            qp_status=status,
            solve_ms=dt_ms,
        )

    def compute_safe_control(
        self,
        x: float,
        y: float,
        theta: float,
        u_nom: Tuple[float, float],
        barrier_fn: Callable[[float, float], Tuple[float, np.ndarray]],
        v_min: Optional[float] = None,
        v_max: Optional[float] = None,
        omega_max: Optional[float] = None,
    ) -> CBFQPResult:
        """Truy vấn barrier_fn(px, py) -> (h, grad_h) tại p_ctrl rồi lọc bằng CBF-QP."""
        px, py = self.control_point(x, y, theta)
        h_val, grad_h = barrier_fn(px, py)
        return self.filter_from_barrier(
            theta=theta,
            u_nom=u_nom,
            h_val=float(h_val),
            grad_h=np.asarray(grad_h, dtype=np.float64),
            v_min=v_min,
            v_max=v_max,
            omega_max=omega_max,
        )
