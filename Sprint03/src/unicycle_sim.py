# -*- coding: utf-8 -*-
"""
unicycle_sim.py
Task 2: Bộ mô phỏng động học robot di động vi sai (UnicycleSim)
Phương trình trạng thái:
    dx/dt = v * cos(theta)
    dy/dt = v * sin(theta)
    dtheta/dt = omega
Hỗ trợ tích phân chính xác RK4 / Exact Arc, giới hạn vận tốc (saturation),
và bộ điều khiển dẫn đường danh định (Nominal Goal-Tracking Controller).
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


def wrap_angle(angle: float) -> float:
    """Chuẩn hóa góc về đoạn [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    v: float = 0.0
    omega: float = 0.0
    t: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta], dtype=np.float64)


class UnicycleSim:
    """Mô phỏng động học Unicycle thời gian thực (mặc định 20 Hz, dt = 0.05s)."""

    def __init__(
        self,
        dt: float = 0.05,
        v_min: float = -0.3,
        v_max: float = 1.0,
        omega_max: float = 2.0,
        robot_radius: float = 0.25,
    ):
        self.dt = float(dt)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.omega_max = float(omega_max)
        self.robot_radius = float(robot_radius)
        self.state = RobotState()
        self.trajectory: List[RobotState] = []

    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0) -> RobotState:
        self.state = RobotState(x=float(x), y=float(y), theta=wrap_angle(float(theta)), v=0.0, omega=0.0, t=0.0)
        self.trajectory = [RobotState(**self.state.__dict__)]
        return self.state

    def clamp_control(self, v: float, omega: float) -> Tuple[float, float]:
        v_clamped = float(np.clip(v, self.v_min, self.v_max))
        w_clamped = float(np.clip(omega, -self.omega_max, self.omega_max))
        return v_clamped, w_clamped

    def step(self, v: float, omega: float, dt: float = None) -> RobotState:
        """
        Cập nhật trạng thái robot sau 1 bước thời gian dt bằng tích phân RK4 / Exact Arc.
        """
        step_dt = float(dt) if dt is not None else self.dt
        v_c, w_c = self.clamp_control(v, omega)

        x0, y0, th0 = self.state.x, self.state.y, self.state.theta

        if abs(w_c) < 1e-6:
            # Chuyển động thẳng
            x1 = x0 + v_c * math.cos(th0) * step_dt
            y1 = y0 + v_c * math.sin(th0) * step_dt
            th1 = th0
        else:
            # Tích phân cung tròn chính xác (Exact Unicycle Integration)
            th1 = th0 + w_c * step_dt
            x1 = x0 + (v_c / w_c) * (math.sin(th1) - math.sin(th0))
            y1 = y0 - (v_c / w_c) * (math.cos(th1) - math.cos(th0))

        th1 = wrap_angle(th1)
        self.state = RobotState(
            x=x1,
            y=y1,
            theta=th1,
            v=v_c,
            omega=w_c,
            t=self.state.t + step_dt,
        )
        self.trajectory.append(RobotState(**self.state.__dict__))
        return self.state

    def nominal_controller(
        self,
        goal_x: float,
        goal_y: float,
        k_v: float = 0.8,
        k_omega: float = 2.2,
    ) -> Tuple[float, float]:
        """Bộ điều khiển tỷ lệ hướng đích danh định u_nom = [v_nom, omega_nom]."""
        dx = goal_x - self.state.x
        dy = goal_y - self.state.y
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return 0.0, 0.0

        desired_theta = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_theta - self.state.theta)

        # Giảm vận tốc dài khi góc lệch hướng lớn
        v_nom = k_v * dist * max(0.1, math.cos(heading_err))
        omega_nom = k_omega * heading_err
        return self.clamp_control(v_nom, omega_nom)

    def get_trajectory_xy(self) -> np.ndarray:
        return np.array([[s.x, s.y] for s in self.trajectory], dtype=np.float64)

