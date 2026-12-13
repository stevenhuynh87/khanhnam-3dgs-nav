# -*- coding: utf-8 -*-
"""
ellipsoid_dist.py
Sprint S05: Chiếu 3D Gaussian (scale + quaternion) xuống ellipsoid 2D trên mặt phẳng XY
và tính khoảng cách có dấu khả vi (differentiable signed ellipsoid distance) cùng gradient giải tích.

Công thức (với Delta = p - mu, Q = Sigma_2D^{-1}, eps = 1e-6):
    rho = sqrt(||Delta||^2 + eps^2)
    m   = sqrt(Delta^T Q Delta + eps^2)        (chuẩn Mahalanobis làm trơn)
    d(p) = rho * (1 - 1 / m)
Tính chất:
  - Trên biên ellipsoid 1-sigma (m = 1): d(p) = 0
  - Ngoài ellipsoid (m > 1): d(p) > 0, tiệm cận khoảng cách Euclid theo phương Delta
  - Trong ellipsoid (m < 1): d(p) < 0 (độ xuyên sâu)
  - Gradient giải tích chính xác:
        grad d(p) = (1 - 1/m) * (Delta / rho) + (rho / m^3) * (Q @ Delta)
"""

from typing import Tuple
import numpy as np


def quat_to_rotmat_batch(quats: np.ndarray) -> np.ndarray:
    """
    Chuyển batch quaternion chuẩn hóa (N, 4) định dạng [w, x, y, z] sang ma trận xoay (N, 3, 3).
    """
    q = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.clip(norms, 1e-12, None)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def project_gaussians_to_2d_ellipsoids(
    means: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    min_axis: float = 0.008,
    max_axis: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chiếu tập 3D Gaussian (means, scales, rotations) sang ellipsoid 2D trên mặt phẳng XY:
      Sigma_3D = R diag(s^2) R^T  ->  Sigma_2D = Sigma_3D[:2, :2]
    Giới hạn trị riêng trong [min_axis^2, max_axis^2] để tránh suy biến số học và tránh
    các hạt tường anisotropic mảnh kéo dài trên 3DGS thật bị phồng quá mức.

    Returns:
        centers_xy: (N, 2) float64
        inv_cov_2d: (N, 2, 2) float64  (ma trận Q_i = Sigma_{i,2D}^{-1})
        max_radii:  (N,) float64       (bán trục lớn nhất sau giới hạn, dùng cho spatial hash)
    """
    centers_xy = np.asarray(means[:, :2], dtype=np.float64)
    s = np.clip(np.asarray(scales, dtype=np.float64), min_axis, max_axis)
    R = quat_to_rotmat_batch(rotations)

    # Sigma_2D = R[:2, :] * s^2 * R[:2, :]^T
    R_xy = R[:, :2, :]                         # (N, 2, 3)
    RS = R_xy * (s[:, None, :] ** 2)           # (N, 2, 3)
    cov_2d = np.einsum("nik,njk->nij", RS, R_xy)  # (N, 2, 2)

    # Đảm bảo đối xứng và trị riêng nằm trong [min_axis^2, max_axis^2]
    cov_2d = 0.5 * (cov_2d + np.swapaxes(cov_2d, 1, 2))
    eigvals, eigvecs = np.linalg.eigh(cov_2d)
    eigvals = np.clip(eigvals, min_axis ** 2, max_axis ** 2)

    # Q = V diag(1/lambda) V^T
    inv_eig = 1.0 / eigvals
    inv_cov_2d = np.einsum("nik,nk,njk->nij", eigvecs, inv_eig, eigvecs)
    max_radii = np.sqrt(eigvals[:, 1])
    return centers_xy, inv_cov_2d, max_radii


def ellipsoid_signed_distance_and_grad(
    p_xy: np.ndarray,
    centers_xy: np.ndarray,
    inv_cov_2d: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính khoảng cách có dấu tới batch K ellipsoid 2D và gradient giải tích theo p_xy.

    Args:
        p_xy:       (2,) tọa độ robot [x, y]
        centers_xy: (K, 2) tâm các ellipsoid
        inv_cov_2d: (K, 2, 2) ma trận Q_i = Sigma_{i,2D}^{-1}
        eps:        hằng số làm trơn tránh chia 0 tại tâm

    Returns:
        dists: (K,) khoảng cách có dấu d_i(p) (mét)
        grads: (K, 2) gradient giải tích grad_p d_i(p)
    """
    p = np.asarray(p_xy, dtype=np.float64).reshape(1, 2)
    delta = p - centers_xy                                     # (K, 2)
    q_delta = np.einsum("kij,kj->ki", inv_cov_2d, delta)       # (K, 2)

    rho2 = np.sum(delta * delta, axis=-1) + eps * eps          # (K,)
    rho = np.sqrt(rho2)                                        # (K,)

    m2 = np.sum(delta * q_delta, axis=-1) + eps * eps          # (K,)
    m = np.sqrt(m2)                                            # (K,)

    inv_m = 1.0 / m
    dists = rho * (1.0 - inv_m)

    term1 = ((1.0 - inv_m) / rho)[:, None] * delta
    term2 = (rho / (m2 * m))[:, None] * q_delta
    grads = term1 + term2
    return dists, grads
