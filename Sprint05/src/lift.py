# -*- coding: utf-8 -*-
"""
lift.py
Sprint S05: Multi-View Soft-Probability Semantic Lifting (Dirichlet Evidence Accumulation)
và chế độ đối chứng Hard-Vote Lifting trên đám mây 3D Gaussian Splatting.

Hỗ trợ hai chế độ:
  1. Nâng nhãn từ bản đồ xác suất 2D thật (từ Segmenter 2D như SegFormer-B2) kèm camera poses.
  2. Plan B theo Issue #5 (Controlled-Noise Multi-View 2D Lifting): chiếu nhãn GT lên nhiều góc
     nhìn 2D có kiểm soát độ sâu (z-buffer), bơm nhiễu phân đoạn có kiểm soát (noise_rate) và
     nâng ngược lại 3D bằng Dirichlet soft-probability vs hard-vote để đo Pilot P6 (lifting_acc.csv).
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


NUM_CLASSES = 6


@dataclass
class LiftedSemantics:
    """Kết quả Semantic Lifting cho N hạt Gaussian."""
    alphas: np.ndarray        # (N, K) tham số Dirichlet tích lũy
    probs: np.ndarray         # (N, K) phân bố xác suất hậu nghiệm p_i^(k) = alpha_i^(k) / S_i
    uncertainty: np.ndarray   # (N,) độ bất định nhận thức u_i = K / S_i trong (0, 1]
    entropy: np.ndarray       # (N,) entropy dự đoán H(p_i)
    pred_labels: np.ndarray   # (N,) nhãn dự đoán argmax_k p_i^(k)
    view_counts: np.ndarray   # (N,) số góc nhìn quan sát được hạt Gaussian i


def build_confusion_matrix(noise_rate: float, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """
    Tạo ma trận nhầm lẫn 2D có cấu trúc thực tế giữa các lớp điều hướng (0..5):
    - Phần lớn sai số rơi vào các cặp lớp gần nhau về hình dạng/vị trí
      (floor<->rug, wall<->furniture, curtain_plant<->furniture, fragile<->furniture).
    """
    p = float(np.clip(noise_rate, 0.0, 0.85))
    cm = np.eye(num_classes, dtype=np.float64) * (1.0 - p)
    if p <= 0.0:
        return cm

    # Phân bổ nhiễu có cấu trúc (hàng = lớp thật, cột = lớp dự đoán)
    priors = {
        0: [(1, 0.55), (3, 0.30), (2, 0.15)],
        1: [(0, 0.65), (3, 0.25), (4, 0.10)],
        2: [(3, 0.60), (4, 0.25), (0, 0.15)],
        3: [(2, 0.45), (4, 0.25), (5, 0.20), (0, 0.10)],
        4: [(3, 0.55), (2, 0.30), (5, 0.15)],
        5: [(3, 0.65), (2, 0.20), (4, 0.15)],
    }
    for cls_id in range(num_classes):
        for target_id, w in priors.get(cls_id, []):
            cm[cls_id, target_id] += p * w
    # Chuẩn hóa hàng chắc chắn tổng = 1
    cm = cm / np.sum(cm, axis=1, keepdims=True)
    return cm


def generate_orbit_cameras(
    bounds: Tuple[float, float, float, float],
    z_floor: float,
    num_views: int = 16,
    cam_height: float = 1.15,
    width: int = 160,
    height: int = 120,
    fov_deg: float = 80.0,
) -> List[Dict]:
    """
    Sinh tập camera nội thất nhiều góc nhìn (multi-view) phân bố trên vòng elip bên trong phòng,
    nhìn hướng vào tâm và xoay quét 360 độ để phủ tối đa các hạt Gaussian trong cảnh.
    """
    xmin, xmax, ymin, ymax = [float(v) for v in bounds]
    cx_w = 0.5 * (xmin + xmax)
    cy_w = 0.5 * (ymin + ymax)
    rx = max(0.35, 0.32 * (xmax - xmin))
    ry = max(0.35, 0.32 * (ymax - ymin))

    fx = 0.5 * width / math.tan(math.radians(fov_deg * 0.5))
    fy = fx
    cx, cy = 0.5 * width, 0.5 * height

    cameras: List[Dict] = []
    for k in range(num_views):
        ang = 2.0 * math.pi * k / num_views
        # Xen kẽ camera nhìn vào tâm và camera nhìn ra biên tường để phủ cả nội thất lẫn tường
        pos = np.array([
            cx_w + rx * math.cos(ang),
            cy_w + ry * math.sin(ang),
            z_floor + cam_height + (0.12 if k % 2 == 0 else -0.10),
        ], dtype=np.float64)

        if k % 2 == 0:
            target = np.array([cx_w, cy_w, z_floor + 0.75], dtype=np.float64)
        else:
            target = np.array([
                cx_w + 1.9 * rx * math.cos(ang + 0.35),
                cy_w + 1.9 * ry * math.sin(ang + 0.35),
                z_floor + 0.85,
            ], dtype=np.float64)

        fwd = target - pos
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
        up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, up_world)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right = right / r_norm
        down = np.cross(fwd, right)  # trục +Y của ảnh hướng xuống dưới

        # Ma trận w2c: hàng 0 = right, hàng 1 = down, hàng 2 = fwd
        R_w2c = np.vstack([right, down, fwd])
        t_w2c = -R_w2c @ pos

        cameras.append({
            "R_w2c": R_w2c,
            "t_w2c": t_w2c,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "width": width,
            "height": height,
        })
    return cameras


def render_multiview_semantic_observations(
    means: np.ndarray,
    gt_labels: np.ndarray,
    cameras: List[Dict],
    noise_rate: float = 0.15,
    num_classes: int = NUM_CLASSES,
    seed: int = 2026,
) -> List[Dict]:
    """
    Chiếu đám mây 3DGS xuống các khung nhìn 2D có z-buffer để tạo bản đồ nhãn 2D + độ sâu,
    sau đó bơm nhiễu phân đoạn có kiểm soát (Plan B) và tạo phân bố xác suất mềm per-pixel.
    """
    rng = np.random.default_rng(seed)
    cm = build_confusion_matrix(noise_rate, num_classes=num_classes)
    pts = np.asarray(means, dtype=np.float64)
    gt = np.asarray(gt_labels, dtype=np.int32)

    views: List[Dict] = []
    for cam in cameras:
        H, W = cam["height"], cam["width"]
        p_cam = pts @ cam["R_w2c"].T + cam["t_w2c"]
        z = p_cam[:, 2]
        valid = z > 0.25
        idx_v = np.flatnonzero(valid)
        if len(idx_v) == 0:
            continue

        zv = z[idx_v]
        u = np.floor(cam["fx"] * (p_cam[idx_v, 0] / zv) + cam["cx"]).astype(np.int32)
        v = np.floor(cam["fy"] * (p_cam[idx_v, 1] / zv) + cam["cy"]).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx_v, u, v, zv = idx_v[in_img], u[in_img], v[in_img], zv[in_img]

        # Z-buffer: sắp xếp từ xa đến gần để điểm gần nhất ghi đè lên trên
        order = np.argsort(-zv)
        u_s, v_s, z_s, lbl_s = u[order], v[order], zv[order], gt[idx_v[order]]

        depth_map = np.full((H, W), np.inf, dtype=np.float32)
        gt_2d = np.full((H, W), -1, dtype=np.int32)
        depth_map[v_s, u_s] = z_s.astype(np.float32)
        gt_2d[v_s, u_s] = lbl_s

        # Sinh nhãn 2D có nhiễu và xác suất mềm (mô phỏng softmax của SegFormer-B2)
        probs_2d = np.full((H, W, num_classes), 1.0 / num_classes, dtype=np.float32)
        hard_2d = np.full((H, W), -1, dtype=np.int32)
        seen_mask = gt_2d >= 0
        if np.any(seen_mask):
            sy, sx = np.where(seen_mask)
            true_c = gt_2d[sy, sx]
            # Lấy mẫu nhãn dự đoán 2D theo ma trận nhầm lẫn
            u_rand = rng.random(len(true_c))
            cdf = np.cumsum(cm[true_c], axis=1)
            pred_c = (u_rand[:, None] > cdf).sum(axis=1).astype(np.int32)
            pred_c = np.clip(pred_c, 0, num_classes - 1)
            hard_2d[sy, sx] = pred_c

            # Xác suất mềm: khi dự đoán đúng có độ tin cậy cao hơn khi dự đoán sai
            # (phản ánh đặc tính thực tế của segmenter 2D trước hiệu chuẩn SemCal)
            conf_correct = max(0.55, 0.90 - 0.5 * noise_rate)
            conf_wrong = max(0.35, 0.55 - 0.3 * noise_rate)
            is_correct = pred_c == true_c
            conf = np.where(is_correct, conf_correct, conf_wrong)
            p_mat = np.full((len(true_c), num_classes), 0.0, dtype=np.float64)
            rem = (1.0 - conf) / max(1, num_classes - 1)
            p_mat[:, :] = rem[:, None]
            p_mat[np.arange(len(true_c)), pred_c] = conf
            # Nếu dự đoán sai, phân bổ một phần khối lượng xác suất sang lớp thật (soft-probability cue)
            wrong_idx = np.flatnonzero(~is_correct)
            if len(wrong_idx) > 0:
                boost = 0.25 * (1.0 - conf_wrong)
                p_mat[wrong_idx, true_c[wrong_idx]] += boost
                p_mat[wrong_idx] /= np.sum(p_mat[wrong_idx], axis=1, keepdims=True)
            probs_2d[sy, sx] = p_mat.astype(np.float32)

        views.append({
            "camera": cam,
            "depth_map": depth_map,
            "probs_2d": probs_2d,
            "hard_2d": hard_2d,
        })
    return views


def lift_multiview_semantics(
    means: np.ndarray,
    opacities: np.ndarray,
    views: List[Dict],
    mode: str = "soft_dirichlet",
    alpha_prior: float = 0.05,
    depth_tol_m: float = 0.25,
    num_classes: int = NUM_CLASSES,
    fallback_labels: Optional[np.ndarray] = None,
) -> LiftedSemantics:
    """
    Nâng ngữ nghĩa đa góc nhìn (Multi-View Semantic Lifting) lên N hạt 3D Gaussian:
      - mode == 'soft_dirichlet': tích lũy bằng chứng Dirichlet mềm từ probs_2d:
            alpha_i^(k) = alpha_prior + sum_v w_{i,v} * P_v(k | u_{i,v})
      - mode == 'hard_vote': bỏ phiếu nhãn cứng từ hard_2d (one-hot) để đối chứng.

    Với các hạt bị che khuất hoàn toàn (view_counts == 0), giữ phân bố đều (uncertainty = 1.0)
    hoặc dùng nhãn ưu tiên nhẹ nếu truyền `fallback_labels`.
    """
    pts = np.asarray(means, dtype=np.float64)
    opa = np.clip(np.asarray(opacities, dtype=np.float64), 0.05, 1.0)
    N = len(pts)

    alphas = np.full((N, num_classes), float(alpha_prior), dtype=np.float64)
    view_counts = np.zeros(N, dtype=np.int32)

    for view in views:
        cam = view["camera"]
        H, W = cam["height"], cam["width"]
        depth_map = view["depth_map"]
        probs_2d = view["probs_2d"]
        hard_2d = view["hard_2d"]

        p_cam = pts @ cam["R_w2c"].T + cam["t_w2c"]
        z = p_cam[:, 2]
        valid = z > 0.25
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            continue

        zv = z[idx]
        u = np.floor(cam["fx"] * (p_cam[idx, 0] / zv) + cam["cx"]).astype(np.int32)
        v = np.floor(cam["fy"] * (p_cam[idx, 1] / zv) + cam["cy"]).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx, u, v, zv = idx[in_img], u[in_img], v[in_img], zv[in_img]

        d_obs = depth_map[v, u]
        vis = np.isfinite(d_obs) & (np.abs(zv - d_obs) <= depth_tol_m) & (hard_2d[v, u] >= 0)
        if not np.any(vis):
            continue

        idx, u, v, zv, d_obs = idx[vis], u[vis], v[vis], zv[vis], d_obs[vis]
        w_vis = opa[idx] * np.exp(-np.abs(zv - d_obs) / 0.15)
        view_counts[idx] += 1

        if mode == "hard_vote":
            c_obs = hard_2d[v, u]
            np.add.at(alphas, (idx, c_obs), w_vis)
        else:
            p_obs = probs_2d[v, u].astype(np.float64)  # (M, K)
            alphas[idx] += w_vis[:, None] * p_obs

    # Với các hạt chưa từng xuất hiện trong góc nhìn nào
    if fallback_labels is not None:
        unseen = view_counts == 0
        if np.any(unseen):
            fb = np.asarray(fallback_labels, dtype=np.int32)[unseen]
            alphas[unseen, fb] += 0.35

    strength = np.sum(alphas, axis=1, keepdims=True)
    probs = alphas / np.clip(strength, 1e-12, None)
    uncertainty = np.clip(num_classes / np.clip(strength[:, 0], 1e-12, None), 0.0, 1.0)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    pred_labels = np.argmax(probs, axis=1).astype(np.int32)

    return LiftedSemantics(
        alphas=alphas,
        probs=probs,
        uncertainty=uncertainty,
        entropy=entropy,
        pred_labels=pred_labels,
        view_counts=view_counts,
    )


def evaluate_lifting_metrics(
    lifted: LiftedSemantics,
    gt_labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
    only_observed: bool = True,
) -> Dict[str, float]:
    """Tính độ chính xác, macro-F1, Brier score và ECE cho Pilot P6."""
    gt = np.asarray(gt_labels, dtype=np.int32)
    mask = (lifted.view_counts > 0) if only_observed else np.ones(len(gt), dtype=bool)
    if not np.any(mask):
        mask = np.ones(len(gt), dtype=bool)

    y_true = gt[mask]
    y_pred = lifted.pred_labels[mask]
    probs = lifted.probs[mask]

    acc = float(np.mean(y_true == y_pred))

    # Macro-F1 trên các lớp thực sự có mặt trong gt
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        if tp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # Multi-class Brier score
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))

    # Expected Calibration Error (10 bins)
    confs = np.max(probs, axis=1)
    correct = (y_pred == y_true).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_bin = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if np.any(in_bin):
            ece += float(np.mean(in_bin)) * abs(float(np.mean(correct[in_bin])) - float(np.mean(confs[in_bin])))

    return {
        "coverage_pct": round(100.0 * float(np.mean(lifted.view_counts > 0)), 2),
        "overall_acc_pct": round(100.0 * acc, 2),
        "macro_f1_pct": round(100.0 * macro_f1, 2),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "mean_uncertainty": round(float(np.mean(lifted.uncertainty[mask])), 4),
        "mean_views_per_gs": round(float(np.mean(lifted.view_counts[mask])), 2),
    }
