# -*- coding: utf-8 -*-
"""
metrics.py
Sprint S06 — Task 3: Chuẩn hóa đầy đủ bộ chỉ số đánh giá điều hướng & hiệu chuẩn:
  - SR (Success Rate %), SPL (Anderson et al., 2018), CR (Collision Rate %)
  - violation_rate_pct (va chạm hình học d_SDF < r_robot)
  - SSV (Semantic Safety Violation: ssv_rate_pct, ssv_weighted, ssv_fragile_pct)
    khớp định nghĩa chính thức tại docs/metrics_ssv.md
  - ECE (Expected Calibration Error) & Brier Score cho SemCal v0 (Pilot P5)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree

# Biên an toàn m_k (m) và trọng số rủi ro w_k theo docs/taxonomy.yaml
CLASS_SAFETY_MARGINS: Dict[int, float] = {
    0: 0.00,  # floor
    1: 0.00,  # rug
    2: 0.15,  # wall
    3: 0.12,  # furniture
    4: 0.10,  # soft_obstacle (alias curtain_plant)
    5: 0.25,  # fragile_electronic
}

CLASS_RISK_WEIGHTS: Dict[int, float] = {
    0: 0.00,
    1: 0.15,
    2: 1.00,
    3: 0.85,
    4: 0.55,
    5: 1.50,
}

OBSTACLE_CLASSES = (2, 3, 4, 5)


def compute_spl(success: bool, path_length_m: float, shortest_path_m: float) -> float:
    """Tính Success weighted by Path Length (Anderson et al., 2018)."""
    if not success:
        return 0.0
    denom = max(float(path_length_m), float(shortest_path_m), 1e-6)
    return float(shortest_path_m) / denom


def compute_ece_and_brier(
    probs: np.ndarray,
    gt_labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, float]:
    """
    Tính Expected Calibration Error (ECE), Brier Score, Overall Accuracy (%) và Macro-F1 (%).
    """
    probs = np.asarray(probs, dtype=np.float64)
    gt = np.asarray(gt_labels, dtype=np.int32)
    n_samples, num_classes = probs.shape
    if n_samples == 0:
        return {"overall_acc_pct": 0.0, "macro_f1_pct": 0.0, "brier_score": 0.0, "ece": 0.0}

    pred = np.argmax(probs, axis=1)
    acc_pct = 100.0 * float(np.mean(pred == gt))

    # Macro-F1 trên các lớp thực sự xuất hiện trong gt
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(np.sum((pred == c) & (gt == c)))
        fp = int(np.sum((pred == c) & (gt != c)))
        fn = int(np.sum((pred != c) & (gt == c)))
        if (tp + fn) > 0:
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1_pct = 100.0 * float(np.mean(f1s)) if f1s else 0.0

    # Multi-class Brier Score
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n_samples), gt] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Expected Calibration Error (ECE)
    conf = np.max(probs, axis=1)
    correct = (pred == gt).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = bins[bi], bins[bi + 1]
        in_bin = (conf > lo) & (conf <= hi) if bi > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n_samples) * abs(float(np.mean(correct[in_bin])) - float(np.mean(conf[in_bin])))

    return {
        "overall_acc_pct": round(acc_pct, 2),
        "macro_f1_pct": round(macro_f1_pct, 2),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
    }


class SemanticSafetyEvaluator:
    """
    Đánh giá SSV (Semantic Safety Violation) dọc quỹ đạo 2D trên bản đồ 3DGS có nhãn GT 6 lớp.
    Xem định nghĩa toán học tại docs/metrics_ssv.md.
    """

    def __init__(
        self,
        means_xy: np.ndarray,
        sem_labels: np.ndarray,
        z_rel: Optional[np.ndarray] = None,
        opacities: Optional[np.ndarray] = None,
        robot_radius: float = 0.25,
        z_min: float = 0.15,
        z_max: float = 1.30,
        opacity_threshold: float = 0.20,
    ):
        self.robot_radius = float(robot_radius)
        mask = np.ones(len(means_xy), dtype=bool)
        if z_rel is not None:
            mask &= (z_rel >= z_min) & (z_rel <= z_max)
        if opacities is not None:
            mask &= opacities > opacity_threshold

        pts = np.asarray(means_xy[mask], dtype=np.float64)
        lbl = np.asarray(sem_labels[mask], dtype=np.int32)

        self.class_trees: Dict[int, Optional[cKDTree]] = {}
        self.class_counts: Dict[int, int] = {}
        for k in OBSTACLE_CLASSES:
            sub = pts[lbl == k]
            self.class_counts[k] = int(len(sub))
            self.class_trees[k] = cKDTree(sub) if len(sub) > 0 else None

    def evaluate_ssv(
        self,
        traj_xy: np.ndarray,
        margins: Optional[Dict[int, float]] = None,
        weights: Optional[Dict[int, float]] = None,
    ) -> Dict[str, float]:
        """Tính ssv_rate_pct, ssv_weighted, ssv_fragile_pct và khoảng cách tối thiểu tới lớp dễ vỡ."""
        pts = np.asarray(traj_xy, dtype=np.float64)
        if len(pts) == 0:
            return {
                "ssv_rate_pct": 0.0,
                "ssv_weighted": 0.0,
                "ssv_fragile_pct": 0.0,
                "ssv_curtain_pct": 0.0,
                "min_fragile_dist_m": 99.0,
            }

        m_map = CLASS_SAFETY_MARGINS if margins is None else margins
        w_map = CLASS_RISK_WEIGHTS if weights is None else weights

        n_steps = len(pts)
        any_viol = np.zeros(n_steps, dtype=bool)
        weighted_sum = np.zeros(n_steps, dtype=np.float64)
        fragile_viol = np.zeros(n_steps, dtype=bool)
        curtain_viol = np.zeros(n_steps, dtype=bool)
        min_fragile_dist = 99.0

        for k in OBSTACLE_CLASSES:
            tree = self.class_trees.get(k)
            if tree is None:
                continue
            d_k, _ = tree.query(pts, k=1)
            m_k = float(m_map.get(k, 0.10))
            w_k = float(w_map.get(k, 1.0))
            thresh = self.robot_radius + m_k
            viol_k = d_k < thresh
            any_viol |= viol_k
            if m_k > 1e-6:
                weighted_sum += w_k * np.maximum(0.0, (thresh - d_k) / m_k)
            else:
                weighted_sum += w_k * viol_k.astype(np.float64)
            if k == 5:
                fragile_viol = viol_k
                min_fragile_dist = float(np.min(d_k) - self.robot_radius)
            elif k == 4:
                curtain_viol = viol_k

        return {
            "ssv_rate_pct": round(100.0 * float(np.mean(any_viol)), 2),
            "ssv_weighted": round(float(np.mean(weighted_sum)), 4),
            "ssv_fragile_pct": round(100.0 * float(np.mean(fragile_viol)), 2),
            "ssv_curtain_pct": round(100.0 * float(np.mean(curtain_viol)), 2),
            "min_fragile_dist_m": round(min_fragile_dist, 4),
        }


def aggregate_navigation_metrics(rows: List[Dict]) -> Dict[str, float]:
    """Tổng hợp SR, SPL, CR, violation_rate_pct, SSV và độ trễ trên một tập episode."""
    if not rows:
        return {}
    n = len(rows)
    sr = 100.0 * sum(1 for r in rows if r["success"]) / n
    cr = 100.0 * sum(1 for r in rows if not r["is_collision_free"]) / n
    spl = float(np.mean([r["spl"] for r in rows]))
    viol = float(np.mean([r["violation_rate_pct"] for r in rows]))
    ssv_rate = float(np.mean([r.get("ssv_rate_pct", 0.0) for r in rows]))
    ssv_w = float(np.mean([r.get("ssv_weighted", 0.0) for r in rows]))
    ssv_frag = float(np.mean([r.get("ssv_fragile_pct", 0.0) for r in rows]))
    min_clr = float(np.mean([r["min_clearance_m"] for r in rows]))
    return {
        "num_episodes": n,
        "sr_pct": round(sr, 2),
        "cr_pct": round(cr, 2),
        "spl": round(spl, 4),
        "violation_rate_pct": round(viol, 2),
        "ssv_rate_pct": round(ssv_rate, 2),
        "ssv_weighted": round(ssv_w, 4),
        "ssv_fragile_pct": round(ssv_frag, 2),
        "min_clearance_m": round(min_clr, 4),
    }
