# -*- coding: utf-8 -*-
"""
semcal_v0.py
Sprint S06 — Task 2 & Pilot P5: SemCal v0 (MLP + Cross-Entropy) hiệu chuẩn xác suất ngữ nghĩa 3DGS.
Theo Issue #6:
  - Kiến trúc S06: MLP + Cross-Entropy (phần Evidential / Dirichlet thuộc Sprint S07).
  - Huấn luyện trên 3 scene Replica-Dataset v1.0 (room0, room1, room2 — đủ 6 lớp 0..5)
    và đánh giá trên 1 scene val độc lập (office0 — đủ 6 lớp 0..5).
  - Xuất checkpoint: Sprint06/checkpoints/semcal_v0.pt (và log Sprint06/logs/pilot_p5_semcal_v0.json).
"""

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint05.src.lift import (
    NUM_CLASSES,
    generate_orbit_cameras,
    lift_multiview_semantics,
    render_multiview_semantic_observations,
)
from Sprint06.src.metrics import compute_ece_and_brier

FEATURE_DIM = 12  # [6 soft probs, 1 entropy, 1 uncertainty, 1 log1p(views), 1 z_rel, 2 log_scale_xy/z]


def extract_semcal_features(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    view_counts: np.ndarray,
    z_rel: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Trích xuất vector đặc trưng 12 chiều chuẩn hóa cho mỗi hạt Gaussian."""
    p = np.clip(np.asarray(probs, dtype=np.float32), 1e-6, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    entropy = -np.sum(p * np.log(p), axis=1, keepdims=True) / np.log(float(NUM_CLASSES))
    unc = np.asarray(uncertainty, dtype=np.float32).reshape(-1, 1)
    vc = np.log1p(np.asarray(view_counts, dtype=np.float32)).reshape(-1, 1) / 3.5
    zr = np.clip(np.asarray(z_rel, dtype=np.float32), -0.5, 3.0).reshape(-1, 1) / 3.0
    sc = np.asarray(scales, dtype=np.float32)
    s_xy = np.log(np.clip(np.sqrt(sc[:, 0] * sc[:, 1]), 1e-4, 1.0)).reshape(-1, 1) / 5.0
    s_z = np.log(np.clip(sc[:, 2], 1e-4, 1.0)).reshape(-1, 1) / 5.0
    return np.concatenate([p, entropy, unc, vc, zr, s_xy, s_z], axis=1).astype(np.float32)


class SemCalV0MLP(nn.Module):
    """SemCal v0: MLP nhẹ (12 -> 64 -> 64 -> 6) huấn luyện bằng Cross-Entropy (CE)."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 64, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )
        # Residual skip từ log-prob đầu vào giúp hội tụ nhanh và bảo toàn thứ tự lớp
        self.alpha_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw_p = torch.clamp(x[:, : self.num_classes], min=1e-5)
        base_logits = torch.log(raw_p)
        return self.alpha_skip * base_logits + self.net(x)

    @torch.no_grad()
    def predict_probs(self, feats: np.ndarray) -> np.ndarray:
        self.eval()
        xt = torch.from_numpy(np.asarray(feats, dtype=np.float32))
        logits = self.forward(xt)
        return F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)


def _prepare_scene_dataset(
    loader: ReplicaGSLoader,
    scene_name: str,
    noise_rate: float = 0.25,
    num_views: int = 24,
    seed: int = 2026,
) -> Dict:
    gmap = loader.load_scene(scene_name, use_v1_semantic=True)
    cams = generate_orbit_cameras(gmap.bounds, gmap.z_floor, num_views=num_views, width=160, height=120)
    views = render_multiview_semantic_observations(
        gmap.means, gmap.sem_labels, cams, noise_rate=noise_rate, seed=seed
    )
    soft_res = lift_multiview_semantics(
        gmap.means, gmap.opacities, views, mode="soft_dirichlet", alpha_prior=0.05
    )
    hard_res = lift_multiview_semantics(
        gmap.means, gmap.opacities, views, mode="hard_vote", alpha_prior=0.05
    )
    obs = soft_res.view_counts > 0
    z_rel = gmap.compute_relative_height()
    feats = extract_semcal_features(
        soft_res.probs[obs],
        soft_res.uncertainty[obs],
        soft_res.view_counts[obs],
        z_rel[obs],
        gmap.scales[obs],
    )
    return {
        "scene_name": scene_name,
        "semantic_source": gmap.semantic_source,
        "feats": feats,
        "gt": gmap.sem_labels[obs].astype(np.int64),
        "soft_probs": soft_res.probs[obs],
        "hard_probs": hard_res.probs[obs],
        "obs_count": int(np.sum(obs)),
        "class_counts": {str(c): int(np.sum(gmap.sem_labels[obs] == c)) for c in range(NUM_CLASSES)},
    }


def train_and_eval_pilot_p5(
    train_scenes: Tuple[str, ...] = ("room0", "room1", "room2"),
    val_scene: str = "office0",
    noise_rate: float = 0.25,
    epochs: int = 25,
    batch_size: int = 2048,
    lr: float = 3e-3,
    seed: int = 2026,
) -> Dict:
    """Chạy Pilot P5: Train SemCal v0 (MLP + CE) trên 3 scene Replica v1.0, val trên office0."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    loader = ReplicaGSLoader()
    t0 = time.perf_counter()

    train_data = [
        _prepare_scene_dataset(loader, sc, noise_rate=noise_rate, seed=seed + idx)
        for idx, sc in enumerate(train_scenes)
    ]
    val_data = _prepare_scene_dataset(loader, val_scene, noise_rate=noise_rate, seed=seed + 99)

    X_tr = np.concatenate([d["feats"] for d in train_data], axis=0)
    y_tr = np.concatenate([d["gt"] for d in train_data], axis=0)
    X_val = val_data["feats"]
    y_val = val_data["gt"]

    model = SemCalV0MLP(in_dim=FEATURE_DIM, hidden_dim=64, num_classes=NUM_CLASSES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    n_tr = len(X_tr)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            optimizer.step()

    train_time_s = time.perf_counter() - t0

    # Đánh giá trên scene val độc lập (office0 — đủ 6 lớp thật Replica v1.0)
    val_semcal_probs = model.predict_probs(X_val)
    m_hard = compute_ece_and_brier(val_data["hard_probs"], y_val)
    m_soft = compute_ece_and_brier(val_data["soft_probs"], y_val)
    m_semcal = compute_ece_and_brier(val_semcal_probs, y_val)

    # Lưu checkpoint tại Sprint06/checkpoints/semcal_v0.pt
    ckpt_dir = os.path.join(ROOT_DIR, "Sprint06", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "semcal_v0.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_dim": FEATURE_DIM,
            "hidden_dim": 64,
            "num_classes": NUM_CLASSES,
            "train_scenes": list(train_scenes),
            "val_scene": val_scene,
            "noise_rate": noise_rate,
            "val_metrics": m_semcal,
        },
        ckpt_path,
    )

    report = {
        "architecture": "SemCal v0 (MLP 12->64->64->6 + Residual Log-Prob + Cross-Entropy)",
        "train_scenes": list(train_scenes),
        "val_scene": val_scene,
        "gt_source": val_data["semantic_source"],
        "noise_2d_pct": int(round(noise_rate * 100)),
        "train_samples": int(n_tr),
        "val_samples": int(len(X_val)),
        "val_class_counts": val_data["class_counts"],
        "train_time_s": round(train_time_s, 2),
        "checkpoint_path": "Sprint06/checkpoints/semcal_v0.pt",
        "val_comparison": {
            "hard_vote": m_hard,
            "soft_dirichlet_uncalibrated": m_soft,
            "semcal_v0_mlp_ce": m_semcal,
        },
        "ece_reduction_vs_hard_vote_pct": round(
            100.0 * (m_hard["ece"] - m_semcal["ece"]) / max(m_hard["ece"], 1e-6), 2
        ),
        "ece_reduction_vs_soft_dirichlet_pct": round(
            100.0 * (m_soft["ece"] - m_semcal["ece"]) / max(m_soft["ece"], 1e-6), 2
        ),
    }

    log_dir = os.path.join(ROOT_DIR, "Sprint06", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "pilot_p5_semcal_v0.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 96)
    print(f"  PILOT P5 — SEMCAL v0 (MLP + CE) | Train={list(train_scenes)} | Val={val_scene} (Replica v1.0 6-class)")
    print("=" * 96)
    for name, m in report["val_comparison"].items():
        print(
            f"  {name:<28} | Acc={m['overall_acc_pct']:6.2f}% | MacroF1={m['macro_f1_pct']:6.2f}% | "
            f"Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f}"
        )
    print(f"  [V] Saved checkpoint: {ckpt_path} ({os.path.getsize(ckpt_path):,} bytes)")
    print(f"  [V] Saved log       : {log_path}")
    print("=" * 96)
    return report


def load_semcal_v0(ckpt_path: str) -> SemCalV0MLP:
    """Nạp checkpoint semcal_v0.pt để suy luận."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SemCalV0MLP(
        in_dim=int(ckpt.get("in_dim", FEATURE_DIM)),
        hidden_dim=int(ckpt.get("hidden_dim", 64)),
        num_classes=int(ckpt.get("num_classes", NUM_CLASSES)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    train_and_eval_pilot_p5()
