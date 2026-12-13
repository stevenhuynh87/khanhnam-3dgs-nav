# -*- coding: utf-8 -*-
"""
pilot_p6_lifting.py
Sprint S05 — Pilot P6: Đánh giá độ chính xác Multi-View Semantic Lifting
(Hard-Vote vs Soft-Probability Dirichlet Lifting) dưới các mức nhiễu phân đoạn 2D có kiểm soát
(Plan B theo Issue #5) trên Replica (room0, office0) & HM3D-Semantics (f0, f1).
Xuất bảng kết quả: results/S05/lifting_acc.csv
"""

import csv
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint05.src.lift import (
    evaluate_lifting_metrics,
    generate_orbit_cameras,
    lift_multiview_semantics,
    render_multiview_semantic_observations,
)

SCENES = ["room0", "office0", "hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"]
NOISE_LEVELS = [0.0, 0.10, 0.20, 0.30]


def run_pilot_p6(num_views: int = 24, seed: int = 2026) -> str:
    loader = ReplicaGSLoader()
    rows = []

    print("=" * 102)
    print(f"  PILOT P6 — DO CHINH XAC SEMANTIC LIFTING (Hard-Vote vs Soft-Dirichlet, {num_views} views)")
    print("=" * 102)

    for sc in SCENES:
        gmap = loader.load_scene(sc, use_v1_semantic=True)
        cams = generate_orbit_cameras(
            gmap.bounds, gmap.z_floor, num_views=num_views, width=160, height=120
        )
        for nr in NOISE_LEVELS:
            views = render_multiview_semantic_observations(
                gmap.means, gmap.sem_labels, cams, noise_rate=nr, seed=seed
            )
            for mode in ("hard_vote", "soft_dirichlet"):
                lifted = lift_multiview_semantics(
                    gmap.means, gmap.opacities, views, mode=mode, alpha_prior=0.05
                )
                m = evaluate_lifting_metrics(lifted, gmap.sem_labels, only_observed=True)
                row = {
                    "scene_name": sc,
                    "noise_2d_pct": int(round(nr * 100)),
                    "lifting_mode": mode,
                    "num_views": num_views,
                    **m,
                }
                rows.append(row)
                print(
                    f" {sc:<20} | noise={row['noise_2d_pct']:2d}% | {mode:<14} | "
                    f"Cov={row['coverage_pct']:5.1f}% | Acc={row['overall_acc_pct']:5.2f}% | "
                    f"F1={row['macro_f1_pct']:5.2f}% | Brier={row['brier_score']:.4f} | ECE={row['ece']:.4f}"
                )

    out_csv = os.path.join(ROOT_DIR, "results", "S05", "lifting_acc.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 102)
    print(f"[V] Da luu bang lifting accuracy Pilot P6 ({len(rows)} dong): {out_csv}")
    return out_csv


if __name__ == "__main__":
    run_pilot_p6()
