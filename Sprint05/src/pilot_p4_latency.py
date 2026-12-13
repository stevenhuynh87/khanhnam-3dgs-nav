# -*- coding: utf-8 -*-
"""
pilot_p4_latency.py
Sprint S05 — Pilot P4: Đo độ trễ P50 / P95 / P99 (ms) của truy vấn trường PSSF v1
(Brute-Force O(N) vs SpatialHash2D O(1)) và bước điều khiển PSSF-CBF-QP trên 5 cảnh thật.
Xuất bảng kết quả: results/S05/latency.csv
"""

import csv
import os
import sys
import time
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if S03_DIR not in sys.path:
    sys.path.insert(0, S03_DIR)

from Sprint03.src.replica_loader import ReplicaGSLoader
from Sprint03.src.collision_gt import CollisionGT
from Sprint05.src.lift import NUM_CLASSES
from Sprint05.src.pssf import PSSFField, PSSFController

SCENES = ["room0", "office0", "room2", "hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"]


def _one_hot_with_smoothing(labels: np.ndarray, eps: float = 0.05) -> np.ndarray:
    probs = np.full((len(labels), NUM_CLASSES), eps / NUM_CLASSES, dtype=np.float64)
    probs[np.arange(len(labels)), labels] += 1.0 - eps
    return probs


def run_pilot_p4(num_queries: int = 200, seed: int = 2026) -> str:
    loader = ReplicaGSLoader()
    rng = np.random.default_rng(seed)
    rows = []

    print("=" * 96)
    print(f"  PILOT P4 — DO DO TRE PSSF v1 (P50 / P95 / P99 ms, {num_queries} truy van/canh)")
    print("=" * 96)

    for sc in SCENES:
        gmap = loader.load_scene(sc, use_v1_semantic=True)
        col_gt = CollisionGT(sc, robot_radius=0.25)
        probs = _one_hot_with_smoothing(gmap.sem_labels, eps=0.05)
        unc = np.full(gmap.num_gaussians, 0.12, dtype=np.float64)

        t_build0 = time.perf_counter()
        pssf = PSSFField(
            gmap.means, gmap.scales, gmap.rotations, gmap.opacities,
            probs, sem_uncertainty=unc, z_rel=gmap.compute_relative_height(),
            cell_size=0.50, query_radius=1.50,
        )
        build_ms = (time.perf_counter() - t_build0) * 1000.0
        ctrl = PSSFController(pssf, gamma=2.0)

        # Lấy mẫu điểm truy vấn trong vùng không gian tự do (sdf > 0.25)
        sdf = col_gt._sdf_grid
        res = float(col_gt._sdf_res)
        ox, oy = float(col_gt._sdf_origin[0]), float(col_gt._sdf_origin[1])
        ys, xs = np.where(sdf > 0.25)
        pick = rng.integers(0, len(xs), size=num_queries)
        q_xy = np.stack([ox + (xs[pick] + 0.5) * res, oy + (ys[pick] + 0.5) * res], axis=-1)
        q_th = rng.uniform(-np.pi, np.pi, size=num_queries)

        # Warmup
        pssf.query(float(q_xy[0, 0]), float(q_xy[0, 1]), use_spatial_hash=True)
        ctrl.compute_safe_control(float(q_xy[0, 0]), float(q_xy[0, 1]), float(q_th[0]), (0.6, 0.2))

        for mode in ("PSSF_BruteForce", "PSSF_SpatialHash", "PSSF_CBF_QP_Step"):
            lats = []
            cands = []
            for i in range(num_queries):
                x, y, th = float(q_xy[i, 0]), float(q_xy[i, 1]), float(q_th[i])
                if mode == "PSSF_BruteForce":
                    t0 = time.perf_counter()
                    _, _, nc = pssf.query(x, y, use_spatial_hash=False)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    cands.append(nc)
                elif mode == "PSSF_SpatialHash":
                    t0 = time.perf_counter()
                    _, _, nc = pssf.query(x, y, use_spatial_hash=True)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    cands.append(nc)
                else:
                    _, _, _, dt_ms = ctrl.compute_safe_control(x, y, th, (0.6, 0.2))
                    lats.append(dt_ms)
                    cands.append(0)

            arr = np.asarray(lats, dtype=np.float64)
            row = {
                "scene_name": sc,
                "mode": mode,
                "total_gaussians": int(gmap.num_gaussians),
                "active_gaussians": int(pssf.num_active_gaussians),
                "hash_cells": int(pssf.spatial_hash.num_cells),
                "build_ms": round(build_ms, 2),
                "avg_candidates": round(float(np.mean(cands)), 1),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "hz_at_p50": round(1000.0 / max(float(np.percentile(arr, 50)), 1e-4), 1),
            }
            rows.append(row)
            print(
                f" {sc:<20} | {mode:<17} | Active={row['active_gaussians']:5d} | "
                f"Cand={row['avg_candidates']:7.1f} | P50/P95/P99={row['p50_ms']:6.3f}/{row['p95_ms']:6.3f}/{row['p99_ms']:6.3f} ms"
            )

    out_csv = os.path.join(ROOT_DIR, "results", "S05", "latency.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 96)
    print(f"[V] Da luu bang latency Pilot P4 ({len(rows)} dong): {out_csv}")
    return out_csv


if __name__ == "__main__":
    run_pilot_p4()
