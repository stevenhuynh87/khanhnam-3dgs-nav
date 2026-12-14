# -*- coding: utf-8 -*-
"""
run_baselines.py
Evaluator chuẩn Sprint S04:
Chạy đồng bộ Baseline B1, B3, B4 (Splat-Nav / Plan B), B5 trên bộ 2 scene x 50 episode
(mặc định room0 & office0) bằng UnicycleSim + CollisionGT, xuất kết quả ra:
  - results/S04/baselines.parquet
  - Sprint04/logs/baselines_summary.json
"""

import os
import sys
import json
import argparse
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import (  # noqa: E402
    EpisodeResult,
    load_s04_config,
    load_scene_episodes,
    CollisionGT,
    ReplicaGSLoader,
    UnicycleSim,
)
from Sprint04.src.baseline_b1_occupancy_astar import OccupancyAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b3_semantic_astar import HardSemanticAStarPlanner  # noqa: E402
from Sprint04.src.baseline_b4_splatnav import SplatNavOrPlanBPlanner, detect_external_b4_backend, run_pilot_p3_audit  # noqa: E402
from Sprint04.src.baseline_b5_geometric_cbf import GeometricCBFPlanner  # noqa: E402


PLANNER_REGISTRY = {
    "B1": OccupancyAStarPlanner,
    "B3": HardSemanticAStarPlanner,
    "B4": SplatNavOrPlanBPlanner,
    "B5": GeometricCBFPlanner,
}


def build_planner(baseline_id: str, gmap, cfg: Dict):
    robot_cfg = cfg["robot"]
    grid_cfg = cfg["grid_planner"]
    cbf_cfg = cfg["cbf_geometric"]

    if baseline_id == "B1":
        return OccupancyAStarPlanner(
            gmap,
            resolution=grid_cfg["resolution_m"],
            robot_radius=robot_cfg["radius_m"],
            inflation_margin=grid_cfg["inflation_margin_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
    if baseline_id == "B3":
        return HardSemanticAStarPlanner(
            gmap,
            resolution=grid_cfg["resolution_m"],
            robot_radius=robot_cfg["radius_m"],
            inflation_margin=grid_cfg["inflation_margin_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
    if baseline_id == "B4":
        return SplatNavOrPlanBPlanner(
            gmap,
            robot_radius=robot_cfg["radius_m"],
            resolution=grid_cfg["resolution_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
        )
    if baseline_id == "B5":
        return GeometricCBFPlanner(
            gmap,
            robot_radius=robot_cfg["radius_m"],
            z_min=robot_cfg["z_min_m"],
            z_max=robot_cfg["z_max_m"],
            opacity_threshold=grid_cfg["opacity_threshold"],
            gamma=cbf_cfg["gamma"],
            lookahead_offset=cbf_cfg["lookahead_offset_m"],
            top_k=cbf_cfg["top_k_gaussians"],
            safety_margin=cbf_cfg["safety_margin_m"],
        )
    raise ValueError(f"Baseline ID không hợp lệ: {baseline_id}")


def evaluate_baselines(
    baselines: List[str],
    scenes: List[str],
    episodes_per_scene: int,
    cfg: Dict,
    use_v1_semantic: bool = True,
) -> pd.DataFrame:
    loader = ReplicaGSLoader()
    robot_cfg = cfg["robot"]
    rows: List[Dict] = []

    print("=" * 88)
    print(
        f"  CHAY BENCHMARK SPRINT S04 | Baselines={baselines} | Scenes={scenes} | "
        f"{episodes_per_scene} eps/scene | v1_sem={use_v1_semantic}"
    )
    print("=" * 88)

    for scene_name in scenes:
        gmap = loader.load_scene(scene_name, use_v1_semantic=use_v1_semantic)
        uniq_cls = sorted(np.unique(gmap.sem_labels).tolist())
        print(f"  [Scene] {scene_name:<18} | sem_source={gmap.semantic_source:<15} | classes={uniq_cls}")
        col_gt = CollisionGT(scene_name, robot_radius=robot_cfg["radius_m"])
        episodes = load_scene_episodes(scene_name, limit=episodes_per_scene)
        sim = UnicycleSim(
            dt=robot_cfg["dt_s"],
            v_max=robot_cfg["v_max_mps"],
            omega_max=robot_cfg["omega_max_radps"],
            robot_radius=robot_cfg["radius_m"],
        )

        for bid in baselines:
            planner = build_planner(bid, gmap, cfg)
            ep_results: List[EpisodeResult] = []
            for ep in episodes:
                res = planner.run_episode(ep, col_gt, sim)
                ep_results.append(res)
                rows.append(res.to_dict())

            sr = 100.0 * np.mean([r.success for r in ep_results])
            spl = float(np.mean([r.spl for r in ep_results]))
            viol = float(np.mean([r.violation_rate_pct for r in ep_results]))
            clr = float(np.mean([r.min_clearance_m for r in ep_results]))
            p50 = float(np.median([r.plan_latency_p50_ms for r in ep_results]))
            p99 = float(np.percentile([r.plan_latency_p99_ms for r in ep_results], 99))
            print(
                f" [{bid}] {scene_name:<7} ({len(episodes)} eps) | "
                f"SR: {sr:5.1f}% | SPL: {spl:.3f} | Viol: {viol:5.2f}% | "
                f"MinClr: {clr:+.3f}m | Lat P50/P99: {p50:.2f}/{p99:.2f} ms",
                flush=True,
            )

    return pd.DataFrame(rows)


def summarize_dataframe(df: pd.DataFrame) -> List[Dict]:
    summary = []
    for (bid, bname, scene), grp in df.groupby(["baseline_id", "baseline_name", "scene_name"], sort=False):
        summary.append({
            "baseline_id": bid,
            "baseline_name": bname,
            "scene_name": scene,
            "num_episodes": int(len(grp)),
            "sr_pct": round(100.0 * float(grp["success"].mean()), 2),
            "goal_reached_pct": round(100.0 * float(grp["goal_reached"].mean()), 2),
            "collision_free_pct": round(100.0 * float(grp["is_collision_free"].mean()), 2),
            "spl": round(float(grp["spl"].mean()), 4),
            "violation_rate_pct": round(float(grp["violation_rate_pct"].mean()), 2),
            "min_clearance_m": round(float(grp["min_clearance_m"].mean()), 4),
            "avg_path_length_m": round(float(grp["path_length_m"].mean()), 4),
            "latency_p50_ms": round(float(grp["plan_latency_p50_ms"].median()), 3),
            "latency_p99_ms": round(float(grp["plan_latency_p99_ms"].quantile(0.99)), 3),
            "planner_status": str(grp["planner_status"].iloc[0]),
        })
    return summary


def main():
    cfg = load_s04_config()
    b4_mode, b4_name = detect_external_b4_backend()
    run_pilot_p3_audit(save_log=True)
    default_baselines = ["B1", "B3", "B4", "B5"] if b4_mode.startswith("external_") else ["B1", "B3", "B5"]

    parser = argparse.ArgumentParser(description="Chạy Baseline B1, B3, (B4 nếu khả dụng), B5 cho Sprint S04")
    parser.add_argument("--baselines", nargs="+", default=default_baselines, choices=["B1", "B3", "B4", "B5"])
    parser.add_argument("--scenes", nargs="+", default=cfg["benchmark_scenes"])
    parser.add_argument("--episodes", type=int, default=cfg["episodes_per_scene"])
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, cfg["outputs"]["parquet_path"]))
    parser.add_argument("--summary", default=os.path.join(ROOT_DIR, "Sprint04", "logs", "baselines_summary.json"))
    parser.add_argument("--no-v1-semantic", action="store_true", help="Tắt nạp nhãn 6 lớp Replica-Dataset v1.0")
    args = parser.parse_args()

    if "B4" not in args.baselines and not b4_mode.startswith("external_"):
        print(
            f"[INFO] Pilot P3 (B4 Splat-Nav/SAFER-Splat): {b4_mode} -> "
            "Theo quy tac Issue #4, dung B5 (Geom-CBF-QP) lam baseline 3DGS, khong dat ten B4 cho planner moi."
        )

    df = evaluate_baselines(
        args.baselines,
        args.scenes,
        args.episodes,
        cfg,
        use_v1_semantic=not args.no_v1_semantic,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_parquet(args.out, index=False)

    summary = summarize_dataframe(df)
    summary_path = args.summary
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("-" * 88)
    print(f"[V] Da luu {len(df)} dong ket qua vao: {args.out}")
    print(f"[V] Da luu bang tom tat vao: {summary_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
