# -*- coding: utf-8 -*-
"""
train_replica_s03.py
Task 6 (Sprint S03): Huấn luyện thật 6 scene Replica RGB-D còn lại
(room1, room2, office1, office2, office3, office4) bằng gsplat==1.5.3 trong Docker GPU,
xuất đủ 62 thuộc tính SH bậc 3 (248 byte/Gaussian) theo đúng giao thức Pilot P2 ở S02,
và đồng bộ 2 scene đã train ở S02 (room0, office0) vào Sprint03/models/ -> đủ 8 scene .ply thật.
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

import torch
import gsplat

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S02_DIR = os.path.join(ROOT_DIR, "Sprint02")
S03_DIR = os.path.join(ROOT_DIR, "Sprint03")
sys.path.insert(0, S02_DIR)

from train_replica_pilot import train_standard_3dgs  # noqa: E402

REMAINING_6_SCENES = ["room1", "room2", "office1", "office2", "office3", "office4"]
ALL_8_SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 6 remaining Replica 3DGS scenes (62-prop SH3 PLY)")
    parser.add_argument("--data_root", default="data/Replica")
    parser.add_argument("--scenes", nargs="+", default=REMAINING_6_SCENES, choices=ALL_8_SCENES)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--num_init", type=int, default=35000)
    parser.add_argument("--sh_degree", type=int, default=3)
    args = parser.parse_args()

    data_root = os.path.join(ROOT_DIR, args.data_root) if not os.path.isabs(args.data_root) else args.data_root
    models_dir = os.path.join(S03_DIR, "models")
    logs_dir = os.path.join(S03_DIR, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("=" * 96)
    print(f"  SPRINT S03: HUAN LUYEN THAT 3DGS ({len(args.scenes)} SCENE REPLICA CON LAI, 62-PROP SH3 PLY)")
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  PyTorch   : {torch.__version__} | CUDA: {torch.version.cuda} | gsplat: {gsplat.__version__}")
    print(f"  GPU       : {torch.cuda.get_device_name(0)} (Laptop ca nhan, 6GB VRAM)")
    print(f"  Scenes    : {args.scenes} | steps={args.steps:,} | init={args.num_init:,} | sh_degree={args.sh_degree}")
    print("=" * 96, flush=True)

    # 1. Sao chép 2 mô hình thật full-res 30k (62-prop SH3) từ Sprint02/models/ sang Sprint03/models/
    s02_metrics_path = os.path.join(S02_DIR, "logs", "pilot_p2_metrics.json")
    s02_runs_by_scene = {}
    if os.path.isfile(s02_metrics_path):
        s02_data = json.load(open(s02_metrics_path, "r", encoding="utf-8"))
        for r in s02_data.get("runs", []):
            if r.get("resolution_label") == "full-res":
                s02_runs_by_scene[r["scene"]] = r

    for base_sc in ("room0", "office0"):
        src_ply = os.path.join(S02_DIR, "models", f"{base_sc}.ply")
        dst_ply = os.path.join(models_dir, f"{base_sc}.ply")
        if os.path.isfile(src_ply):
            shutil.copy2(src_ply, dst_ply)
            print(f"[+] Dong bo {base_sc}.ply tu Sprint02/models/ ({os.path.getsize(dst_ply)/1024/1024:.2f} MB)", flush=True)

    # 2. Huấn luyện thật 6 scene Replica còn lại
    trained_runs = {}
    for sc in args.scenes:
        out_ply = os.path.join(models_dir, f"{sc}.ply")
        out_png = os.path.join(logs_dir, f"{sc}_full_gt_vs_render.png")
        res = train_standard_3dgs(
            data_root=data_root,
            scene=sc,
            res_label="full-res",
            scale_factor=1,
            steps=args.steps,
            num_init=args.num_init,
            sh_degree=args.sh_degree,
            out_ply=out_ply,
            out_preview_png=out_png,
            seed=42,
            prune_opa=0.01,
            grow_grad2d=0.0005,
            grow_scale3d=0.015,
            refine_every=200,
            log_densify_events=False,
            protocol_label="s03_replica_full_30k_custom_densify_sh3_62prop",
        )
        trained_runs[sc] = res

    # 3. Tổng hợp metrics đầy đủ 8 scene Replica thật
    all_runs = []
    for sc in ALL_8_SCENES:
        if sc in trained_runs:
            all_runs.append(trained_runs[sc])
        elif sc in s02_runs_by_scene:
            r = dict(s02_runs_by_scene[sc])
            r["source_sprint"] = "S02"
            all_runs.append(r)

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gsplat_version": gsplat.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_note": "Personal laptop GPU (not university server GPU)",
        "protocol": f"8 Replica scenes real 3DGS (full-res {args.steps} steps, SH3 62-prop PLY 248B/GS; custom DefaultStrategy prune_opa=0.01, grow_grad2d=0.0005, grow_scale3d=0.015, refine_every=200)",
        "command": " ".join(sys.argv),
        "runs": all_runs,
    }
    out_json = os.path.join(logs_dir, "replica_8scenes_metrics.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"  [V] HOAN TAT HUAN LUYEN 6 SCENE CON LAI & TONG HOP 8 SCENE REPLICA! -> {out_json}")
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
