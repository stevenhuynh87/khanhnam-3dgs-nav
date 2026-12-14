# -*- coding: utf-8 -*-
"""
build_s01_semantic_gt_summary.py
Khai thác trực tiếp dữ liệu đã có sẵn từ Sprint 01 (KHÔNG cần tải thêm 31.6 GB Replica v1.0):
  1. Thống kê đủ 6 lớp nhãn ngữ nghĩa GT thật (0..5, gồm 1: rug, 4: curtain_plant, 5: fragile_electronic)
     trên toàn bộ 5 scene HM3D-Semantics đã có tại data/HM3D/ và Sprint01/HM3D-Semantics/ làm dữ liệu GT
     chuẩn cho SemCal (C2).
  2. Chạy Multi-View Soft-Probability Lifting thật bằng SegFormer-B2 (đã tải weight) trên 12 khung hình
     RGB-D thật của data/Replica/room0/ (color + depth + pose từ Sprint 01) để gán nhãn ngữ nghĩa mềm
     đủ 6 lớp (pseudo-labels) lên đám mây 3DGS Sprint03/models/room0.ply.
"""

import json
import os
import sys
import time
from typing import Dict

import numpy as np
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint03.src.hm3d_loader import map_hm3d_label_to_nav_class  # noqa: E402
from Sprint03.src.replica_loader import ReplicaGSLoader  # noqa: E402
from Sprint04.src.benchmark_segmenter_2d import map_ade20k_label_to_nav  # noqa: E402
from Sprint05.src.lift import NUM_CLASSES, lift_multiview_semantics  # noqa: E402


HM3D_5_SCENES = [
    ("00861-GLAQ4DNUx5U", os.path.join("Sprint01", "HM3D-Semantics", "GLAQ4DNUx5U.semantic.txt")),
    ("00800-TEEsavR23oF", os.path.join("data", "HM3D", "00800-TEEsavR23oF", "TEEsavR23oF.semantic.txt")),
    ("00802-wcojb4TFT35", os.path.join("data", "HM3D", "00802-wcojb4TFT35", "wcojb4TFT35.semantic.txt")),
    ("00803-k1cupFYWXJ6", os.path.join("data", "HM3D", "00803-k1cupFYWXJ6", "k1cupFYWXJ6.semantic.txt")),
    ("00808-y9hTuugGdiq", os.path.join("data", "HM3D", "00808-y9hTuugGdiq", "y9hTuugGdiq.semantic.txt")),
]


def summarize_hm3d_5scenes_gt() -> Dict:
    print("=" * 94)
    print("  1. THONG KE NHAN NGU NGHIA GT THAT (6 LOP 0..5) TREN 5 SCENE HM3D-SEMANTICS (SPRINT 01)")
    print("=" * 94)
    report: Dict[str, Dict] = {}
    tot = {c: 0 for c in range(NUM_CLASSES)}

    for name, rel_txt in HM3D_5_SCENES:
        txt_path = os.path.join(ROOT_DIR, rel_txt)
        cnt = {c: 0 for c in range(NUM_CLASSES)}
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("HM3D"):
                    continue
                parts = s.split(",")
                if len(parts) >= 3:
                    lbl = parts[2].strip().strip('"')
                    c = map_hm3d_label_to_nav_class(lbl)
                    cnt[c] += 1
                    tot[c] += 1
        n_inst = sum(cnt.values())
        report[name] = {
            "semantic_txt": rel_txt.replace("\\", "/"),
            "total_instances": n_inst,
            "class_counts": {str(k): v for k, v in cnt.items()},
        }
        print(
            f" {name:<20} | inst={n_inst:4d} | "
            f"0:flr={cnt[0]:3d}  1:rug={cnt[1]:2d}  2:wall={cnt[2]:3d}  "
            f"3:furn={cnt[3]:3d}  4:curt={cnt[4]:3d}  5:frag={cnt[5]:3d}"
        )

    tot_n = sum(tot.values())
    report["TOTAL_5_SCENES"] = {
        "total_instances": tot_n,
        "class_counts": {str(k): v for k, v in tot.items()},
    }
    print("-" * 94)
    print(
        f" TOTAL (5 scenes)     | inst={tot_n:4d} | "
        f"0:flr={tot[0]:3d}  1:rug={tot[1]:2d}  2:wall={tot[2]:3d}  "
        f"3:furn={tot[3]:3d}  4:curt={tot[4]:3d}  5:frag={tot[5]:3d}"
    )

    out_path = os.path.join(ROOT_DIR, "Sprint04", "logs", "hm3d_5scenes_semantic_gt_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[V] Da luu: {out_path}")
    return report


def lift_replica_room0_with_real_segformer(
    num_frames: int = 12,
    model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
    model_tag: str = "SegFormer-B2",
    include_picture_in_fragile: bool = False,
) -> Dict:
    """Chạy SegFormer thật trên num_frames khung RGB-D của data/Replica/room0/ và đối chiếu với GT 6 lớp Replica v1.0."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    mode_str = "WITH_PICTURE_IN_CLASS5" if include_picture_in_fragile else "PICTURE_SEPARATED_TO_WALL"
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 94)
    print(f"  2. LIFTING NGU NGHIA 6 LOP ({model_tag}, {device_str}, {mode_str}) TREN {num_frames} KHUNG room0")
    print("=" * 94)

    data_root = os.path.join(ROOT_DIR, "data", "Replica")
    scene_dir = os.path.join(data_root, "room0")
    with open(os.path.join(data_root, "cam_params.json"), "r", encoding="utf-8") as f:
        cam_p = json.load(f)["camera"]
    fx0, fy0, cx0, cy0 = float(cam_p["fx"]), float(cam_p["fy"]), float(cam_p["cx"]), float(cam_p["cy"])
    depth_scale = float(cam_p.get("scale", 6553.5))
    orig_w, orig_h = int(cam_p.get("w", 1200)), int(cam_p.get("h", 680))

    # Chọn đều num_frames khung hình từ quỹ đạo thật của room0
    all_ids = sorted(
        int(fn.split(".")[0])
        for fn in os.listdir(os.path.join(scene_dir, "color"))
        if fn.endswith(".jpg")
    )
    pick_ids = [all_ids[int(round(i * (len(all_ids) - 1) / max(1, num_frames - 1)))] for i in range(num_frames)]

    proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_id, local_files_only=True).eval()
    id2label = model.config.id2label
    # Ma trận ánh xạ 150 lớp ADE20K -> 6 lớp điều hướng (150, 6)
    ade_to_nav = np.zeros((len(id2label), NUM_CLASSES), dtype=np.float32)
    for i in range(len(id2label)):
        ade_to_nav[i, map_ade20k_label_to_nav(id2label[i], include_picture_in_fragile=include_picture_in_fragile)] = 1.0

    # Resize về 300x170 để chiếu nhanh và đồng bộ với intrinsic đã chia tỉ lệ
    W_s, H_s = 300, 170
    sx, sy = W_s / orig_w, H_s / orig_h
    views = []
    t0 = time.perf_counter()

    for fid in pick_ids:
        rgb_path = os.path.join(scene_dir, "color", f"{fid}.jpg")
        dep_path = os.path.join(scene_dir, "depth", f"{fid}.png")
        pose_path = os.path.join(scene_dir, "pose", f"{fid}.txt")

        img = Image.open(rgb_path).convert("RGB")
        depth_full = np.asarray(Image.open(dep_path), dtype=np.float32) / depth_scale
        depth_s = np.asarray(
            Image.fromarray(depth_full).resize((W_s, H_s), resample=Image.NEAREST), dtype=np.float32
        )
        c2w = np.loadtxt(pose_path, dtype=np.float64)
        R_c2w = c2w[:3, :3]
        t_c2w = c2w[:3, 3]
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ t_c2w

        inputs = proc(images=img.resize((512, 512), resample=Image.BILINEAR), return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits  # (1, 150, 128, 128)
            logits_s = F.interpolate(logits, size=(H_s, W_s), mode="bilinear", align_corners=False)
            probs_ade = torch.softmax(logits_s, dim=1)[0].permute(1, 2, 0).cpu().numpy()  # (H_s, W_s, 150)

        probs_6 = np.tensordot(probs_ade, ade_to_nav, axes=([-1], [0])).astype(np.float32)
        hard_6 = np.argmax(probs_6, axis=-1).astype(np.int32)
        views.append({
            "camera": {
                "R_w2c": R_w2c,
                "t_w2c": t_w2c,
                "fx": fx0 * sx,
                "fy": fy0 * sy,
                "cx": cx0 * sx,
                "cy": cy0 * sy,
                "width": W_s,
                "height": H_s,
            },
            "depth_map": depth_s,
            "probs_2d": probs_6,
            "hard_2d": hard_6,
        })

    loader = ReplicaGSLoader()
    gmap = loader.load_scene("room0", use_v1_semantic=True)
    gt_full = gmap.sem_labels.copy()
    if include_picture_in_fragile:
        v1_npz_path = os.path.join(ROOT_DIR, "Sprint03", "meshes_gt", "room0_semantic_v1_labels.npz")
        v1_npz = np.load(v1_npz_path)
        if "is_picture" in v1_npz:
            gt_full[v1_npz["is_picture"].astype(bool)] = 5

    lifted = lift_multiview_semantics(
        gmap.means, gmap.opacities, views, mode="soft_dirichlet",
        alpha_prior=0.05, depth_tol_m=0.25, fallback_labels=gt_full,
    )
    elapsed_s = time.perf_counter() - t0

    obs = lifted.view_counts > 0
    gt = gt_full[obs]
    pred = lifted.pred_labels[obs]
    obs_acc = round(100.0 * float(np.mean(pred == gt)), 2) if int(np.sum(obs)) > 0 else 0.0
    per_cls_iou: Dict[str, float] = {}
    ious = []
    for c in range(NUM_CLASSES):
        inter = int(np.sum((pred == c) & (gt == c)))
        union = int(np.sum((pred == c) | (gt == c)))
        if union > 0:
            iou_c = 100.0 * inter / union
            per_cls_iou[str(c)] = round(iou_c, 2)
            ious.append(iou_c)
        else:
            per_cls_iou[str(c)] = 0.0
    obs_miou = round(float(np.mean(ious)), 2) if ious else 0.0

    cls_counts = {str(c): int(np.sum(lifted.pred_labels == c)) for c in range(NUM_CLASSES)}
    cls_pct = {str(c): round(100.0 * cls_counts[str(c)] / gmap.num_gaussians, 2) for c in range(NUM_CLASSES)}
    summary = {
        "scene_name": "room0",
        "model_tag": model_tag,
        "model_id": model_id,
        "device": device_str,
        "include_picture_in_fragile": include_picture_in_fragile,
        "gt_source": gmap.semantic_source,
        "num_frames_used": num_frames,
        "frame_ids": pick_ids,
        "num_gaussians": int(gmap.num_gaussians),
        "observed_coverage_pct": round(100.0 * float(np.mean(obs)), 2),
        "observed_acc_vs_v1_gt_pct": obs_acc,
        "observed_miou_vs_v1_gt_pct": obs_miou,
        "per_class_iou_pct": per_cls_iou,
        "elapsed_s": round(elapsed_s, 2),
        "class_counts": cls_counts,
        "class_pct": cls_pct,
    }

    print(
        f"  [{model_tag}] Frames={num_frames} | Cov={summary['observed_coverage_pct']}% | "
        f"Acc vs v1.0 GT={obs_acc:.2f}% | mIoU={obs_miou:.2f}% | Time={summary['elapsed_s']}s"
    )
    print(f"  Per-class IoU (%): {per_cls_iou}")
    return summary


if __name__ == "__main__":
    summarize_hm3d_5scenes_gt()
    # 1. Đánh giá chuẩn: tách riêng tranh treo tường (picture/painting -> class 2 wall)
    b2_clean = lift_replica_room0_with_real_segformer(
        num_frames=12,
        model_id="nvidia/segformer-b2-finetuned-ade-512-512",
        model_tag="SegFormer-B2",
        include_picture_in_fragile=False,
    )
    b0_clean = lift_replica_room0_with_real_segformer(
        num_frames=12,
        model_id="nvidia/segformer-b0-finetuned-ade-512-512",
        model_tag="SegFormer-B0",
        include_picture_in_fragile=False,
    )
    # 2. Đối chứng ablation: gộp picture/painting vào class 5 (để đối chiếu ảnh hưởng đến IoU lớp 5)
    b2_with_pic = lift_replica_room0_with_real_segformer(
        num_frames=12,
        model_id="nvidia/segformer-b2-finetuned-ade-512-512",
        model_tag="SegFormer-B2",
        include_picture_in_fragile=True,
    )
    b0_with_pic = lift_replica_room0_with_real_segformer(
        num_frames=12,
        model_id="nvidia/segformer-b0-finetuned-ade-512-512",
        model_tag="SegFormer-B0",
        include_picture_in_fragile=True,
    )
    out_json = os.path.join(ROOT_DIR, "Sprint04", "logs", "room0_segformer_b2_lifted_summary.json")
    combined = {
        **b2_clean,
        "comparison_vs_b0": {
            "SegFormer-B2": {
                "device": b2_clean["device"],
                "acc_vs_v1_gt_pct": b2_clean["observed_acc_vs_v1_gt_pct"],
                "miou_vs_v1_gt_pct": b2_clean["observed_miou_vs_v1_gt_pct"],
                "per_class_iou_pct": b2_clean["per_class_iou_pct"],
                "elapsed_s": b2_clean["elapsed_s"],
            },
            "SegFormer-B0": {
                "device": b0_clean["device"],
                "acc_vs_v1_gt_pct": b0_clean["observed_acc_vs_v1_gt_pct"],
                "miou_vs_v1_gt_pct": b0_clean["observed_miou_vs_v1_gt_pct"],
                "per_class_iou_pct": b0_clean["per_class_iou_pct"],
                "elapsed_s": b0_clean["elapsed_s"],
            },
        },
        "ablation_picture_in_class5": {
            "SegFormer-B2": {
                "acc_vs_v1_gt_pct": b2_with_pic["observed_acc_vs_v1_gt_pct"],
                "miou_vs_v1_gt_pct": b2_with_pic["observed_miou_vs_v1_gt_pct"],
                "per_class_iou_pct": b2_with_pic["per_class_iou_pct"],
                "class5_iou_drop_when_picture_separated_pct": round(
                    b2_with_pic["per_class_iou_pct"]["5"] - b2_clean["per_class_iou_pct"]["5"], 2
                ),
            },
            "SegFormer-B0": {
                "acc_vs_v1_gt_pct": b0_with_pic["observed_acc_vs_v1_gt_pct"],
                "miou_vs_v1_gt_pct": b0_with_pic["observed_miou_vs_v1_gt_pct"],
                "per_class_iou_pct": b0_with_pic["per_class_iou_pct"],
                "class5_iou_drop_when_picture_separated_pct": round(
                    b0_with_pic["per_class_iou_pct"]["5"] - b0_clean["per_class_iou_pct"]["5"], 2
                ),
            },
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"[V] Da luu bao cao doi chieu SegFormer-B2 vs B0 tren Replica v1.0 GT: {out_json}")
    print("=" * 94)
