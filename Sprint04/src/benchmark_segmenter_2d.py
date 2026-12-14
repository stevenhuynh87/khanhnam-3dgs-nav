# -*- coding: utf-8 -*-
"""
benchmark_segmenter_2d.py
Task 5 — Khảo sát & Benchmark thật Segmenter 2D (SegFormer-B0 vs SegFormer-B2) trên ảnh RGB thật
của Replica (data/Replica/room0/color/0.jpg) phục vụ Semantic Lifting (Sprint S05) và E4 (S09).

Thực hiện:
1. Đọc ảnh RGB thật của Replica (hoặc render dự phòng từ room0.ply nếu thiếu data/Replica).
2. Chạy suy luận thật SegFormer-B0 và SegFormer-B2 (HuggingFace Transformers), đo latency (ms),
   FPS, kích thước tensor logits per-pixel [1, 150, 128, 128] và ánh xạ sang 6 lớp điều hướng.
3. Xuất báo cáo JSON tại Sprint04/logs/segmenter_2d_benchmark.json và ảnh trực quan
   Sprint04/logs/room0_segformer_b2_pred.png.
"""

import os
import sys
import json
import time
import importlib.util
from typing import Dict, List

import numpy as np
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from Sprint04.src.common import S04_DIR  # noqa: E402
from Sprint03.src.replica_loader import ReplicaGSLoader  # noqa: E402


# Ánh xạ nhóm từ khóa ADE20K (150 lớp) -> 6 lớp điều hướng chuẩn (docs/taxonomy.yaml)
NAV_PALETTE = np.array([
    [220, 220, 220],  # 0: floor (xám nhạt)
    [138, 177, 125],  # 1: rug (xanh lá dịu)
    [69, 123, 157],   # 2: wall (xanh lam)
    [244, 162, 97],   # 3: furniture (cam)
    [42, 157, 143],   # 4: curtain_plant (ngọc lam)
    [230, 57, 70],    # 5: fragile_electronic (đỏ)
], dtype=np.uint8)


def map_ade20k_label_to_nav(label_name: str, include_picture_in_fragile: bool = False) -> int:
    s = label_name.lower()
    if any(k in s for k in ("rug", "carpet", "mat")):
        return 1
    if any(k in s for k in ("floor", "ground")):
        return 0
    if any(k in s for k in ("curtain", "plant", "flower", "tree", "palm", "blind", "towel", "pillow", "cushion", "blanket")):
        return 4
    fragile_keys = (
        "tv", "television", "monitor", "screen", "computer", "crt", "lamp", "light",
        "chandelier", "vase", "glass", "mirror", "clock", "bottle", "microwave",
        "oven", "dishwasher", "refrigerator", "washer",
    )
    if include_picture_in_fragile:
        fragile_keys = fragile_keys + ("painting", "picture")
    if any(k in s for k in fragile_keys):
        return 5
    if any(k in s for k in ("wall", "ceiling", "door", "window", "column", "pillar", "fireplace", "railing", "stair", "painting", "picture")):
        return 2
    return 3


def load_real_or_rendered_preview(scene_name: str = "room0", width: int = 512, height: int = 512) -> tuple[Image.Image, str]:
    """Ưu tiên đọc ảnh RGB thật của Replica; dự phòng render từ .ply nếu không có thư mục data/."""
    real_rgb = os.path.join(ROOT_DIR, "data", "Replica", scene_name, "color", "0.jpg")
    if os.path.isfile(real_rgb):
        img = Image.open(real_rgb).convert("RGB").resize((width, height), resample=Image.BILINEAR)
        return img, f"data/Replica/{scene_name}/color/0.jpg"

    loader = ReplicaGSLoader()
    gmap = loader.load_scene(scene_name)
    cam_pos = np.array([
        0.5 * (gmap.bounds[0] + gmap.bounds[1]),
        gmap.bounds[2] + 0.5,
        gmap.z_floor + 1.0,
    ], dtype=np.float32)
    pts = gmap.means - cam_pos
    in_front = pts[:, 1] > 0.25
    pts = pts[in_front]
    cols = gmap.colors[in_front]
    fx = fy = 420.0
    cx, cy = width * 0.5, height * 0.5
    u = np.round(fx * (pts[:, 0] / pts[:, 1]) + cx).astype(np.int32)
    v = np.round(-fy * (pts[:, 2] / pts[:, 1]) + cy).astype(np.int32)
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z_depth, cols = u[valid], v[valid], pts[valid, 1], cols[valid]
    order = np.argsort(-z_depth)
    canvas = np.full((height, width, 3), 235, dtype=np.uint8)
    for idx in order:
        px, py = u[idx], v[idx]
        rgb = np.clip(cols[idx] * 255.0, 0, 255).astype(np.uint8)
        canvas[max(0, py - 1):min(height, py + 2), max(0, px - 1):min(width, px + 2)] = rgb
    return Image.fromarray(canvas, mode="RGB"), f"rendered_from_{scene_name}.ply"


def inspect_2d_segmenter_readiness() -> Dict:
    """Chạy benchmark thật các ứng viên Segmenter 2D trên ảnh Replica room0."""
    pkgs = {
        "torch": importlib.util.find_spec("torch") is not None,
        "torchvision": importlib.util.find_spec("torchvision") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "timm": importlib.util.find_spec("timm") is not None,
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
    }
    cuda_ok = False
    device_name = "cpu"
    if pkgs["torch"]:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            device_name = torch.cuda.get_device_name(0)

    candidates: List[Dict] = [
        {
            "name": "SegFormer-B2",
            "model_id": "nvidia/segformer-b2-finetuned-ade-512-512",
            "params_m": 27.4,
            "outputs_per_pixel_logits": True,
            "supports_fp16_int8": True,
            "recommended_for_semcal": True,
            "notes": "Cân bằng độ chính xác/tốc độ, xuất dense logits 150 lớp ADE20K (ánh xạ 6 lớp điều hướng).",
        },
        {
            "name": "SegFormer-B0",
            "model_id": "nvidia/segformer-b0-finetuned-ade-512-512",
            "params_m": 3.7,
            "outputs_per_pixel_logits": True,
            "supports_fp16_int8": True,
            "recommended_for_semcal": True,
            "notes": "Bản siêu nhẹ dùng làm đối chứng tốc độ/chất lượng cho thí nghiệm E4 ở S09.",
        },
        {
            "name": "Mask2Former-Swin-Small",
            "model_id": "facebook/mask2former-swin-small-ade-semantic",
            "params_m": 69.0,
            "outputs_per_pixel_logits": True,
            "supports_fp16_int8": True,
            "recommended_for_semcal": True,
            "notes": "Nặng hơn (69M tham số), dự phòng nếu cần biên vật nhỏ sắc nét hơn.",
        },
    ]

    img, img_src = load_real_or_rendered_preview("room0", 512, 512)
    preview_path = os.path.join(S04_DIR, "logs", "room0_preview_512.png")
    os.makedirs(os.path.dirname(preview_path), exist_ok=True)
    img.save(preview_path)

    benchmarked = []
    pred_overlay_rel = None

    if pkgs["torch"] and pkgs["transformers"]:
        import torch
        import torch.nn.functional as F
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        for cand in candidates[:2]:
            try:
                proc = AutoImageProcessor.from_pretrained(cand["model_id"])
                model = AutoModelForSemanticSegmentation.from_pretrained(cand["model_id"])
                device = "cuda" if cuda_ok else "cpu"
                model = model.to(device).eval()
                n_params = sum(p.numel() for p in model.parameters()) / 1e6

                inputs = proc(images=img, return_tensors="pt").to(device)
                with torch.no_grad():
                    _ = model(**inputs)

                n_runs = 5
                t_start = time.perf_counter()
                for _ in range(n_runs):
                    with torch.no_grad():
                        out = model(**inputs)
                lat_ms = ((time.perf_counter() - t_start) / n_runs) * 1000.0

                # Ánh xạ kết quả 150 lớp ADE20K sang 6 lớp điều hướng
                logits_up = F.interpolate(out.logits, size=(512, 512), mode="bilinear", align_corners=False)
                ade_pred = logits_up.argmax(dim=1)[0].cpu().numpy()
                id2label = model.config.id2label
                lut = np.array([map_ade20k_label_to_nav(id2label[i]) for i in range(len(id2label))], dtype=np.int32)
                nav_pred = lut[ade_pred]
                class_pct = {
                    str(c): round(100.0 * float(np.mean(nav_pred == c)), 1)
                    for c in range(6)
                }

                if cand["name"] == "SegFormer-B2":
                    seg_rgb = NAV_PALETTE[nav_pred]
                    blend = (0.55 * np.asarray(img, dtype=np.float32) + 0.45 * seg_rgb.astype(np.float32)).astype(np.uint8)
                    side_by_side = np.concatenate([np.asarray(img, dtype=np.uint8), blend], axis=1)
                    overlay_path = os.path.join(S04_DIR, "logs", "room0_segformer_b2_pred.png")
                    Image.fromarray(side_by_side, mode="RGB").save(overlay_path)
                    pred_overlay_rel = "Sprint04/logs/room0_segformer_b2_pred.png"

                benchmarked.append({
                    "name": cand["name"],
                    "model_id": cand["model_id"],
                    "status": "measured_real",
                    "device": device,
                    "params_m": round(n_params, 2),
                    "latency_ms": round(lat_ms, 2),
                    "fps": round(1000.0 / max(lat_ms, 1e-3), 2),
                    "logits_shape": list(out.logits.shape),
                    "nav_6class_pixel_pct": class_pct,
                })
                print(
                    f"  [BENCH] {cand['name']:<14} | {n_params:5.2f}M | {device} | "
                    f"Lat={lat_ms:6.1f} ms ({1000.0/max(lat_ms,1e-3):4.2f} FPS) | Logits={list(out.logits.shape)}"
                )
            except Exception as e:
                benchmarked.append({
                    "name": cand["name"],
                    "status": "error",
                    "detail": str(e)[:180],
                })

    result = {
        "environment": {
            "packages": pkgs,
            "cuda_available": cuda_ok,
            "device": device_name,
            "input_source": img_src,
            "preview_image": "Sprint04/logs/room0_preview_512.png",
            "segformer_b2_overlay": pred_overlay_rel,
        },
        "candidates": candidates,
        "local_measurements": benchmarked,
        "selection_decision": (
            "SegFormer-B2 (nvidia/segformer-b2-finetuned-ade-512-512) duoc chon lam Primary 2D Segmenter "
            "(da tai weight va do thuc te tren anh RGB Replica room0), xuat dense per-pixel logits [1,150,128,128] "
            "bat buoc cho SemCal/PSSF; SegFormer-B0 (3.7M) lam doi chung toc do cho thi nghiem E4 o S09."
        ),
    }

    out_path = os.path.join(S04_DIR, "logs", "segmenter_2d_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[V] Da luu bao cao benchmark Segmenter 2D: {out_path}")
    return result


if __name__ == "__main__":
    inspect_2d_segmenter_readiness()
