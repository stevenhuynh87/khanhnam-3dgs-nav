# -*- coding: utf-8 -*-
"""
train_replica_pilot.py
Huấn luyện 3D Gaussian Splatting (3DGS) THẬT bằng thư viện gsplat==1.5.3 trên GPU RTX 4050
cho Pilot P2 (Sprint S02 - Gate G1) trên bộ dữ liệu ảnh Replica thật:
  - data/Replica/room0   (half-res 600x340 & full-res 1200x680)
  - data/Replica/office0 (half-res 600x340 & full-res 1200x680)

Ghi nhận đầy đủ bằng chứng kiểm chứng theo yêu cầu cố vấn:
  - Lệnh chạy, phiên bản PyTorch/CUDA/gsplat, đường dẫn dataset, phân chia train/test tách riêng
  - Thời gian huấn luyện thực tế (giây), VRAM đỉnh (allocated & reserved MB)
  - PSNR (dB) và SSIM trên tập test tách riêng (held-out views không dùng khi train)
  - Xuất mô hình 3DGS nhị phân chuẩn (.ply, 17 float properties) và ảnh đối chiếu GT | Render
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import gsplat
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy


def ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Tính 1 - SSIM cho tensor ảnh dạng (1, C, H, W) nằm trong [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=pad)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = (F.avg_pool2d(img1 * img1, window_size, stride=1, padding=pad) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.avg_pool2d(img2 * img2, window_size, stride=1, padding=pad) - mu2_sq).clamp(min=0.0)
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return (1.0 - ssim_map.clamp(-1.0, 1.0)).mean()


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = F.mse_loss(pred, gt).item()
    if mse < 1e-10:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def load_replica_scene(
    data_root: str,
    scene: str,
    scale_factor: int = 1,
    frame_stride: int = 5,
    test_every: int = 8,
) -> Dict:
    """Nạp ảnh RGB, camera pose (OpenCV c2w) và intrinsics từ data/Replica/<scene>."""
    cam_json = os.path.join(data_root, "cam_params.json")
    with open(cam_json, "r", encoding="utf-8") as f:
        cam = json.load(f)["camera"]

    w = cam["w"] // scale_factor
    h = cam["h"] // scale_factor
    fx = cam["fx"] / scale_factor
    fy = cam["fy"] / scale_factor
    cx = cam["cx"] / scale_factor
    cy = cam["cy"] / scale_factor
    depth_scale = float(cam.get("scale", 6553.5))

    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    scene_dir = os.path.join(data_root, scene)
    color_dir = os.path.join(scene_dir, "color")
    pose_dir = os.path.join(scene_dir, "pose")
    depth_dir = os.path.join(scene_dir, "depth")
    has_depth = os.path.isdir(depth_dir)

    all_ids = sorted(
        int(fn.split(".")[0])
        for fn in os.listdir(color_dir)
        if fn.endswith(".jpg") and os.path.isfile(os.path.join(pose_dir, f"{fn.split('.')[0]}.txt"))
    )
    sel_ids = all_ids[::frame_stride]

    images, c2ws, w2cs, frame_ids = [], [], [], []
    for fid in sel_ids:
        im = Image.open(os.path.join(color_dir, f"{fid}.jpg")).convert("RGB")
        if scale_factor > 1:
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        c2w = np.loadtxt(os.path.join(pose_dir, f"{fid}.txt"), dtype=np.float32)
        if not np.all(np.isfinite(c2w)):
            continue
        w2c = np.linalg.inv(c2w).astype(np.float32)
        images.append(arr)
        c2ws.append(c2w)
        w2cs.append(w2c)
        frame_ids.append(fid)

    images_t = torch.from_numpy(np.stack(images, axis=0))  # (M, H, W, 3) CPU
    c2ws_np = np.stack(c2ws, axis=0)
    w2cs_t = torch.from_numpy(np.stack(w2cs, axis=0))      # (M, 4, 4) CPU

    n_total = len(frame_ids)
    test_indices = [i for i in range(n_total) if i % test_every == 0]
    train_indices = [i for i in range(n_total) if i % test_every != 0]

    return {
        "scene_dir": scene_dir,
        "w": w,
        "h": h,
        "K": torch.from_numpy(K),
        "cam_raw": cam,
        "depth_scale": depth_scale,
        "has_depth": has_depth,
        "depth_dir": depth_dir,
        "images": images_t,
        "c2ws_np": c2ws_np,
        "w2cs": w2cs_t,
        "frame_ids": frame_ids,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }


def init_point_cloud(scene_data: Dict, num_init: int = 35000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Khởi tạo đám mây điểm 3D từ RGB-D (nếu có depth) hoặc lấy mẫu trong vùng frustum camera."""
    rng = np.random.default_rng(seed)
    c2ws = scene_data["c2ws_np"]
    train_idx = scene_data["train_indices"]

    if scene_data["has_depth"]:
        cam = scene_data["cam_raw"]
        fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        d_scale = scene_data["depth_scale"]
        pts_list, cols_list = [], []
        sample_views = train_idx[:: max(1, len(train_idx) // 35)]
        per_view = max(500, (num_init // len(sample_views)) + 200)
        for vi in sample_views:
            fid = scene_data["frame_ids"][vi]
            d_path = os.path.join(scene_data["depth_dir"], f"{fid}.png")
            c_path = os.path.join(scene_data["scene_dir"], "color", f"{fid}.jpg")
            if not os.path.isfile(d_path):
                continue
            depth = np.asarray(Image.open(d_path), dtype=np.float32) / d_scale
            rgb = np.asarray(Image.open(c_path).convert("RGB"), dtype=np.float32) / 255.0
            H0, W0 = depth.shape
            ys = rng.integers(0, H0, size=per_view * 2)
            xs = rng.integers(0, W0, size=per_view * 2)
            zs = depth[ys, xs]
            valid = (zs > 0.25) & (zs < 7.5)
            ys, xs, zs = ys[valid][:per_view], xs[valid][:per_view], zs[valid][:per_view]
            if len(zs) == 0:
                continue
            xc = (xs - cx) * zs / fx
            yc = (ys - cy) * zs / fy
            p_cam = np.stack([xc, yc, zs], axis=-1)
            c2w = c2ws[vi]
            p_w = (p_cam @ c2w[:3, :3].T) + c2w[:3, 3]
            pts_list.append(p_w.astype(np.float32))
            cols_list.append(rgb[ys, xs].astype(np.float32))
        pts = np.concatenate(pts_list, axis=0)
        cols = np.concatenate(cols_list, axis=0)
        if len(pts) > num_init:
            sel = rng.choice(len(pts), size=num_init, replace=False)
            pts, cols = pts[sel], cols[sel]
        return pts, cols

    # Không có depth (ví dụ office0): lấy mẫu theo tia nhìn camera trong khoảng [0.6 m, 4.2 m]
    pts_list, cols_list = [], []
    cam = scene_data["cam_raw"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    H0, W0 = cam["h"], cam["w"]
    sample_views = train_idx[:: max(1, len(train_idx) // 50)]
    per_view = max(400, (num_init // len(sample_views)) + 100)
    for vi in sample_views:
        fid = scene_data["frame_ids"][vi]
        rgb = np.asarray(
            Image.open(os.path.join(scene_data["scene_dir"], "color", f"{fid}.jpg")).convert("RGB"),
            dtype=np.float32,
        ) / 255.0
        ys = rng.integers(0, H0, size=per_view)
        xs = rng.integers(0, W0, size=per_view)
        zs = rng.uniform(0.6, 4.2, size=per_view).astype(np.float32)
        xc = (xs - cx) * zs / fx
        yc = (ys - cy) * zs / fy
        p_cam = np.stack([xc, yc, zs], axis=-1)
        c2w = c2ws[vi]
        p_w = (p_cam @ c2w[:3, :3].T) + c2w[:3, 3]
        pts_list.append(p_w.astype(np.float32))
        cols_list.append(rgb[ys, xs].astype(np.float32))
    pts = np.concatenate(pts_list, axis=0)
    cols = np.concatenate(cols_list, axis=0)
    if len(pts) > num_init:
        sel = rng.choice(len(pts), size=num_init, replace=False)
        pts, cols = pts[sel], cols[sel]
    return pts, cols


def save_3dgs_ply(
    filename: str,
    means: np.ndarray,
    log_scales: np.ndarray,
    quats: np.ndarray,
    sh0: np.ndarray,
    opacities_logit: np.ndarray,
) -> None:
    """Lưu mô hình 3DGS chuẩn binary_little_endian 1.0 (17 float properties)."""
    N = len(means)
    q_norm = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats / np.clip(q_norm, 1e-8, None)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    arr = np.zeros(N, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = sh0[:, 0], sh0[:, 1], sh0[:, 2]
    arr["opacity"] = opacities_logit
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    )
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())


def train_one_config(
    data_root: str,
    scene: str,
    res_label: str,
    scale_factor: int,
    steps: int,
    num_init: int,
    out_ply: str,
    out_preview_png: str,
    seed: int = 42,
) -> Dict:
    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    scene_data = load_replica_scene(data_root, scene, scale_factor=scale_factor, frame_stride=5, test_every=8)
    w, h = scene_data["w"], scene_data["h"]
    K = scene_data["K"].to(device).unsqueeze(0)  # (1, 3, 3)
    images = scene_data["images"]
    w2cs = scene_data["w2cs"]
    train_idx = scene_data["train_indices"]
    test_idx = scene_data["test_indices"]

    pts_np, cols_np = init_point_cloud(scene_data, num_init=num_init, seed=seed)
    N = len(pts_np)
    cam_positions = scene_data["c2ws_np"][:, :3, 3]
    scene_scale = float(np.linalg.norm(cam_positions.max(0) - cam_positions.min(0)) * 0.5)
    scene_scale = max(scene_scale, 1.5)

    C0 = 0.28209479177387814
    cols_clip = np.clip(cols_np, 0.02, 0.98)
    rgb_logit_init = np.log(cols_clip / (1.0 - cols_clip)).astype(np.float32)

    init_scale = 0.022 if scene_data["has_depth"] else 0.035
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts_np).to(device)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(init_scale), dtype=torch.float32, device=device)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.75 / 0.25), dtype=torch.float32, device=device)),
        "rgb_logits": torch.nn.Parameter(torch.from_numpy(rgb_logit_init).to(device)),  # (N, 3)
    })

    optimizer = torch.optim.Adam([
        {"params": [params["means"]], "lr": 1.6e-4, "name": "means"},
        {"params": [params["scales"]], "lr": 3.0e-3, "name": "scales"},
        {"params": [params["quats"]], "lr": 1.5e-3, "name": "quats"},
        {"params": [params["opacities"]], "lr": 3.0e-2, "name": "opacities"},
        {"params": [params["rgb_logits"]], "lr": 2.5e-2, "name": "rgb_logits"},
    ], eps=1e-15)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)
    bg_color = torch.zeros(1, 3, dtype=torch.float32, device=device)

    print(
        f"\n--- [TRAIN] scene={scene} | res={res_label} ({w}x{h}) | "
        f"views={len(train_idx)} train / {len(test_idx)} test | gaussians={N:,} | steps={steps} ---"
    )
    sys.stdout.flush()

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    for step in range(steps):
        idx = int(train_idx[int(rng.integers(0, len(train_idx)))])
        gt_img = images[idx].to(device, non_blocking=True)  # (H, W, 3)
        viewmat = w2cs[idx].to(device, non_blocking=True).unsqueeze(0)  # (1, 4, 4)

        quats = F.normalize(params["quats"], dim=-1)
        scales = torch.exp(params["scales"].clamp(min=-7.5, max=-1.2))
        opacities = torch.sigmoid(params["opacities"])
        colors = torch.sigmoid(params["rgb_logits"])  # (N, 3) in (0, 1)

        renders, alphas, _ = rasterization(
            means=params["means"],
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=w,
            height=h,
            sh_degree=None,
            backgrounds=bg_color,
            packed=False,
            render_mode="RGB",
        )

        pred_img = renders[0]
        l1 = F.l1_loss(pred_img, gt_img)
        mse = F.mse_loss(pred_img, gt_img)
        loss = 0.85 * l1 + 0.15 * mse

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (step + 1) % 500 == 0 or step == 0 or (step + 1) == steps:
            cur_psnr = compute_psnr(pred_img.detach().clamp(0.0, 1.0), gt_img)
            vram_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step+1:4d}/{steps} | loss={loss.item():.4f} | train_psnr={cur_psnr:5.2f} dB | "
                f"gaussians={len(params['means']):6,d} | peak_vram={vram_alloc:6.1f} MB | t={elapsed:5.1f}s"
            )
            sys.stdout.flush()

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    # Đánh giá trên toàn bộ tập test tách riêng (held-out views)
    test_psnrs, test_ssims = [], []
    preview_pair = None
    with torch.no_grad():
        quats = F.normalize(params["quats"], dim=-1)
        scales = torch.exp(params["scales"].clamp(min=-7.5, max=-1.2))
        opacities = torch.sigmoid(params["opacities"])
        colors = torch.sigmoid(params["rgb_logits"])
        for k_i, tidx in enumerate(test_idx):
            gt_img = images[tidx].to(device)
            viewmat = w2cs[tidx].to(device).unsqueeze(0)
            renders, _, _ = rasterization(
                means=params["means"],
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=w,
                height=h,
                sh_degree=None,
                backgrounds=bg_color,
                packed=False,
                render_mode="RGB",
            )
            pred_img = renders[0].clamp(0.0, 1.0)
            test_psnrs.append(compute_psnr(pred_img, gt_img))
            test_ssims.append(
                float(
                    1.0
                    - ssim_loss(
                        pred_img.permute(2, 0, 1).unsqueeze(0),
                        gt_img.permute(2, 0, 1).unsqueeze(0),
                    ).item()
                )
            )
            if k_i == len(test_idx) // 2:
                gt_u8 = (gt_img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                pr_u8 = (pred_img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                preview_pair = np.concatenate([gt_u8, pr_u8], axis=1)

    mean_psnr = float(np.mean(test_psnrs))
    mean_ssim = float(np.mean(test_ssims))
    final_gaussians = int(len(params["means"]))

    # Chuyển RGB sigmoid về chuẩn f_dc_0..2 (SH bậc 0) để lưu .ply chuẩn 3DGS (17 floats)
    rgb_final = torch.sigmoid(params["rgb_logits"]).detach().cpu().numpy()
    sh0_final = (rgb_final - 0.5) / C0
    save_3dgs_ply(
        out_ply,
        means=params["means"].detach().cpu().numpy(),
        log_scales=params["scales"].clamp(min=-7.5, max=-1.2).detach().cpu().numpy(),
        quats=F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
        sh0=sh0_final,
        opacities_logit=params["opacities"].detach().cpu().numpy(),
    )
    ply_bytes = os.path.getsize(out_ply)

    if preview_pair is not None and out_preview_png:
        os.makedirs(os.path.dirname(out_preview_png), exist_ok=True)
        Image.fromarray(preview_pair).save(out_preview_png)

    print(
        f"  [DONE] {scene} ({res_label} {w}x{h}) | Test PSNR={mean_psnr:.2f} dB | Test SSIM={mean_ssim:.4f} | "
        f"Time={train_time_s:.1f}s | PeakVRAM={peak_alloc_mb:.1f} MB (res {peak_res_mb:.1f} MB) | "
        f"Gaussians={final_gaussians:,} | PLY={ply_bytes/1024/1024:.2f} MB"
    )
    sys.stdout.flush()

    return {
        "scene": scene,
        "resolution_label": res_label,
        "width": w,
        "height": h,
        "dataset_path": f"data/Replica/{scene}",
        "train_views": len(train_idx),
        "test_views": len(test_idx),
        "steps": steps,
        "init_gaussians": N,
        "final_gaussians": final_gaussians,
        "train_time_s": round(train_time_s, 2),
        "peak_vram_alloc_mb": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mb": round(peak_res_mb, 1),
        "test_psnr_db": round(mean_psnr, 2),
        "test_ssim": round(mean_ssim, 4),
        "ply_rel_path": os.path.relpath(out_ply, os.path.dirname(os.path.dirname(out_ply))),
        "ply_size_bytes": ply_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Real gsplat 3DGS training for Sprint S02 Pilot P2")
    parser.add_argument("--data_root", default="data/Replica", help="Đường dẫn thư mục Replica")
    parser.add_argument("--steps", type=int, default=3000, help="Số bước tối ưu mỗi cấu hình")
    parser.add_argument("--num_init", type=int, default=35000, help="Số điểm khởi tạo ban đầu")
    args = parser.parse_args()

    s02_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(s02_dir, ".."))
    data_root = os.path.join(root_dir, args.data_root) if not os.path.isabs(args.data_root) else args.data_root
    models_dir = os.path.join(s02_dir, "models")
    logs_dir = os.path.join(s02_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("=" * 88)
    print("  PILOT P2: HUAN LUYEN 3DGS THAT TREN REPLICA (room0 & office0, half-res & full-res)")
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  PyTorch   : {torch.__version__} | CUDA: {torch.version.cuda} | gsplat: {gsplat.__version__}")
    print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    print(f"  Dataset   : {args.data_root} | Steps/run: {args.steps}")
    print("=" * 88)
    sys.stdout.flush()

    configs = [
        ("room0", "half-res", 2, os.path.join(models_dir, "room0_half.ply"), os.path.join(logs_dir, "room0_half_gt_vs_render.png")),
        ("room0", "full-res", 1, os.path.join(models_dir, "room0.ply"), os.path.join(logs_dir, "room0_full_gt_vs_render.png")),
        ("office0", "half-res", 2, os.path.join(models_dir, "office0_half.ply"), os.path.join(logs_dir, "office0_half_gt_vs_render.png")),
        ("office0", "full-res", 1, os.path.join(models_dir, "office0.ply"), os.path.join(logs_dir, "office0_full_gt_vs_render.png")),
    ]

    results = []
    for scene, rlbl, sf, ply_p, png_p in configs:
        res = train_one_config(
            data_root=data_root,
            scene=scene,
            res_label=rlbl,
            scale_factor=sf,
            steps=args.steps,
            num_init=args.num_init,
            out_ply=ply_p,
            out_preview_png=png_p,
            seed=42,
        )
        results.append(res)

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gsplat_version": gsplat.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "command": " ".join(sys.argv),
        "runs": results,
    }
    json_path = os.path.join(logs_dir, "pilot_p2_metrics.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print(f"  [V] HOAN TAT 4 LUOT HUAN LUYEN THAT PILOT P2! Luu ket qua tai: {json_path}")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
