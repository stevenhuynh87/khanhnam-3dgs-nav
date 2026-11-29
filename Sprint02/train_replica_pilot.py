# -*- coding: utf-8 -*-
"""
train_replica_pilot.py
Huấn luyện 3D Gaussian Splatting (3DGS) CHUẨN theo giao thức Pilot P2 (Roadmap Sprint S02)
bằng thư viện gsplat==1.5.3 trong Docker GPU trên bộ dữ liệu ảnh RGB-D Replica thật:
  - Giao thức P2 chuẩn:
      + half-res (600x340):  7,000 bước, SH bậc 3 (progressive), DefaultStrategy densification (split/clone/prune)
      + full-res (1200x680): 30,000 bước, SH bậc 3 (progressive), DefaultStrategy densification (split/clone/prune)
  - Dữ liệu: data/Replica/room0 (RGB-D) và data/Replica/office0 (RGB-D sau khi tải đủ depth)
  - Phân chia tập test: lấy mỗi frame thứ 8 của chuỗi stride-5 (175 train / 25 test views).
    Lưu ý khoa học: do test view nằm xen kẽ dọc quỹ đạo với train view, Test PSNR đo chất lượng
    nội suy dọc quỹ đạo (along-trajectory interpolation).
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


@torch.no_grad()
def compute_ssim_eval(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> float:
    """Tính SSIM ở chế độ no_grad (float32 clamped) chỉ phục vụ đánh giá tập test."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2
    x = img1.permute(2, 0, 1).unsqueeze(0).float()
    y = img2.permute(2, 0, 1).unsqueeze(0).float()
    mu1 = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = (F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu2_sq).clamp(min=0.0)
    sigma12 = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return float(ssim_map.clamp(-1.0, 1.0).mean().item())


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
    has_depth = os.path.isdir(depth_dir) and len(os.listdir(depth_dir)) > 0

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

    images_t = torch.from_numpy(np.stack(images, axis=0))
    c2ws_np = np.stack(c2ws, axis=0)
    w2cs_t = torch.from_numpy(np.stack(w2cs, axis=0))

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


def init_point_cloud_rgbd(scene_data: Dict, num_init: int = 35000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Khởi tạo đám mây điểm 3D trực tiếp từ ảnh RGB-D của các khung hình train."""
    if not scene_data["has_depth"]:
        raise RuntimeError(
            f"Thiếu thư mục depth/ tại {scene_data['scene_dir']}. "
            "Cần tải depth bằng Sprint01/scripts/download_replica_rgbd.py trước khi train."
        )
    rng = np.random.default_rng(seed)
    c2ws = scene_data["c2ws_np"]
    train_idx = scene_data["train_indices"]
    cam = scene_data["cam_raw"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    d_scale = scene_data["depth_scale"]

    pts_list, cols_list = [], []
    sample_views = train_idx[:: max(1, len(train_idx) // 40)]
    per_view = max(400, (num_init // len(sample_views)) + 200)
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
        valid = (zs > 0.20) & (zs < 8.0)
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


def train_standard_3dgs(
    data_root: str,
    scene: str,
    res_label: str,
    scale_factor: int,
    steps: int,
    num_init: int,
    sh_degree: int,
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
    K = scene_data["K"].to(device).unsqueeze(0)
    images = scene_data["images"]
    w2cs = scene_data["w2cs"]
    train_idx = scene_data["train_indices"]
    test_idx = scene_data["test_indices"]

    pts_np, cols_np = init_point_cloud_rgbd(scene_data, num_init=num_init, seed=seed)
    N = len(pts_np)
    cam_positions = scene_data["c2ws_np"][:, :3, 3]
    scene_scale = float(np.linalg.norm(cam_positions.max(0) - cam_positions.min(0)) * 0.5)
    scene_scale = max(scene_scale, 1.5)

    C0 = 0.28209479177387814
    sh0_init = ((cols_np - 0.5) / C0).astype(np.float32)
    n_sh_rest = (sh_degree + 1) ** 2 - 1

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts_np).to(device)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(0.025), dtype=torch.float32, device=device)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.5 / 0.5), dtype=torch.float32, device=device)),
        "sh0": torch.nn.Parameter(torch.from_numpy(sh0_init).to(device).unsqueeze(1)),          # (N, 1, 3)
        "shN": torch.nn.Parameter(torch.zeros((N, n_sh_rest, 3), dtype=torch.float32, device=device)),  # (N, 15, 3)
    })

    # Learning rates chuẩn gsplat/simple_trainer (means lr nhân scene_scale)
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
        "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0, eps=1e-15),
    }
    means_sched = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=(0.01) ** (1.0 / max(1, steps))
    )

    # DefaultStrategy chuẩn của gsplat (adaptive split / clone / prune / opacity reset)
    refine_stop = min(15000, int(steps * 0.65))
    strategy = DefaultStrategy(
        prune_opa=0.01,
        grow_grad2d=0.0005,
        grow_scale3d=0.015,
        prune_scale3d=0.1,
        refine_start_iter=500,
        refine_stop_iter=refine_stop,
        reset_every=3000,
        refine_every=200,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)
    bg_color = torch.zeros(1, 3, dtype=torch.float32, device=device)

    print(
        f"\n--- [TRAIN STANDARD 3DGS] scene={scene} | res={res_label} ({w}x{h}) | "
        f"steps={steps:,} | sh_degree={sh_degree} | init_pts={N:,} | scene_scale={scene_scale:.2f} ---"
    )
    sys.stdout.flush()

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    log_interval = 1000 if steps <= 7000 else 5000

    for step in range(steps):
        idx = int(train_idx[int(rng.integers(0, len(train_idx)))])
        gt_img = images[idx].to(device, non_blocking=True)
        viewmat = w2cs[idx].to(device, non_blocking=True).unsqueeze(0)

        active_sh = min(step // 1000, sh_degree)
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)  # (N, 16, 3)

        renders, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=w,
            height=h,
            sh_degree=active_sh,
            backgrounds=bg_color,
            packed=False,
            render_mode="RGB",
        )
        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        pred_img = renders[0]
        loss = 0.85 * F.l1_loss(pred_img, gt_img) + 0.15 * F.mse_loss(pred_img, gt_img)

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()

        strategy.step_post_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)

        if step == 0 or (step + 1) % log_interval == 0 or (step + 1) == steps:
            cur_psnr = compute_psnr(pred_img.detach().clamp(0.0, 1.0), gt_img)
            vram_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step+1:5d}/{steps} | sh={active_sh} | loss={loss.item():.4f} | "
                f"train_psnr={cur_psnr:5.2f} dB | gaussians={len(params['means']):7,d} | "
                f"peak_vram={vram_alloc:6.1f} MB | t={elapsed:6.1f}s"
            )
            sys.stdout.flush()

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    # Đánh giá trên 25 held-out test views (nội suy dọc quỹ đạo: mỗi frame thứ 8 của chuỗi stride-5)
    test_psnrs, test_ssims = [], []
    preview_pair = None
    with torch.no_grad():
        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        for k_i, tidx in enumerate(test_idx):
            gt_img = images[tidx].to(device)
            viewmat = w2cs[tidx].to(device).unsqueeze(0)
            renders, _, _ = rasterization(
                means=params["means"],
                quats=params["quats"],
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=w,
                height=h,
                sh_degree=sh_degree,
                backgrounds=bg_color,
                packed=False,
                render_mode="RGB",
            )
            pred_img = renders[0].clamp(0.0, 1.0)
            test_psnrs.append(compute_psnr(pred_img, gt_img))
            test_ssims.append(compute_ssim_eval(pred_img, gt_img))
            if k_i == len(test_idx) // 2:
                gt_u8 = (gt_img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                pr_u8 = (pred_img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                preview_pair = np.concatenate([gt_u8, pr_u8], axis=1)

    mean_psnr = float(np.mean(test_psnrs))
    mean_ssim = float(np.mean(test_ssims))
    final_gaussians = int(len(params["means"]))

    save_3dgs_ply(
        out_ply,
        means=params["means"].detach().cpu().numpy(),
        log_scales=params["scales"].detach().cpu().numpy(),
        quats=params["quats"].detach().cpu().numpy(),
        sh0=params["sh0"].detach().cpu().numpy()[:, 0, :],
        opacities_logit=params["opacities"].detach().cpu().numpy(),
    )
    ply_bytes = os.path.getsize(out_ply)

    if preview_pair is not None and out_preview_png:
        os.makedirs(os.path.dirname(out_preview_png), exist_ok=True)
        Image.fromarray(preview_pair).save(out_preview_png)

    print(
        f"  [DONE] {scene} ({res_label} {w}x{h}, {steps:,} steps) | "
        f"Test PSNR (interp)={mean_psnr:.2f} dB | Test SSIM={mean_ssim:.4f} | "
        f"Time={train_time_s:.1f}s | PeakVRAM={peak_alloc_mb:.1f} MB (res {peak_res_mb:.1f} MB) | "
        f"Gaussians={N:,}->{final_gaussians:,} | PLY={ply_bytes/1024/1024:.2f} MB"
    )
    sys.stdout.flush()

    return {
        "scene": scene,
        "resolution_label": res_label,
        "width": w,
        "height": h,
        "dataset_path": f"data/Replica/{scene}",
        "protocol": "standard_3dgs_sh3_default_strategy",
        "sh_degree": sh_degree,
        "densification": "DefaultStrategy (split/clone/prune/reset)",
        "test_split_note": "every 8th frame of stride-5 trajectory (along-trajectory interpolation)",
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
    parser = argparse.ArgumentParser(description="Standard 3DGS P2 training (7k half / 30k full, SH3 + DefaultStrategy)")
    parser.add_argument("--data_root", default="data/Replica")
    parser.add_argument("--half_steps", type=int, default=7000)
    parser.add_argument("--full_steps", type=int, default=30000)
    parser.add_argument("--num_init", type=int, default=35000)
    parser.add_argument("--sh_degree", type=int, default=3)
    args = parser.parse_args()

    s02_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(s02_dir, ".."))
    data_root = os.path.join(root_dir, args.data_root) if not os.path.isabs(args.data_root) else args.data_root
    models_dir = os.path.join(s02_dir, "models")
    logs_dir = os.path.join(s02_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("=" * 92)
    print("  PILOT P2 CHUAN: 3DGS (SH=3 + DefaultStrategy Densification) TREN REPLICA RGB-D")
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  PyTorch   : {torch.__version__} | CUDA: {torch.version.cuda} | gsplat: {gsplat.__version__}")
    print(f"  GPU       : {torch.cuda.get_device_name(0)} (Laptop ca nhan, 6GB VRAM)")
    print(f"  Protocol  : half-res {args.half_steps:,} steps | full-res {args.full_steps:,} steps | init={args.num_init:,}")
    print("=" * 92)
    sys.stdout.flush()

    configs = [
        ("room0", "half-res", 2, args.half_steps, os.path.join(models_dir, "room0_half.ply"), os.path.join(logs_dir, "room0_half_gt_vs_render.png")),
        ("room0", "full-res", 1, args.full_steps, os.path.join(models_dir, "room0.ply"), os.path.join(logs_dir, "room0_full_gt_vs_render.png")),
        ("office0", "half-res", 2, args.half_steps, os.path.join(models_dir, "office0_half.ply"), os.path.join(logs_dir, "office0_half_gt_vs_render.png")),
        ("office0", "full-res", 1, args.full_steps, os.path.join(models_dir, "office0.ply"), os.path.join(logs_dir, "office0_full_gt_vs_render.png")),
    ]

    results = []
    for scene, rlbl, sf, st, ply_p, png_p in configs:
        res = train_standard_3dgs(
            data_root=data_root,
            scene=scene,
            res_label=rlbl,
            scale_factor=sf,
            steps=st,
            num_init=args.num_init,
            sh_degree=args.sh_degree,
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
        "gpu_note": "Personal laptop GPU (not university server GPU)",
        "protocol": f"Standard 3DGS (SH degree {args.sh_degree} + DefaultStrategy densification; {args.half_steps} half / {args.full_steps} full)",
        "command": " ".join(sys.argv),
        "runs": results,
    }
    json_path = os.path.join(logs_dir, "pilot_p2_metrics.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2, ensure_ascii=False)

    print("\n" + "=" * 92)
    print(f"  [V] HOAN TAT 4 LUOT HUAN LUYEN CHUAN PILOT P2! Ket qua: {json_path}")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    sys.exit(main())
