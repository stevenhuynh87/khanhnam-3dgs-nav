# -*- coding: utf-8 -*-
"""
download_replica_rgbd.py
Tải bộ dữ liệu Replica RGB-D chuẩn (color, depth, intrinsic, pose) từ kho công khai
HuggingFace `the-masses/ReplicaOcc` (Apache-2.0) vào thư mục `data/Replica/`.
Hỗ trợ tải đa luồng và bỏ qua file đã tồn tại để resume an toàn.
"""

import os
import sys
import json
import time
import socket
import argparse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

socket.setdefaulttimeout(20)

REPO_BASE = "https://huggingface.co/datasets/the-masses/ReplicaOcc"
ALL_SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_one(rel_path: str, expected_size: int, out_dir: str, retries: int = 5) -> int:
    # rel_path: Replica_OCC/sequences/room0/color/0.jpg -> lưu dưới data/Replica/room0/color/0.jpg
    sub_rel = rel_path.replace("Replica_OCC/sequences/", "", 1)
    dst = os.path.join(out_dir, sub_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    if os.path.isfile(dst) and (expected_size <= 0 or os.path.getsize(dst) == expected_size):
        return 0  # Đã có sẵn

    url = f"{REPO_BASE}/resolve/main/{rel_path}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
            return len(data)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                retry_after = e.headers.get("Retry-After")
                wait_s = int(retry_after) if (retry_after and retry_after.isdigit()) else (30 * (attempt + 1))
                time.sleep(min(wait_s, 120))
                continue
            if attempt == retries - 1:
                raise
            time.sleep(2.0 + attempt)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 + attempt)
    return 0


def list_scene_files(scene: str, include_depth: bool = True):
    subdirs = ["intrinsic", "pose", "color"]
    if include_depth:
        subdirs.append("depth")
    items = []
    for sd in subdirs:
        api_url = f"https://huggingface.co/api/datasets/the-masses/ReplicaOcc/tree/main/Replica_OCC/sequences/{scene}/{sd}"
        entries = fetch_json(api_url)
        for e in entries:
            if e.get("type") == "file":
                items.append((e["path"], int(e.get("size", 0))))
    return items


def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_out = os.path.join(root_dir, "data", "Replica")

    parser = argparse.ArgumentParser(description="Tải dữ liệu Replica RGB-D (8 scenes chuẩn 3DGS)")
    parser.add_argument("--scenes", nargs="+", default=["room0", "office0"], choices=ALL_SCENES)
    parser.add_argument("--all", action="store_true", help="Tải toàn bộ 8 scenes Replica")
    parser.add_argument("--no-depth", action="store_true", help="Bỏ qua ảnh depth nếu chỉ cần RGB + pose")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", default=default_out)
    args = parser.parse_args()

    scenes = ALL_SCENES if args.all else args.scenes
    include_depth = not args.no_depth
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print(f"  TAI REPLICA RGB-D DATASET | Scenes={scenes} | Depth={include_depth}")
    print(f"  Thu muc dich: {args.out}")
    print("=" * 78, flush=True)

    # Tải cam_params.json chung
    download_one("Replica_OCC/sequences/cam_params.json", 0, args.out)

    for sc in scenes:
        t0 = time.time()
        items = list_scene_files(sc, include_depth=include_depth)
        total_mb = sum(sz for _, sz in items) / 1e6
        print(f"\n[+] Scene {sc}: {len(items)} files (~{total_mb:.1f} MB)...", flush=True)

        done_cnt = 0
        dl_bytes = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(download_one, p, sz, args.out) for p, sz in items]
            for fut in as_completed(futs):
                dl_bytes += fut.result()
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(items):
                    elapsed = max(time.time() - t0, 1e-3)
                    mb_s = (dl_bytes / 1e6) / elapsed
                    print(f"    {sc}: {done_cnt}/{len(items)} files ({dl_bytes/1e6:.1f} MB, {mb_s:.2f} MB/s)", flush=True)

    print("\n[V] Hoan tat tai Replica RGB-D dataset!")


if __name__ == "__main__":
    main()
