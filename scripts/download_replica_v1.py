# -*- coding: utf-8 -*-
"""
download_replica_v1.py
Tải song song (có resume HTTP Range) 17 phần của Replica-Dataset v1.0 (~31.6 GB)
từ GitHub Releases của facebookresearch/Replica-Dataset, sau đó giải nén trực tiếp
(streaming, không cần ghép file trung gian) đúng 2 file `habitat/mesh_semantic.ply`
và `habitat/info_semantic.json` cho 8 scene (`room_0..2`, `office_0..4`) vào `data/Replica_v1/`.
"""

import argparse
import io
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_URL = "https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0"
PARTS = [f"replica_v1_0.tar.gz.parta{chr(c)}" for c in range(ord("a"), ord("q") + 1)]
TARGET_SCENES = {"room_0", "room_1", "room_2", "office_0", "office_1", "office_2", "office_3", "office_4"}
TARGET_FILES = {"mesh_semantic.ply", "info_semantic.json"}


def _get_remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers.get("Content-Length", "0"))


def download_one_part(part_name: str, parts_dir: str, max_retries: int = 5) -> Tuple[str, int]:
    url = f"{BASE_URL}/{part_name}"
    dst = os.path.join(parts_dir, part_name)
    expected = _get_remote_size(url)

    for attempt in range(1, max_retries + 1):
        existing = os.path.getsize(dst) if os.path.isfile(dst) else 0
        if expected > 0 and existing == expected:
            print(f" [=] {part_name}: da du ({existing / 1e6:.1f} MB)", flush=True)
            return part_name, existing
        if expected > 0 and existing > expected:
            os.remove(dst)
            existing = 0

        headers = {"User-Agent": "Mozilla/5.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                if mode == "wb":
                    existing = 0
                written = existing
                with open(dst, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)  # 1 MB chunks
                        if not chunk:
                            break
                        f.write(chunk)
                        written += len(chunk)
            dt = max(time.perf_counter() - t0, 1e-3)
            if expected == 0 or written == expected:
                speed = (written - existing) / (1e6 * dt)
                print(
                    f" [+] {part_name}: xong {written / 1e6:.1f} MB ({speed:.1f} MB/s)",
                    flush=True,
                )
                return part_name, written
        except Exception as e:
            print(f" [!] {part_name} loi lan {attempt}/{max_retries}: {e}", flush=True)
            time.sleep(3 * attempt)

    raise RuntimeError(f"Khong the tai du {part_name} sau {max_retries} lan thu.")


class MultiFileStream(io.RawIOBase):
    """Đọc tuần tự nhiều file .partaa..partaq như một luồng duy nhất (không cần ghép file 31.6 GB)."""

    def __init__(self, file_paths: List[str]):
        self._paths = list(file_paths)
        self._idx = 0
        self._fh = open(self._paths[0], "rb") if self._paths else None

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray) -> int:
        if self._fh is None:
            return 0
        view = memoryview(b)
        total = 0
        n_req = len(b)
        while total < n_req and self._fh is not None:
            got = self._fh.readinto(view[total:])
            if got == 0:
                self._fh.close()
                self._idx += 1
                if self._idx < len(self._paths):
                    self._fh = open(self._paths[self._idx], "rb")
                else:
                    self._fh = None
            else:
                total += got
        return total

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


def extract_8_scenes_semantic_files(parts_dir: str, out_dir: str) -> int:
    part_paths = [os.path.join(parts_dir, p) for p in PARTS]
    for pp in part_paths:
        if not os.path.isfile(pp):
            raise FileNotFoundError(f"Thieu phan nen: {pp}")

    os.makedirs(out_dir, exist_ok=True)
    extracted = 0
    print("\n" + "=" * 84, flush=True)
    print("  DANG GIAI NEN STREAMING 8 SCENE (mesh_semantic.ply + info_semantic.json)...", flush=True)
    print("=" * 84, flush=True)

    raw_stream = MultiFileStream(part_paths)
    buf_stream = io.BufferedReader(raw_stream, buffer_size=4 << 20)
    try:
        with tarfile.open(fileobj=buf_stream, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                norm = member.name.replace("\\", "/").lstrip("./")
                parts = norm.split("/")
                # Tìm định dạng <scene>/habitat/<file> (có thể có 1 thư mục gốc bọc ngoài)
                scene_hit = next((p for p in parts if p in TARGET_SCENES), None)
                fname = parts[-1] if parts else ""
                if scene_hit and "habitat" in parts and fname in TARGET_FILES:
                    dst = os.path.join(out_dir, scene_hit, "habitat", fname)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with open(dst, "wb") as out_f:
                            while True:
                                buf = src_f.read(1 << 20)
                                if not buf:
                                    break
                                out_f.write(buf)
                        extracted += 1
                        sz_mb = os.path.getsize(dst) / (1024 * 1024)
                        print(f" [V] Extracted ({extracted}/16): {scene_hit}/habitat/{fname} ({sz_mb:.2f} MB)", flush=True)
                        if extracted >= len(TARGET_SCENES) * len(TARGET_FILES):
                            break
    finally:
        buf_stream.close()
        raw_stream.close()

    print(f"[V] Hoan tat giai nen {extracted}/16 file vao: {out_dir}", flush=True)
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & selectively extract Replica-Dataset v1.0")
    parser.add_argument("--parts-dir", default=os.path.join(ROOT_DIR, "data", "Replica_v1_parts"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "data", "Replica_v1"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--cleanup", action="store_true", help="Xoa 17 file nen sau khi giai nen xong")
    args = parser.parse_args()

    os.makedirs(args.parts_dir, exist_ok=True)

    if not args.extract_only:
        print("=" * 84, flush=True)
        print(f"  TAI REPLICA-DATASET v1.0 (17 phan ~31.6 GB, {args.workers} luong song song, co resume)", flush=True)
        print(f"  Thu muc tam: {args.parts_dir}", flush=True)
        print("=" * 84, flush=True)
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(download_one_part, p, args.parts_dir) for p in PARTS]
            for fut in as_completed(futs):
                _, sz = fut.result()
                total_bytes += sz
        print(f"[V] Da tai xong 17/17 phan ({total_bytes / (1024 ** 3):.2f} GB)!", flush=True)

    n_ext = extract_8_scenes_semantic_files(args.parts_dir, args.out_dir)
    if args.cleanup and n_ext >= 16:
        import shutil
        shutil.rmtree(args.parts_dir, ignore_errors=True)
        print(f"[V] Da xoa thu muc nen tam: {args.parts_dir}", flush=True)
    return 0 if n_ext >= 16 else 1


if __name__ == "__main__":
    sys.exit(main())
