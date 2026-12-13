# -*- coding: utf-8 -*-
"""
manage_ply_assets.py
Quản lý 14 file .ply (~172 MB) giữa Git LFS (.gitattributes) và GitHub Release assets:
  - `--generate`: Quét toàn bộ file .ply trong Sprint02/models/ và Sprint03/models/,
                  tính SHA256, phát hiện bản trùng (room0.ply, office0.ply) và xuất
                  models_manifest.json.
  - `--verify`:   Kiểm tra toàn vẹn SHA256 các file .ply cục bộ so với models_manifest.json.
  - `--download-release <owner/repo> <tag>`: Tải tự động các file .ply từ GitHub Release asset.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from typing import Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(ROOT_DIR, "models_manifest.json")
MODEL_DIRS = [
    "models",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_manifest() -> Dict:
    entries: List[Dict] = []
    seen_hashes: Dict[str, str] = {}
    total_bytes = 0
    dup_bytes = 0

    for rel_dir in MODEL_DIRS:
        abs_dir = os.path.join(ROOT_DIR, rel_dir)
        if not os.path.isdir(abs_dir):
            continue
        for fn in sorted(os.listdir(abs_dir)):
            if not fn.endswith(".ply"):
                continue
            abs_path = os.path.join(abs_dir, fn)
            rel_path = os.path.join(rel_dir, fn).replace("\\", "/")
            size = os.path.getsize(abs_path)
            digest = sha256_file(abs_path)
            dup_of = seen_hashes.get(digest)
            if dup_of is None:
                seen_hashes[digest] = rel_path
            else:
                dup_bytes += size
            total_bytes += size
            entries.append({
                "path": rel_path,
                "asset_name": rel_path.replace("/", "__"),
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 2),
                "sha256": digest,
                "duplicate_of": dup_of,
            })

    manifest = {
        "num_files": len(entries),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "unique_size_mb": round((total_bytes - dup_bytes) / (1024 * 1024), 2),
        "duplicate_size_mb": round(dup_bytes / (1024 * 1024), 2),
        "git_lfs_configured": os.path.isfile(os.path.join(ROOT_DIR, ".gitattributes")),
        "files": entries,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"[V] Da tao {MANIFEST_PATH}: {manifest['num_files']} files, "
        f"total={manifest['total_size_mb']} MB (unique={manifest['unique_size_mb']} MB, "
        f"duplicate={manifest['duplicate_size_mb']} MB)"
    )
    return manifest


def verify_manifest() -> int:
    if not os.path.isfile(MANIFEST_PATH):
        print("[-] Chua co models_manifest.json. Chay --generate truoc.")
        return 1
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    ok_cnt = 0
    for item in manifest["files"]:
        p = os.path.join(ROOT_DIR, item["path"])
        if not os.path.isfile(p):
            print(f" [-] MISSING: {item['path']}")
            continue
        actual = sha256_file(p)
        if actual == item["sha256"]:
            ok_cnt += 1
        else:
            print(f" [-] HASH MISMATCH: {item['path']}")
    total = len(manifest["files"])
    print(f"[{'V' if ok_cnt == total else '-'}] Verify PLY manifest: {ok_cnt}/{total} files OK")
    return 0 if ok_cnt == total else 1


def download_from_release(repo: str, tag: str) -> int:
    if not os.path.isfile(MANIFEST_PATH):
        print("[-] Chua co models_manifest.json.")
        return 1
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    for item in manifest["files"]:
        dst = os.path.join(ROOT_DIR, item["path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isfile(dst) and sha256_file(dst) == item["sha256"]:
            print(f" [=] Skip (valid): {item['path']}")
            continue
        url = f"https://github.com/{repo}/releases/download/{tag}/{item['asset_name']}"
        print(f" [+] Downloading {url} -> {item['path']}")
        urllib.request.urlretrieve(url, dst)
    return verify_manifest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage 3DGS .ply assets (Git LFS / GitHub Release)")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--download-release", nargs=2, metavar=("OWNER_REPO", "TAG"))
    args = parser.parse_args()

    if args.generate:
        generate_manifest()
    if args.download_release:
        return download_from_release(args.download_release[0], args.download_release[1])
    if args.verify or not (args.generate or args.download_release):
        return verify_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
