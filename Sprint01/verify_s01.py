# -*- coding: utf-8 -*-
r"""
verify_s01.py
Script kiểm chứng toàn diện cho Sprint 01 (Single Source of Truth tại docs/):
- Kiểm tra cấu trúc gọn nhẹ trong Sprint01/ & các file tài liệu duy nhất tại docs/
- Kiểm tra Dockerfile ghim gsplat==1.5.3 và đường dẫn script sạch
- Đọc giá trị thật trong gpu_container_check.log, smoke_test.log, image_fitting.log,
  replica_check.log, hm3d_minival_check.log
- Kiểm tra docs/compute_profile.md và docs/lit-matrix.csv (>=20 bài, 100% URL hợp lệ)
- Phân giải từng đường dẫn tương đối [text](path) trong toàn bộ file Markdown S01 (0 link hỏng)
"""

import csv
import os
import re
import subprocess
import sys
from typing import List, Tuple


def check_structure(root: str, s01_dir: str, docs_dir: str) -> bool:
    required_files = [
        os.path.join(s01_dir, "README.md"),
        os.path.join(s01_dir, "demo_s01.bat"),
        os.path.join(s01_dir, "docker", "Dockerfile"),
        os.path.join(s01_dir, "scripts", "smoke_test_gsplat.py"),
        os.path.join(s01_dir, "scripts", "download_replica_rgbd.py"),
        os.path.join(s01_dir, "scripts", "download_replica.bat"),
        os.path.join(s01_dir, "scripts", "download_hm3d_semantics.bat"),
        os.path.join(s01_dir, "Replica", "win_download.bat"),
        os.path.join(s01_dir, "HM3D-Semantics", "download_minival.bat"),
        os.path.join(s01_dir, "HM3D-Semantics", "metadata.csv"),
        os.path.join(s01_dir, "logs", "gpu_host_config.txt"),
        os.path.join(s01_dir, "logs", "gpu_container_check.log"),
        os.path.join(s01_dir, "logs", "smoke_test.log"),
        os.path.join(s01_dir, "logs", "image_fitting.log"),
        os.path.join(s01_dir, "logs", "replica_check.log"),
        os.path.join(s01_dir, "logs", "hm3d_minival_check.log"),
        os.path.join(s01_dir, "results", "simulation_result.gif"),
        os.path.join(s01_dir, "results", "target_vs_render.png"),
        os.path.join(docs_dir, "compute_profile.md"),
        os.path.join(docs_dir, "lit-matrix.csv"),
        os.path.join(docs_dir, "lit-matrix.md"),
        os.path.join(docs_dir, "reports", "S01.md"),
    ]
    missing = [os.path.relpath(p, root) for p in required_files if not os.path.isfile(p)]
    duplicates = [
        rel for rel in [
            "Sprint01/compute_profile.md",
            "Sprint01/lit-matrix.csv",
            "Sprint01/lit-matrix.md",
            "Sprint01/S01_Report.md",
            "docs/S01/S01.md",
        ]
        if os.path.exists(os.path.join(root, rel))
    ]
    ok = (len(missing) == 0) and (len(duplicates) == 0)
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 1. Cau truc Sprint01/ & docs/ (0 ban trung)  | "
        f"Files={len(required_files)-len(missing)}/{len(required_files)}, Duplicates={len(duplicates)}"
    )
    if missing:
        print(f"    Missing: {missing}")
    if duplicates:
        print(f"    Duplicates: {duplicates}")
    return ok


def check_dockerfile_and_gpu(s01_dir: str) -> bool:
    df = open(os.path.join(s01_dir, "docker", "Dockerfile"), "r", encoding="utf-8", errors="ignore").read()
    gl = open(os.path.join(s01_dir, "logs", "gpu_container_check.log"), "r", encoding="utf-8", errors="ignore").read()
    pinned = "gsplat==1.5.3" in df
    has_gpu = ("RTX 4050" in gl) and ("CUDA Available    : True" in gl)
    ok = pinned and has_gpu
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 2. Dockerfile (gsplat==1.5.3) & GPU log      | Pinned={pinned}, GPU_OK={has_gpu}")
    return ok


def check_smoke_and_fitting(s01_dir: str) -> bool:
    st = open(os.path.join(s01_dir, "logs", "smoke_test.log"), "r", encoding="utf-8", errors="ignore").read()
    im = open(os.path.join(s01_dir, "logs", "image_fitting.log"), "r", encoding="utf-8", errors="ignore").read()
    has_pass = "gsplat rasterization smoke test: PASS" in st
    m_ms = re.search(r"([0-9]+\.?[0-9]*)\s*ms", st)
    m_psnr = re.findall(r"PSNR:\s*([0-9]+\.?[0-9]*)\s*dB", im)
    ok = has_pass and (m_ms is not None) and (float(m_ms.group(1)) < 50.0) and bool(m_psnr) and (float(m_psnr[-1]) > 20.0)
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 3. Smoke test & Image fitting (so do that)   | "
        f"{m_ms.group(1) if m_ms else '?'} ms/frame, PSNR={m_psnr[-1] if m_psnr else '?'} dB"
    )
    return ok


def check_compute_and_lit(docs_dir: str) -> bool:
    cp = open(os.path.join(docs_dir, "compute_profile.md"), "r", encoding="utf-8").read()
    cp_ok = ("i7-13620H" in cp) and ("RTX 4050" in cp) and ("gsplat==1.5.3" in cp) and ("Chưa đo" in cp)
    rows = list(csv.DictReader(open(os.path.join(docs_dir, "lit-matrix.csv"), "r", encoding="utf-8")))
    valid_urls = sum(1 for r in rows if (r.get("DOI_URL") or "").strip().startswith(("http://", "https://")))
    has_semsafe = any("2609.19330" in (r.get("DOI_URL") or "") for r in rows)
    lit_ok = (len(rows) >= 20) and (valid_urls == len(rows)) and has_semsafe
    print(
        f" {'[V] PASS' if (cp_ok and lit_ok) else '[-] FAIL'} | 4. compute_profile.md & lit-matrix.csv       | "
        f"CP_OK={cp_ok}, Papers={len(rows)}, ValidURLs={valid_urls}/{len(rows)}"
    )
    return cp_ok and lit_ok


def check_data_logs(s01_dir: str) -> bool:
    t_rep = open(os.path.join(s01_dir, "logs", "replica_check.log"), "r", encoding="utf-8", errors="ignore").read()
    t_hm = open(os.path.join(s01_dir, "logs", "hm3d_minival_check.log"), "r", encoding="utf-8", errors="ignore").read()
    m_rep = re.search(r"Total files:\s*([0-9]+)", t_rep)
    m_hm_scenes = re.search(r"Tong so toa nha \(scenes\) trong minival\s*:\s*([0-9]+)", t_hm)
    m_hm_sem_sc = re.search(r"So file semantic\.txt \(co nhan ngu nghia\)\s*:\s*([0-9]+)", t_hm)
    m_hm_sem = re.search(r"Tong so semantic instances \(minival\)\s*:\s*([0-9,]+)", t_hm)
    rep_cnt = int(m_rep.group(1)) if m_rep else 0
    hm_sc = int(m_hm_scenes.group(1)) if m_hm_scenes else 0
    hm_sem_sc = int(m_hm_sem_sc.group(1)) if m_hm_sem_sc else 0
    hm_inst = int(m_hm_sem.group(1).replace(",", "")) if m_hm_sem else 0
    ok = (rep_cnt >= 6000) and (hm_sc == 10) and (hm_sem_sc == 4) and (hm_inst >= 3000)
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 5. Log kiem ke Replica & HM3D minival        | "
        f"Replica={rep_cnt} files, HM3D={hm_sc} geom / {hm_sem_sc} sem ({hm_inst:,} inst)"
    )
    return ok


def check_markdown_links(md_files: List[Tuple[str, str]]) -> bool:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken: List[str] = []
    abs_hits: List[str] = []
    drive_pat = "D:" + "\\Cuda"

    for path, label in md_files:
        if not os.path.isfile(path):
            broken.append(f"thieu:{label}")
            continue
        text = open(path, "r", encoding="utf-8", errors="ignore").read()
        if "file:///D:" in text or "file:///d:" in text or drive_pat in text:
            abs_hits.append(label)
        base_dir = os.path.dirname(path)
        for m in link_re.finditer(text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean_target = target.split("#")[0]
            if not clean_target:
                continue
            resolved = os.path.normpath(os.path.join(base_dir, clean_target))
            if not os.path.exists(resolved):
                broken.append(f"{label}->{clean_target}")

    ok = (len(broken) == 0) and (len(abs_hits) == 0)
    if ok:
        print(f" [V] PASS | 6. Link tuong doi trong {len(md_files)} file MD S01         | 0 link hong, 0 duong dan cung")
    else:
        print(f" [-] FAIL | 6. Link Markdown S01                         | Broken={broken}, AbsPath={abs_hits}")
    return ok


def main() -> int:
    s01_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(s01_dir, ".."))
    docs_dir = os.path.join(root, "docs")

    print("\n" + "=" * 88)
    print("   KIEM CHUNG TOAN DIEN SPRINT 01 (SINGLE SOURCE OF TRUTH: docs/ + Sprint01/)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 88 + "\n")

    c1 = check_structure(root, s01_dir, docs_dir)
    c2 = check_dockerfile_and_gpu(s01_dir)
    c3 = check_smoke_and_fitting(s01_dir)
    c4 = check_compute_and_lit(docs_dir)
    c5 = check_data_logs(s01_dir)
    c6 = check_markdown_links([
        (os.path.join(docs_dir, "reports", "S01.md"), "docs/reports/S01.md"),
        (os.path.join(docs_dir, "compute_profile.md"), "docs/compute_profile.md"),
        (os.path.join(s01_dir, "README.md"), "Sprint01/README.md"),
    ])

    all_pass = c1 and c2 and c3 and c4 and c5 and c6
    print("\n" + "=" * 88)
    print("[V] TAT CA 6 HANG MUC SPRINT 01 PASS 100%!" if all_pass else "[-] Co muc chua PASS.")
    print("=" * 88 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
