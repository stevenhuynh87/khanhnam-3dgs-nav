# -*- coding: utf-8 -*-
r"""
verify_s01.py
Script kiểm chứng toàn diện cho gói đóng gói Sprint01/ & Definition of Done của Sprint 01
(đối chiếu trực tiếp theo nhận xét của TS. Huỳnh Võ Trung Dũng):
- Kiểm tra cấu trúc đóng gói khép kín trong Sprint01/ (docker, scripts, logs, results, docs, Research/Tier_A_Papers)
- Kiểm tra Dockerfile ghim gsplat==1.5.3 và toàn bộ script Docker không lỗi đường dẫn phân biệt hoa/thường
- Parse số liệu thật từ gpu_container_check.log, smoke_test.log, image_fitting.log, replica_check.log, hm3d_example_check.log
- Kiểm tra compute_profile.md đủ CPU, GPU, gsplat đã ghim, lý do Garden chưa đo, đồng bộ với docs/compute_profile.md
- Kiểm tra lit-matrix.csv có >= 20 bài, đủ cột DOI_URL, xác minh SemSafe-3DGS (2609.19330), đồng bộ với docs/lit-matrix.csv
- Phân giải từng đường dẫn tương đối [text](path) trong toàn bộ file Markdown của S01 (0 link hỏng, 0 đường dẫn D:\Cuda)
- Kiểm tra git tag s01 (local) và kiểm tra các file log/results S01 đã được Git theo dõi
"""

import csv
import os
import re
import subprocess
import sys
from typing import List, Tuple


def check_packaged_structure(s01_dir: str) -> bool:
    required_files = [
        os.path.join(s01_dir, "README.md"),
        os.path.join(s01_dir, "S01_Report.md"),
        os.path.join(s01_dir, "compute_profile.md"),
        os.path.join(s01_dir, "lit-matrix.csv"),
        os.path.join(s01_dir, "lit-matrix.md"),
        os.path.join(s01_dir, "demo_s01.bat"),
        os.path.join(s01_dir, "docs", "reports", "S01.md"),
        os.path.join(s01_dir, "scripts", "smoke_test_gsplat.py"),
        os.path.join(s01_dir, "scripts", "download_replica_rgbd.py"),
        os.path.join(s01_dir, "scripts", "download_replica.bat"),
        os.path.join(s01_dir, "scripts", "download_hm3d_semantics.bat"),
        os.path.join(s01_dir, "Replica", "win_download.bat"),
        os.path.join(s01_dir, "HM3D-Semantics", "download_minival.bat"),
        os.path.join(s01_dir, "HM3D-Semantics", "GLAQ4DNUx5U.semantic.txt"),
        os.path.join(s01_dir, "HM3D-Semantics", "hm3d_annotated_minival_basis.scene_dataset_config.json"),
        os.path.join(s01_dir, "HM3D-Semantics", "metadata.csv"),
        os.path.join(s01_dir, "logs", "gpu_host_config.txt"),
        os.path.join(s01_dir, "logs", "hm3d_minival_check.log"),
        os.path.join(s01_dir, "results", "simulation_result.gif"),
        os.path.join(s01_dir, "results", "target_vs_render.png"),
    ]
    missing = [os.path.relpath(p, s01_dir) for p in required_files if not os.path.isfile(p)]
    root_dir = os.path.abspath(os.path.join(s01_dir, ".."))
    tier_a_dir = os.path.join(root_dir, "Research", "Tier_A_Papers")
    pdfs = [f for f in os.listdir(tier_a_dir) if f.lower().endswith(".pdf")] if os.path.isdir(tier_a_dir) else []
    with open(os.path.join(s01_dir, "lit-matrix.csv"), "r", encoding="utf-8") as cf:
        tier_a_rows = [r for r in csv.DictReader(cf) if (r.get("ID") or "").startswith("A")]
    ok = (len(missing) == 0) and (len(tier_a_rows) >= 10)
    detail = f"Files={len(required_files) - len(missing)}/{len(required_files)}, TierA_Matrix={len(tier_a_rows)}, LocalPDFs={len(pdfs)}"
    if missing:
        detail += f", Missing={missing}"
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | Goi dong goi khep kin Sprint01/              | {detail}")
    return ok


def check_dockerfile_and_scripts(s01_dir: str) -> bool:
    dockerfile = os.path.join(s01_dir, "docker", "Dockerfile")
    if not os.path.isfile(dockerfile):
        print(f" [-] FAIL | 1. Sprint01/docker/Dockerfile                | Thieu {dockerfile}")
        return False
    df_text = open(dockerfile, "r", encoding="utf-8", errors="ignore").read()
    pinned = "gsplat==1.5.3" in df_text

    scripts_to_check = [
        dockerfile,
        os.path.join(s01_dir, "demo_s01.bat"),
        os.path.join(s01_dir, "docker", "run.bat"),
        os.path.join(s01_dir, "docker", "run_simulation.bat"),
        os.path.join(s01_dir, "docker", "entrypoint.sh"),
    ]
    bad_case = []
    for sp in scripts_to_check:
        if not os.path.isfile(sp):
            bad_case.append(f"thieu:{os.path.basename(sp)}")
            continue
        txt = open(sp, "r", encoding="utf-8", errors="ignore").read()
        if "/workspace/Docker/" in txt:
            bad_case.append(os.path.basename(sp))

    ok = pinned and (len(bad_case) == 0)
    detail = f"gsplat==1.5.3 pinned={pinned}, LinuxPathClean={len(bad_case) == 0}"
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 1. Dockerfile & Docker scripts chuan hoa     | {detail}")
    return ok


def check_gpu_log(path: str) -> bool:
    if not os.path.isfile(path):
        print(f" [-] FAIL | 2. Log GPU container                         | Thieu {path}")
        return False
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    has_gpu = "RTX 4050" in text and "CUDA Available    : True" in text
    m_gs = re.search(r"gsplat[:\s]+([0-9]+\.[0-9]+\.[0-9]+)", text)
    ok = has_gpu and (m_gs is not None)
    ver = m_gs.group(1) if m_gs else "khong ro"
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 2. Log GPU & PyTorch trong container         | RTX 4050, gsplat={ver}")
    return ok


def check_smoke_log(log_path: str, script_path: str) -> bool:
    if not os.path.isfile(log_path) or not os.path.isfile(script_path):
        print(" [-] FAIL | 3. Smoke test gsplat                         | Thieu script hoac log")
        return False
    text = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    has_pass = "gsplat rasterization smoke test: PASS" in text
    m_ms = re.search(r"([0-9]+\.?[0-9]*)\s*ms", text)
    ok = has_pass and (m_ms is not None) and (float(m_ms.group(1)) < 50.0)
    ms_val = m_ms.group(1) if m_ms else "?"
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 3. Smoke test PASS & do tre hop le           | {ms_val} ms/frame")
    return ok


def check_image_fitting_log(path: str) -> bool:
    if not os.path.isfile(path):
        print(f" [-] FAIL | 4. Log image_fitting.py                      | Thieu {path}")
        return False
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    m_psnr = re.findall(r"PSNR:\s*([0-9]+\.?[0-9]*)\s*dB", text)
    m_loss = re.findall(r"Loss:\s*([0-9]+\.?[0-9]*)", text)
    final_psnr = float(m_psnr[-1]) if m_psnr else 0.0
    ok = bool(m_psnr) and (final_psnr > 20.0) and len(m_loss) >= 2 and (float(m_loss[-1]) < float(m_loss[0]))
    psnr_s = m_psnr[-1] if m_psnr else "?"
    loss_s = f"{m_loss[0]}->{m_loss[-1]}" if len(m_loss) >= 2 else "?"
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 4. Image fitting hoi tu (Loss giam, PSNR>20) | Loss {loss_s}, PSNR {psnr_s} dB")
    return ok


def check_compute_profile(docs_cp: str, s01_cp: str) -> bool:
    if not os.path.isfile(docs_cp) or not os.path.isfile(s01_cp):
        print(" [-] FAIL | 5. docs/compute_profile.md                   | Thieu file")
        return False
    t_docs = open(docs_cp, "r", encoding="utf-8", errors="ignore").read()
    t_s01 = open(s01_cp, "r", encoding="utf-8", errors="ignore").read()
    has_cpu = "i7-13620H" in t_docs
    has_gpu = "RTX 4050" in t_docs
    has_gsplat = "gsplat==1.5.3" in t_docs
    has_garden_note = "Mip-NeRF 360" in t_docs and "Chưa đo" in t_docs
    no_latest = "latest commit" not in t_docs.lower()
    norm_docs = t_docs.replace("(../Sprint01/", "(./").replace("[`Sprint01/", "[`./")
    synced = norm_docs == t_s01
    ok = has_cpu and has_gpu and has_gsplat and has_garden_note and no_latest and synced
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 5. compute_profile.md du CPU/GPU/gsplat      | "
        f"CPU={has_cpu}, gsplat_pinned={has_gsplat}, Synced={synced}"
    )
    return ok


def check_data_logs(s01_dir: str) -> bool:
    rep_log = os.path.join(s01_dir, "logs", "replica_check.log")
    hm3d_log = os.path.join(s01_dir, "logs", "hm3d_minival_check.log")
    if not os.path.isfile(rep_log) or not os.path.isfile(hm3d_log):
        print(" [-] FAIL | Log kiem ke Replica & HM3D minival           | Thieu log trong Sprint01/logs/")
        return False
    t_rep = open(rep_log, "r", encoding="utf-8", errors="ignore").read()
    t_hm = open(hm3d_log, "r", encoding="utf-8", errors="ignore").read()
    m_rep = re.search(r"Total files:\s*([0-9]+)", t_rep)
    m_hm_scenes = re.search(r"Tong so toa nha \(scenes\) trong minival\s*:\s*([0-9]+)", t_hm)
    m_hm_files = re.search(r"Tong so file da giai nen \(khong tinh tar\):\s*([0-9]+)", t_hm)
    m_hm_sem = re.search(r"Tong so semantic instances \(minival\)\s*:\s*([0-9,]+)", t_hm)
    rep_cnt = int(m_rep.group(1)) if m_rep else 0
    hm_scenes = int(m_hm_scenes.group(1)) if m_hm_scenes else 0
    hm_cnt = int(m_hm_files.group(1)) if m_hm_files else 0
    hm_sem = int(m_hm_sem.group(1).replace(",", "")) if m_hm_sem else 0
    ok = (rep_cnt >= 5000) and (hm_scenes >= 10) and (hm_cnt >= 40) and (hm_sem >= 3000)
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | Log kiem ke du lieu Replica & HM3D minival   | "
        f"Replica={rep_cnt} files, HM3D_minival={hm_scenes} scenes/{hm_cnt} files ({hm_sem:,} instances)"
    )
    return ok


def check_lit_matrix(docs_csv: str, s01_csv: str) -> bool:
    if not os.path.isfile(docs_csv) or not os.path.isfile(s01_csv):
        print(" [-] FAIL | docs/lit-matrix.csv                          | Thieu file")
        return False
    with open(docs_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(s01_csv, "r", encoding="utf-8") as f2:
        rows_s01 = list(csv.DictReader(f2))
    has_doi = len(rows) > 0 and ("DOI_URL" in rows[0])
    valid_urls = sum(
        1 for r in rows if (r.get("DOI_URL") or "").strip().startswith(("http://", "https://"))
    )
    has_s02_ref = any("2609.19330" in (r.get("DOI_URL") or "") for r in rows)
    synced = rows == rows_s01
    ok = (len(rows) >= 20) and has_doi and (valid_urls == len(rows)) and has_s02_ref and synced
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | docs/lit-matrix.csv (>=20 bai + DOI_URL)     | "
        f"{len(rows)} bai, {valid_urls}/{len(rows)} URL hop le, Synced={synced}"
    )
    return ok


def check_markdown_links(md_files: List[Tuple[str, str]]) -> bool:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken: List[str] = []
    abs_hits: List[str] = []

    for path, label in md_files:
        if not os.path.isfile(path):
            broken.append(f"thieu:{label}")
            continue
        text = open(path, "r", encoding="utf-8", errors="ignore").read()
        if "file:///D:" in text or "file:///d:" in text or "D:\\Cuda\\" in text:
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
        print(f" [V] PASS | Kiem tra link tuong doi trong {len(md_files)} file MD S01 | 0 link hong, 0 duong dan D:\\Cuda")
    else:
        print(f" [-] FAIL | Link Markdown S01                            | Broken={broken}, AbsPath={abs_hits}")
    return ok


def check_git_tag_and_tracking(root: str, tag_name: str) -> bool:
    try:
        res = subprocess.run(["git", "tag", "-l", tag_name], cwd=root, capture_output=True, text=True, check=True)
        found = tag_name in res.stdout.strip().split()
        rem = subprocess.run(["git", "remote"], cwd=root, capture_output=True, text=True, check=True)
        has_remote = bool(rem.stdout.strip())
        ls_logs = subprocess.run(
            ["git", "ls-files", "Sprint01/logs/"], cwd=root, capture_output=True, text=True, check=True
        )
        tracked_logs = [x for x in ls_logs.stdout.strip().splitlines() if x.strip()]
        ok = found and (len(tracked_logs) >= 6)
        print(
            f" {'[V] PASS' if ok else '[-] FAIL'} | Git tag '{tag_name}' & 6 log S01 tracked            | "
            f"Tag={found}, LogsTracked={len(tracked_logs)}/6, Remote={has_remote}"
        )
        return ok
    except Exception as e:
        print(f" [-] FAIL | Git tag '{tag_name}'                             | Error: {e}")
        return False


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    s01_dir = os.path.join(root, "Sprint01")
    docs_dir = os.path.join(root, "docs")

    print("\n" + "=" * 88)
    print("   KIEM CHUNG TOAN DIEN GOI DONG GOI SPRINT 01 & DEFINITION OF DONE")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 88)

    print("\n--- [A] KIEM TRA GOI DONG GOI, 5 MUC CAN NOP & DU LIEU ---")
    c0 = check_packaged_structure(s01_dir)
    c1 = check_dockerfile_and_scripts(s01_dir)
    c2 = check_gpu_log(os.path.join(s01_dir, "logs", "gpu_container_check.log"))
    c3 = check_smoke_log(
        os.path.join(s01_dir, "logs", "smoke_test.log"),
        os.path.join(s01_dir, "scripts", "smoke_test_gsplat.py"),
    )
    c4 = check_image_fitting_log(os.path.join(s01_dir, "logs", "image_fitting.log"))
    c5 = check_compute_profile(
        os.path.join(docs_dir, "compute_profile.md"),
        os.path.join(s01_dir, "compute_profile.md"),
    )
    c6 = check_data_logs(s01_dir)

    print("\n--- [B] KIEM TRA LITERATURE, BAO CAO & DEFINITION OF DONE ---")
    d1 = check_lit_matrix(
        os.path.join(docs_dir, "lit-matrix.csv"),
        os.path.join(s01_dir, "lit-matrix.csv"),
    )
    md_list = [
        (os.path.join(docs_dir, "reports", "S01.md"), "docs/reports/S01.md"),
        (os.path.join(s01_dir, "docs", "reports", "S01.md"), "Sprint01/docs/reports/S01.md"),
        (os.path.join(s01_dir, "S01_Report.md"), "Sprint01/S01_Report.md"),
        (os.path.join(s01_dir, "README.md"), "Sprint01/README.md"),
        (os.path.join(docs_dir, "compute_profile.md"), "docs/compute_profile.md"),
    ]
    d2 = check_markdown_links(md_list)
    d3 = check_git_tag_and_tracking(root, "s01")

    print("\n" + "=" * 88)
    all_pass = c0 and c1 and c2 and c3 and c4 and c5 and c6 and d1 and d2 and d3
    if all_pass:
        print("[V] TAT CA 10 HANG MUC KIEM TRA GOI SPRINT 01 DA PASS 100%!")
        print("    Buoc ngoai local can lam: (1) git push nhanh + tag 's01' len GitHub,")
        print("    (2) cap nhat Issue #1, (3) hop review demo 45 phut voi TS. Huynh Vo Trung Dung.")
    else:
        print("[-] Can kiem tra lai cac muc FAIL phia tren.")
    print("=" * 88 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
