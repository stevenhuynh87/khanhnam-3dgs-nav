# -*- coding: utf-8 -*-
r"""
verify_s02.py
Script kiểm chứng toàn diện cho gói Sprint02/ & Hồ sơ Gate G1
(đối chiếu trực tiếp theo nhận xét của TS. Huỳnh Võ Trung Dũng):
- Kiểm tra lit-matrix.csv có >= 30 bài (32 bài), 100% có URL http/https hợp lệ (không còn TBD),
  xác minh SemSafe-3DGS (arXiv:2609.19330), đồng bộ tuyệt đối giữa docs/, Sprint01/, Sprint02/
- Kiểm tra nội dung positioning_memo.md (C1 PSSF, C2 SemCal, xác minh SemSafe-3DGS) & RQ_v1.md (RQ1..RQ5)
- Đọc trực tiếp log & JSON huấn luyện thật Pilot P2 (train_replica_pilot.log, pilot_p2_metrics.json)
  và header nhị phân của 4 file .ply thật (room0, room0_half, office0, office0_half)
- Phân giải từng đường dẫn tương đối [text](path) trong toàn bộ file Markdown của S02 (0 link hỏng, 0 đường dẫn cứng)
"""

import csv
import json
import os
import re
import subprocess
import sys
from typing import List, Tuple


def parse_ply_header(ply_path: str) -> Tuple[bool, int, int]:
    if not os.path.isfile(ply_path):
        return False, 0, 0
    is_bin = False
    n_verts = 0
    n_props = 0
    with open(ply_path, "rb") as f:
        for _ in range(40):
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line == "format binary_little_endian 1.0":
                is_bin = True
            elif line.startswith("element vertex "):
                n_verts = int(line.split()[2])
            elif line.startswith("property float "):
                n_props += 1
            elif line == "end_header":
                break
    return is_bin, n_verts, n_props


def check_lit_matrix_sync(docs_csv: str, s01_csv: str, s02_csv: str) -> bool:
    for p in (docs_csv, s01_csv, s02_csv):
        if not os.path.isfile(p):
            print(f" [-] FAIL | 1. Literature Matrix (>=30 bai)              | Thieu {p}")
            return False
    rows_docs = list(csv.DictReader(open(docs_csv, "r", encoding="utf-8")))
    rows_s01 = list(csv.DictReader(open(s01_csv, "r", encoding="utf-8")))
    rows_s02 = list(csv.DictReader(open(s02_csv, "r", encoding="utf-8")))
    valid_urls = sum(
        1 for r in rows_docs if (r.get("DOI_URL") or "").strip().startswith(("http://", "https://"))
    )
    has_semsafe = any("2609.19330" in (r.get("DOI_URL") or "") for r in rows_docs)
    synced = (rows_docs == rows_s01) and (rows_docs == rows_s02)
    ok = (len(rows_docs) >= 30) and (valid_urls == len(rows_docs)) and has_semsafe and synced
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 1. lit-matrix.csv (>=30 bai, 100% DOI_URL)   | "
        f"{len(rows_docs)} bai, {valid_urls}/{len(rows_docs)} URL hop le, Synced(S01/S02/docs)={synced}"
    )
    return ok


def check_memo_and_rq(docs_dir: str, s02_dir: str) -> bool:
    d_memo = os.path.join(docs_dir, "positioning_memo.md")
    s_memo = os.path.join(s02_dir, "positioning_memo.md")
    d_rq = os.path.join(docs_dir, "RQ_v1.md")
    s_rq = os.path.join(s02_dir, "RQ_v1.md")
    for p in (d_memo, s_memo, d_rq, s_rq):
        if not os.path.isfile(p):
            print(f" [-] FAIL | 2. positioning_memo.md & RQ_v1.md            | Thieu {p}")
            return False
    tm_d = open(d_memo, "r", encoding="utf-8").read()
    tm_s = open(s_memo, "r", encoding="utf-8").read()
    tr_d = open(d_rq, "r", encoding="utf-8").read()
    tr_s = open(s_rq, "r", encoding="utf-8").read()
    has_gap = ("PSSF" in tm_d) and ("SemCal" in tm_d) and ("Lehigh University" in tm_d)
    has_rqs = all(f"RQ{i}" in tr_d for i in range(1, 6))
    synced = (tm_d == tm_s) and (tr_d == tr_s)
    ok = has_gap and has_rqs and synced
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 2. positioning_memo.md & RQ_v1.md (RQ1-RQ5)  | "
        f"Gap+SemSafeVerified={has_gap}, RQs=5/5, Synced={synced}"
    )
    return ok


def check_real_pilot_p2(s02_dir: str) -> bool:
    metrics_path = os.path.join(s02_dir, "logs", "pilot_p2_metrics.json")
    log_path = os.path.join(s02_dir, "logs", "train_replica_pilot.log")
    if not os.path.isfile(metrics_path) or not os.path.isfile(log_path):
        print(" [-] FAIL | 3. Pilot P2 (train that Replica trong Docker)| Thieu log hoac pilot_p2_metrics.json")
        return False

    data = json.load(open(metrics_path, "r", encoding="utf-8"))
    runs = data.get("runs", [])
    if len(runs) < 4:
        print(f" [-] FAIL | 3. Pilot P2 (4 cau hinh half/full)           | Chi co {len(runs)}/4 luot chay")
        return False

    ply_ok = True
    for r in runs:
        ply_p = os.path.join(s02_dir, r["ply_rel_path"])
        is_bin, n_v, n_p = parse_ply_header(ply_p)
        if not (is_bin and n_v == r["final_gaussians"] and n_p == 17):
            ply_ok = False

    room0_full = next((r for r in runs if r["scene"] == "room0" and r["resolution_label"] == "full-res"), None)
    office0_full = next((r for r in runs if r["scene"] == "office0" and r["resolution_label"] == "full-res"), None)
    psnr_ok = (
        room0_full is not None
        and office0_full is not None
        and room0_full["test_psnr_db"] >= 25.0
        and office0_full["test_psnr_db"] >= 18.0
    )
    ok = ply_ok and psnr_ok and (data.get("gsplat_version") == "1.5.3")
    r_psnr = room0_full["test_psnr_db"] if room0_full else 0.0
    o_psnr = office0_full["test_psnr_db"] if office0_full else 0.0
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 3. Pilot P2 train that (gsplat==1.5.3, 4 ply)| "
        f"room0={r_psnr:.2f} dB, office0={o_psnr:.2f} dB, PLY_Valid={ply_ok}"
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
        print(f" [V] PASS | 4. Kiem tra link tuong doi trong {len(md_files)} file MD S02 | 0 link hong, 0 duong dan cung")
    else:
        print(f" [-] FAIL | 4. Link Markdown S02                         | Broken={broken}, AbsPath={abs_hits}")
    return ok


def check_git_tag(root: str, tag_name: str) -> bool:
    try:
        res = subprocess.run(["git", "tag", "-l", tag_name], cwd=root, capture_output=True, text=True, check=True)
        found = tag_name in res.stdout.strip().split()
        print(f" {'[V] PASS' if found else '[-] FAIL'} | 5. Git tag local '{tag_name}'                       | Tag={found}")
        return found
    except Exception as e:
        print(f" [-] FAIL | 5. Git tag '{tag_name}'                             | Error: {e}")
        return False


def main() -> int:
    s02_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(s02_dir, ".."))
    s01_dir = os.path.join(root, "Sprint01")
    docs_dir = os.path.join(root, "docs")

    print("\n" + "=" * 88)
    print("   KIEM CHUNG TOAN DIEN GOI SPRINT 02 & HO SO GATE G1 (PILOT P2 HUAN LUYEN THAT)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 88 + "\n")

    c1 = check_lit_matrix_sync(
        os.path.join(docs_dir, "lit-matrix.csv"),
        os.path.join(s01_dir, "lit-matrix.csv"),
        os.path.join(s02_dir, "lit-matrix.csv"),
    )
    c2 = check_memo_and_rq(docs_dir, s02_dir)
    c3 = check_real_pilot_p2(s02_dir)
    md_list = [
        (os.path.join(docs_dir, "reports", "S02.md"), "docs/reports/S02.md"),
        (os.path.join(docs_dir, "positioning_memo.md"), "docs/positioning_memo.md"),
        (os.path.join(docs_dir, "RQ_v1.md"), "docs/RQ_v1.md"),
        (os.path.join(s02_dir, "S02_Report_Gate_G1.md"), "Sprint02/S02_Report_Gate_G1.md"),
        (os.path.join(s02_dir, "README.md"), "Sprint02/README.md"),
        (os.path.join(s02_dir, "positioning_memo.md"), "Sprint02/positioning_memo.md"),
        (os.path.join(s02_dir, "RQ_v1.md"), "Sprint02/RQ_v1.md"),
    ]
    c4 = check_markdown_links(md_list)
    c5 = check_git_tag(root, "s02")

    print("\n" + "=" * 88)
    all_pass = c1 and c2 and c3 and c4 and c5
    if all_pass:
        print("[V] TAT CA 5 HANG MUC KIEM TRA SPRINT 02 & PILOT P2 DA PASS 100%!")
        print("    Buoc ngoai local: upload Sprint01 + Sprint02 + docs len GitHub, tao tag s01/s02,")
        print("    va hop review demo 45 phut voi TS. Huynh Vo Trung Dung.")
    else:
        print("[-] Can kiem tra lai cac muc FAIL phia tren.")
    print("=" * 88 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
