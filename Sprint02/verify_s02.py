# -*- coding: utf-8 -*-
r"""
verify_s02.py
Script kiểm chứng toàn diện cho Sprint 02 & Gate G1 (Single Source of Truth tại docs/):
- Kiểm tra không còn bản trùng lặp tài liệu giữa docs/, Sprint01/, Sprint02/ và không còn .ply synthetic trùng tên
- Kiểm tra docs/lit-matrix.csv (>=30 bài, 100% URL http/https hợp lệ, xác minh SemSafe-3DGS 2609.19330)
- Kiểm tra docs/positioning_memo.md (Search Log, PSSF Field, không khẳng định quá mức) & docs/RQ_v1.md (SSV, target giả định)
- Đọc trực tiếp log & JSON huấn luyện chuẩn Pilot P2 (7k half / 30k full, SH=3 + DefaultStrategy densification)
  và xác minh header nhị phân của cả 4 file .ply thật trong Sprint02/models/
- Quét toàn bộ đường dẫn tương đối [text](path) trong tất cả file Markdown S02 (0 link hỏng, 0 đường dẫn cứng)
"""

import csv
import json
import os
import re
import sys
from typing import List, Tuple


def parse_ply_header(ply_path: str) -> Tuple[bool, int, int]:
    if not os.path.isfile(ply_path):
        return False, 0, 0
    is_bin = False
    n_verts = 0
    n_props = 0
    with open(ply_path, "rb") as f:
        for _ in range(100):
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


def check_no_duplicates_and_no_synthetic_ply(root: str) -> bool:
    forbidden = [
        "Sprint02/room0.ply",
        "Sprint02/office0.ply",
        "Sprint02/models/test.ply",
        "Sprint02/generate_pilot_models.py",
        "Sprint02/lit-matrix.csv",
        "Sprint02/lit-matrix.md",
        "Sprint02/positioning_memo.md",
        "Sprint02/RQ_v1.md",
        "Sprint02/S02_Report_Gate_G1.md",
        "docs/S02/S02.md",
    ]
    hits = [rel for rel in forbidden if os.path.exists(os.path.join(root, rel))]
    ok = len(hits) == 0
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 1. Sach ban trung & khong con .ply synthetic | Violations={len(hits)}")
    if hits:
        print(f"    Found: {hits}")
    return ok


def check_lit_matrix(docs_dir: str) -> bool:
    csv_p = os.path.join(docs_dir, "lit-matrix.csv")
    if not os.path.isfile(csv_p):
        print(" [-] FAIL | 2. docs/lit-matrix.csv (>=30 bai)            | Thieu file")
        return False
    rows = list(csv.DictReader(open(csv_p, "r", encoding="utf-8")))
    valid_urls = sum(1 for r in rows if (r.get("DOI_URL") or "").strip().startswith(("http://", "https://")))
    has_semsafe = any("2609.19330" in (r.get("DOI_URL") or "") for r in rows)
    ok = (len(rows) >= 30) and (valid_urls == len(rows)) and has_semsafe
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 2. docs/lit-matrix.csv (>=30 bai, 100% URL)  | "
        f"{len(rows)} bai, {valid_urls}/{len(rows)} URL hop le, SemSafe={has_semsafe}"
    )
    return ok


def check_memo_and_rq(docs_dir: str) -> bool:
    memo_p = os.path.join(docs_dir, "positioning_memo.md")
    rq_p = os.path.join(docs_dir, "RQ_v1.md")
    if not os.path.isfile(memo_p) or not os.path.isfile(rq_p):
        print(" [-] FAIL | 3. positioning_memo.md & RQ_v1.md            | Thieu file")
        return False
    tm = open(memo_p, "r", encoding="utf-8").read()
    tr = open(rq_p, "r", encoding="utf-8").read()
    memo_ok = (
        ("Probabilistic Semantic Safety Field" in tm)
        and ("Search Log" in tm)
        and ("công trình đầu tiên" not in tm.lower())
        and ("khắc phục triệt để" not in tm.lower())
    )
    rq_ok = (
        all(f"RQ{i}" in tr for i in range(1, 6))
        and ("target giả định" in tr.lower())
        and ("SSV" in tr)
        and ("cá nhân" in tr.lower())
    )
    ok = memo_ok and rq_ok
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 3. positioning_memo.md & RQ_v1.md chuan hoa  | "
        f"MemoOK={memo_ok}, RQ_OK={rq_ok}"
    )
    return ok


def check_standard_pilot_p2(s02_dir: str) -> bool:
    metrics_path = os.path.join(s02_dir, "logs", "pilot_p2_metrics.json")
    log_path = os.path.join(s02_dir, "logs", "train_replica_pilot.log")
    if not os.path.isfile(metrics_path) or not os.path.isfile(log_path):
        print(" [-] FAIL | 4. Pilot P2 chuan (7k half / 30k full)       | Thieu log hoac JSON")
        return False

    data = json.load(open(metrics_path, "r", encoding="utf-8"))
    runs = data.get("runs", [])
    if len(runs) != 4:
        print(f" [-] FAIL | 4. Pilot P2 chuan (4 cau hinh)               | Chi co {len(runs)}/4 luot")
        return False

    root_dir = os.path.abspath(os.path.join(s02_dir, ".."))
    all_runs_ok = True
    details = []
    for r in runs:
        ply_name = os.path.basename(r["ply_rel_path"])
        canonical_p = os.path.join(root_dir, "models", ply_name)
        ply_p = canonical_p if os.path.isfile(canonical_p) else os.path.join(s02_dir, r["ply_rel_path"])
        is_bin, n_v, n_p = parse_ply_header(ply_p)
        expected_steps = 7000 if r["resolution_label"] == "half-res" else 30000
        densified = r["final_gaussians"] > r["init_gaussians"]
        run_ok = (
            is_bin
            and (n_v == r["final_gaussians"])
            and (n_p == 62)
            and (r["steps"] == expected_steps)
            and (r.get("sh_degree") == 3)
            and densified
            and (r["test_psnr_db"] >= 30.0)
        )
        all_runs_ok = all_runs_ok and run_ok
        details.append(f"{r['scene']}({r['resolution_label'][:4]}):{r['test_psnr_db']:.2f}dB/{r['final_gaussians']:,}/{n_p}p")

    ctrl_path = os.path.join(s02_dir, "logs", "pilot_p2_default_control.json")
    ctrl_ok = os.path.isfile(ctrl_path)
    ok = all_runs_ok and ctrl_ok and (data.get("gsplat_version") == "1.5.3")
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 4. Pilot P2 (SH3 62p PLY + default control)  | " + " | ".join(details) + f" | Ctrl={ctrl_ok}")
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
        print(f" [V] PASS | 5. Link tuong doi trong {len(md_files)} file MD S02         | 0 link hong, 0 duong dan cung")
    else:
        print(f" [-] FAIL | 5. Link Markdown S02                         | Broken={broken}, AbsPath={abs_hits}")
    return ok


def main() -> int:
    s02_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(s02_dir, ".."))
    docs_dir = os.path.join(root, "docs")

    print("\n" + "=" * 92)
    print("   KIEM CHUNG TOAN DIEN SPRINT 02 & GATE G1 (3DGS CHUAN 7k/30k + SINGLE DOCS/)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 92 + "\n")

    c1 = check_no_duplicates_and_no_synthetic_ply(root)
    c2 = check_lit_matrix(docs_dir)
    c3 = check_memo_and_rq(docs_dir)
    c4 = check_standard_pilot_p2(s02_dir)
    c5 = check_markdown_links([
        (os.path.join(docs_dir, "reports", "S02.md"), "docs/reports/S02.md"),
        (os.path.join(docs_dir, "positioning_memo.md"), "docs/positioning_memo.md"),
        (os.path.join(docs_dir, "RQ_v1.md"), "docs/RQ_v1.md"),
        (os.path.join(s02_dir, "README.md"), "Sprint02/README.md"),
    ])

    all_pass = c1 and c2 and c3 and c4 and c5
    print("\n" + "=" * 92)
    print("[V] TAT CA 5 HANG MUC SPRINT 02 PASS 100%!" if all_pass else "[-] Co muc chua PASS.")
    print("=" * 92 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
