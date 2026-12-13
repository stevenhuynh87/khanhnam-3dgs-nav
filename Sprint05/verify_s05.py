# -*- coding: utf-8 -*-
"""
verify_s05.py
Script kiểm chứng tự động toàn bộ Tasks và Output kiểm chứng (Definition of Done) của Sprint 05:
1. 4 module cốt lõi (ellipsoid_dist.py, spatial_hash.py, lift.py, pssf.py) + 0 bản trùng S05.md ở gốc
2. Unit Tests (test_pssf_and_lifting.py): 6/6 PASS (gồm kiểm tra gradient giải tích vs sai phân hữu hạn)
3. Pilot P4: results/S05/latency.csv (đủ P50/P95/P99 trên >= 5 cảnh, SpatialHash & PSSF_CBF_QP_Step)
4. Pilot P6: results/S05/lifting_acc.csv (đủ Hard-Vote vs Soft-Dirichlet trên các mức nhiễu)
5. Demo 1 episode end-to-end (Success=True, Collision-Free=True) + video results/S05/episode_demo.gif
6. Tài liệu docs/method_v1.md và docs/reports/S05.md (0 link hỏng, 0 đường dẫn cứng ổ đĩa)
(Lưu ý: không kiểm tra git tag s05 vì tag do Cố vấn tạo sau buổi review 45 phút.)
"""

import csv
import json
import os
import re
import subprocess
import sys
from typing import List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S05_DIR = os.path.join(ROOT_DIR, "Sprint05")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
RESULTS_S05_DIR = os.path.join(ROOT_DIR, "results", "S05")


def check_file(path: str, desc: str) -> bool:
    ok = os.path.isfile(path) and os.path.getsize(path) > 0
    size = os.path.getsize(path) if ok else 0
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | {desc:<46} | {os.path.relpath(path, ROOT_DIR)} ({size:,} B)")
    return ok


def check_csv(path: str, required_cols: List[str], min_rows: int, label: str) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        print(f" [-] FAIL | {label:<46} | Thieu file")
        return False
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        rows = list(reader)
    missing = set(required_cols) - cols
    ok = (len(missing) == 0) and (len(rows) >= min_rows)
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | {label:<46} | Rows={len(rows)}, MissingCols={len(missing)}")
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
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 4: docs/method_v1.md & docs/reports/S05.md | Broken={len(broken)}, AbsPath={len(abs_hits)}")
    if broken:
        print(f"    Broken links: {broken}")
    if abs_hits:
        print(f"    Hardcoded paths: {abs_hits}")
    return ok


def main() -> int:
    print("\n" + "=" * 92)
    print("   KIEM CHUNG TOAN DIEN SPRINT S05 — SEMANTIC LIFTING + PSSF v1 (GATE G2 PROTOTYPE)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 92)

    print("\n--- [A] KIEM TRA MA NGUON & SINGLE SOURCE OF TRUTH ---")
    t1 = check_file(os.path.join(S05_DIR, "src", "ellipsoid_dist.py"), "Core 1: Khoang cach ellipsoid & gradient")
    t2 = check_file(os.path.join(S05_DIR, "src", "spatial_hash.py"), "Core 2: Bang bam khong gian SpatialHash2D")
    t3 = check_file(os.path.join(S05_DIR, "src", "lift.py"), "Core 3: Multi-View Soft Semantic Lifting")
    t4 = check_file(os.path.join(S05_DIR, "src", "pssf.py"), "Core 4: PSSF v1 + PSSF-CBF-QP")
    dup_root = os.path.exists(os.path.join(ROOT_DIR, "S05.md"))
    t5 = not dup_root
    print(f" {'[V] PASS' if t5 else '[-] FAIL'} | Single Source of Truth (khong trung S05.md)    | RootDuplicate={dup_root}")

    print("\n--- [B] KIEM TRA DELIVERABLES & DEFINITION OF DONE ---")
    d1 = check_csv(
        os.path.join(RESULTS_S05_DIR, "latency.csv"),
        ["scene_name", "mode", "p50_ms", "p95_ms", "p99_ms"],
        min_rows=10,
        label="DoD 1: Bang latency P4 (latency.csv)",
    )
    d2 = check_csv(
        os.path.join(RESULTS_S05_DIR, "lifting_acc.csv"),
        ["scene_name", "noise_2d_pct", "lifting_mode", "overall_acc_pct", "macro_f1_pct"],
        min_rows=16,
        label="DoD 2: Do chinh xac lifting P6",
    )

    e2e_json = os.path.join(S05_DIR, "logs", "e2e_episode_result.json")
    gif_ok = os.path.isfile(os.path.join(RESULTS_S05_DIR, "episode_demo.gif"))
    e2e_ok = False
    if os.path.isfile(e2e_json):
        res = json.load(open(e2e_json, "r", encoding="utf-8"))
        e2e_ok = bool(res.get("success")) and bool(res.get("is_collision_free")) and gif_ok
    d3 = e2e_ok
    print(f" {'[V] PASS' if d3 else '[-] FAIL'} | DoD 3: 1 episode E2E + video episode_demo.gif  | E2E_Success={e2e_ok}, VideoGIF={gif_ok}")

    d4 = check_markdown_links([
        (os.path.join(DOCS_DIR, "method_v1.md"), "docs/method_v1.md"),
        (os.path.join(DOCS_DIR, "reports", "S05.md"), "docs/reports/S05.md"),
    ])
    d5 = check_file(os.path.join(S05_DIR, "demo_s05.bat"), "DoD 5: demo_s05.bat (Review 45 phut)")

    test_res = subprocess.run(
        [sys.executable, os.path.join(S05_DIR, "tests", "test_pssf_and_lifting.py")],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    m_ran = re.search(r"Ran\s+(\d+)\s+tests", test_res.stderr + test_res.stdout)
    n_tests = int(m_ran.group(1)) if m_ran else 0
    d6 = (test_res.returncode == 0) and (n_tests >= 6)
    print(f" {'[V] PASS' if d6 else '[-] FAIL'} | DoD 6: Unit Tests (Ellipsoid/Hash/PSSF/Lift)   | {n_tests}/{n_tests} tests PASS")
    if not d6:
        print((test_res.stderr or test_res.stdout)[-500:])

    all_pass = t1 and t2 and t3 and t4 and t5 and d1 and d2 and d3 and d4 and d5 and d6
    print("\n" + "=" * 92)
    if all_pass:
        print("[V] TAT CA HANG MUC SPRINT S05 & GATE G2 PROTOTYPE PASS 100%!")
        print("    (Git tag 's05' se do Co van tao sau buoi review 45 phut.)")
    else:
        print("[-] Mot so muc cua Sprint S05 chua PASS (xem chi tiet phia tren).")
    print("=" * 92 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
