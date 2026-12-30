# -*- coding: utf-8 -*-
"""
verify_s06.py
Script kiểm chứng tự động toàn bộ Tasks, Deliverables và Gate G3 (Real-time) của Sprint S06:
  1. 4 module cốt lõi: cbf_qp.py, semcal_v0.py, metrics.py, pilot_e6_realtime.py, pilot_e1_nav.py, analyze_b5_failures.py
  2. Deliverable 1: results/S06/e6_pilot.csv (đủ 10k..300k, có T_semantic, T_3DGS, T_planning, T_total P50/P95/P99, G3 <= 50 ms)
  3. Deliverable 2: results/S06/e1_pilot.parquet (đủ B1, B3, B5, PSSF-E với SR/SPL/Viol/SSV)
  4. Deliverable 3: Sprint06/checkpoints/semcal_v0.pt & Sprint06/logs/pilot_p5_semcal_v0.json (ECE SemCal < Voting)
  5. Deliverable 4: paper/conf/outline.md & docs/metrics_ssv.md & docs/reports/S06.md (0 link hỏng, 0 đường dẫn cứng)
  6. Deliverable 5: Sprint06/demo_s06.bat & Unit Tests Sprint06/tests/test_s06_modules.py (6/6 PASS)
"""

import csv
import json
import os
import re
import subprocess
import sys
from typing import List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S06_DIR = os.path.join(ROOT_DIR, "Sprint06")
RES_S06 = os.path.join(ROOT_DIR, "results", "S06")


def check_file(path: str, desc: str) -> bool:
    ok = os.path.isfile(path) and os.path.getsize(path) > 0
    sz = os.path.getsize(path) if ok else 0
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | {desc:<46} | {os.path.relpath(path, ROOT_DIR)} ({sz:,} B)")
    return ok


def check_e6_csv(path: str) -> bool:
    if not os.path.isfile(path):
        print(" [-] FAIL | DoD 1: Bang T_total (e6_pilot.csv)            | Chua ton tai")
        return False
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    req = {"n_local_gaussians", "t_semantic_p50_ms", "t_3dgs_p50_ms", "t_planning_p50_ms", "t_total_p50_ms", "t_total_p95_ms", "t_total_p99_ms", "passes_g3_50ms"}
    missing = req - (set(rows[0].keys()) if rows else set())
    async_rows = [r for r in rows if r.get("pipeline_mode") == "async_keyframe_semcal_v0"]
    max_n = max((int(r["n_local_gaussians"]) for r in async_rows), default=0)
    all_g3_pass = len(async_rows) >= 5 and all(r["passes_g3_50ms"].lower() == "true" for r in async_rows)
    ok = (len(missing) == 0) and (max_n >= 300_000) and all_g3_pass
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 1: Bang T_total E6-pilot (10k..300k)       | Rows={len(rows)}, MaxN={max_n:,}, AsyncG3={all_g3_pass}")
    return ok


def check_p5_ece(log_path: str, ckpt_path: str) -> bool:
    if not (os.path.isfile(log_path) and os.path.isfile(ckpt_path)):
        print(" [-] FAIL | DoD 2: SemCal v0 checkpoint & ECE (Pilot P5)   | Thieu file")
        return False
    with open(log_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    vc = d.get("val_comparison", {})
    ece_hard = vc.get("hard_vote", {}).get("ece", 1.0)
    ece_semcal = vc.get("semcal_v0_mlp_ce", {}).get("ece", 1.0)
    ok = ece_semcal < ece_hard
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 2: ECE SemCal v0 vs hard_vote (Pilot P5)   | ECE {ece_hard:.4f} -> {ece_semcal:.4f}")
    return ok


def check_e1_parquet(path: str) -> bool:
    if not os.path.isfile(path):
        print(" [-] FAIL | DoD 3: E1-pilot (e1_pilot.parquet)             | Chua ton tai")
        return False
    import pandas as pd
    df = pd.read_parquet(path)
    req = {"baseline_id", "scene_name", "success", "spl", "violation_rate_pct", "ssv_rate_pct", "ssv_weighted"}
    missing = req - set(df.columns)
    bids = sorted(df["baseline_id"].unique().tolist())
    ok = (len(missing) == 0) and ("PSSF-E" in bids) and (len(df) >= 100)
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 3: E1-pilot (SR/SPL/SSV)                   | Rows={len(df)}, Methods={bids}")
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
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 4: outline.md, metrics_ssv.md, S06.md      | Broken={len(broken)}, AbsPath={len(abs_hits)}")
    if broken:
        print(f"    Broken links: {broken}")
    return ok


def main() -> int:
    print("\n" + "=" * 92)
    print("   KIEM CHUNG TOAN DIEN SPRINT S06 — CBF-QP, SEMCAL v0, REAL-TIME (GATE G3)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 92)

    print("\n--- [A] KIEM TRA MA NGUON & SINGLE SOURCE OF TRUTH ---")
    c1 = check_file(os.path.join(S06_DIR, "src", "cbf_qp.py"), "Task 1: Bo loc an toan CBF-QP (cbf_qp.py)")
    c2 = check_file(os.path.join(S06_DIR, "src", "semcal_v0.py"), "Task 2: SemCal v0 MLP + CE (semcal_v0.py)")
    c3 = check_file(os.path.join(S06_DIR, "src", "metrics.py"), "Task 3: Metrics SR/SPL/SSV/ECE (metrics.py)")
    c4 = check_file(os.path.join(S06_DIR, "src", "pilot_e6_realtime.py"), "Task 4a: E6-pilot do T_total")
    c5 = check_file(os.path.join(S06_DIR, "src", "pilot_e1_nav.py"), "Task 4b: E1-pilot dieu huong + SSV")
    c6 = check_file(os.path.join(S06_DIR, "src", "analyze_b5_failures.py"), "Phan tich loi B5 (deadlock analysis)")
    dup_root = os.path.exists(os.path.join(ROOT_DIR, "S06.md"))
    c7 = not dup_root
    print(f" {'[V] PASS' if c7 else '[-] FAIL'} | Single Source of Truth (khong trung S06.md)    | RootDuplicate={dup_root}")

    print("\n--- [B] KIEM TRA DELIVERABLES & DEFINITION OF DONE ---")
    d1 = check_e6_csv(os.path.join(RES_S06, "e6_pilot.csv"))
    d2 = check_p5_ece(
        os.path.join(S06_DIR, "logs", "pilot_p5_semcal_v0.json"),
        os.path.join(S06_DIR, "checkpoints", "semcal_v0.pt"),
    )
    d3 = check_e1_parquet(os.path.join(RES_S06, "e1_pilot.parquet"))
    d4 = check_markdown_links([
        (os.path.join(ROOT_DIR, "paper", "conf", "outline.md"), "paper/conf/outline.md"),
        (os.path.join(ROOT_DIR, "docs", "metrics_ssv.md"), "docs/metrics_ssv.md"),
        (os.path.join(ROOT_DIR, "docs", "reports", "S06.md"), "docs/reports/S06.md"),
    ])
    d5 = check_file(os.path.join(S06_DIR, "demo_s06.bat"), "DoD 5: demo_s06.bat (Review 45 phut)")

    test_res = subprocess.run(
        [sys.executable, os.path.join(S06_DIR, "tests", "test_s06_modules.py")],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    m_ran = re.search(r"Ran\s+(\d+)\s+tests", test_res.stderr + test_res.stdout)
    n_tests = int(m_ran.group(1)) if m_ran else 0
    d6 = (test_res.returncode == 0) and (n_tests >= 6)
    print(f" {'[V] PASS' if d6 else '[-] FAIL'} | DoD 6: Unit Tests (CBF wall, SSV, SemCal v0)   | {n_tests}/{n_tests} tests PASS")
    if not d6:
        print((test_res.stderr or test_res.stdout)[-500:])

    print("\n" + "=" * 92)
    all_pass = all([c1, c2, c3, c4, c5, c6, c7, d1, d2, d3, d4, d5, d6])
    if all_pass:
        print("[V] TAT CA HANG MUC SPRINT S06 & GATE G3 REAL-TIME PASS 100%!")
        print("    (Git tag 's06' se do Co van tao sau buoi review 45 phut.)")
    else:
        print("[-] Mot so hang muc Sprint S06 chua hoan thanh (xem chi tiet o tren).")
    print("=" * 92 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
