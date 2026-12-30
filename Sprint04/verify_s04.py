# -*- coding: utf-8 -*-
"""
verify_s04.py
Script kiểm chứng tự động các Tasks và Output kiểm chứng (Definition of Done) của Sprint 04:
1. 5 module Task (B1, B3, B4 Pilot P3 audit / fallback B5, B5, Segmenter 2D) & không còn bản trùng S04.md ở gốc repo
2. Bảng baseline >= 2 scene x 50 episode tại results/S04/baselines.parquet (đủ B1, B3, B5; thêm B4 nếu external khả dụng)
3. Nhật ký thực nghiệm Sprint04/baseline_log.md (đã điền số đo thật, không còn _TBD_)
4. Bảng ánh xạ đầy đủ 101->6 lớp (Sprint04/logs/replica_v1_101_to_6_mapping.csv) & log Pilot P3
5. Báo cáo duy nhất docs/reports/S04.md (0 link hỏng, 0 đường dẫn cứng ổ đĩa)
6. Kịch bản demo review 45 phút Sprint04/demo_s04.bat
7. Unit Tests Sprint04/tests/test_baselines.py (8/8 PASS)
(Lưu ý: không kiểm tra git tag s04 vì tag do Cố vấn tạo sau buổi review 45 phút.)
"""

import os
import re
import sys
import subprocess
from typing import List, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S04_DIR = os.path.join(ROOT_DIR, "Sprint04")
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
RESULTS_S04_DIR = os.path.join(ROOT_DIR, "results", "S04")

REQUIRED_PARQUET_COLS = {
    "baseline_id",
    "scene_name",
    "episode_id",
    "success",
    "spl",
    "violation_rate_pct",
    "min_clearance_m",
    "path_length_m",
}


def check_file(path: str, desc: str) -> bool:
    ok = os.path.isfile(path) and os.path.getsize(path) > 0
    size = os.path.getsize(path) if ok else 0
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | {desc:<46} | {path} ({size:,} bytes)")
    return ok


def check_parquet(path: str) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        print(f" [-] FAIL | DoD 1: results/S04/baselines.parquet           | Chua ton tai file: {path}")
        return False
    try:
        import pandas as pd
        df = pd.read_parquet(path)
    except Exception:
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(path)
            df = table.to_pandas()
        except Exception as e:
            print(f" [-] FAIL | DoD 1: Doc baselines.parquet                   | Can cai pandas/pyarrow ({e})")
            return False

    cols = set(df.columns)
    missing = REQUIRED_PARQUET_COLS - cols
    if missing:
        print(f" [-] FAIL | DoD 1: Thieu cot trong baselines.parquet     | Thieu: {sorted(missing)}")
        return False

    counts = df.groupby(["baseline_id", "scene_name"])["episode_id"].nunique()
    baselines = sorted(df["baseline_id"].unique().tolist())
    scenes = sorted(df["scene_name"].unique().tolist())
    ok_scenes = len(scenes) >= 2
    ok_eps = (counts >= 50).all() and len(counts) > 0
    ok_baselines = {"B1", "B3", "B5"}.issubset(set(baselines))
    ok = ok_scenes and ok_eps and ok_baselines
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 1: Bang baseline >= 2 scene x 50 eps       | "
        f"Baselines={baselines}, Scenes={scenes}, Rows={len(df)}, MinEps={int(counts.min()) if len(counts) else 0}"
    )
    return ok


def check_g2_parquet(path: str) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        print(f" [-] FAIL | DoD 1b: results/S04/g2_baselines.parquet       | Chua ton tai file: {path}")
        return False
    import pandas as pd
    df = pd.read_parquet(path)
    req_g2 = REQUIRED_PARQUET_COLS | {"ssv_rate_pct", "ssv_weighted", "ssv_fragile_pct", "shortest_path_m"}
    missing = req_g2 - set(df.columns)
    if missing:
        print(f" [-] FAIL | DoD 1b: Thieu cot trong g2_baselines.parquet | Thieu: {sorted(missing)}")
        return False
    counts = df.groupby(["baseline_id", "scene_name"])["episode_id"].nunique()
    baselines = sorted(df["baseline_id"].unique().tolist())
    scenes = sorted(df["scene_name"].unique().tolist())
    succ = df[df["success"] == True]
    short_bug = int((succ["path_length_m"] < succ["shortest_path_m"] - 1e-4).sum()) if len(succ) > 0 else 0
    ok = (
        len(scenes) >= 2
        and (counts >= 50).all()
        and {"B1_CBF", "B3_CBF", "B5_LocalCBF"}.issubset(set(baselines))
        and short_bug == 0
    )
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 1b: Bang G2 g2_baselines.parquet (SSV+CBF) | "
        f"Baselines={baselines}, Rows={len(df)}, Path<Geod={short_bug}"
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
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 3: docs/reports/S04.md & link tuong doi    | "
        f"Broken={len(broken)}, AbsPath={len(abs_hits)}"
    )
    if broken:
        print(f"    Broken links: {broken}")
    if abs_hits:
        print(f"    Hardcoded paths: {abs_hits}")
    return ok


def check_baseline_log(path: str) -> bool:
    if not os.path.isfile(path):
        print(f" [-] FAIL | DoD 2: Sprint04/baseline_log.md                | Khong tim thay file")
        return False
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    tbd_count = text.count("_TBD_")
    ok = tbd_count == 0 and len(text.strip()) > 300
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | DoD 2: baseline_log.md da cap nhat so do       | "
        f"Con {tbd_count} muc _TBD_"
    )
    return ok


def check_git_tag(tag_name: str) -> bool:
    try:
        res = subprocess.run(["git", "tag", "-l", tag_name], cwd=ROOT_DIR, capture_output=True, text=True, check=True)
        found = tag_name in res.stdout.strip().split()
        print(f" {'[V] PASS' if found else '[-] FAIL'} | DoD 5: Git tag '{tag_name}' da tao                   | Tag: {tag_name}")
        return found
    except Exception as e:
        print(f" [-] FAIL | DoD 5: Git tag '{tag_name}'                          | Error: {e}")
        return False


def main() -> int:
    print("\n" + "=" * 86)
    print("   KIEM CHUNG DINH NGHIA HOAN THANH (DEFINITION OF DONE) - SPRINT S04")
    print("   MUC TIEU: BASELINE B1, B3, B4, B5 & CHON SEGMENTER 2D")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 86)

    print("\n--- [A] KIEM TRA MA NGUON, TASKS & SINGLE SOURCE OF TRUTH ---")
    t1 = check_file(os.path.join(S04_DIR, "src", "baseline_b1_occupancy_astar.py"), "Task 1 (B1): A* tren occupancy")
    t2 = check_file(os.path.join(S04_DIR, "src", "baseline_b3_semantic_astar.py"), "Task 2 (B3): A* luoi ngu nghia nhan cung")
    t3 = check_file(os.path.join(S04_DIR, "src", "baseline_b5_geometric_cbf.py"), "Task 3 (B5): CBF hinh hoc tren 3DGS")
    t4 = check_file(os.path.join(S04_DIR, "src", "baseline_b4_splatnav.py"), "Task 4 (B4): Pilot P3 audit (fallback B5)")
    t5 = check_file(os.path.join(S04_DIR, "src", "benchmark_segmenter_2d.py"), "Task 5: Chon & benchmark segmenter 2D")
    dup_root = os.path.exists(os.path.join(ROOT_DIR, "S04.md"))
    t6 = not dup_root
    print(f" {'[V] PASS' if t6 else '[-] FAIL'} | Single Source of Truth (khong trung S04.md)    | RootDuplicate={dup_root}")

    print("\n--- [B] KIEM TRA OUTPUT KIEM CHUNG (DEFINITION OF DONE) ---")
    dod1 = check_parquet(os.path.join(RESULTS_S04_DIR, "baselines.parquet"))
    dod1b = check_g2_parquet(os.path.join(RESULTS_S04_DIR, "g2_baselines.parquet"))
    dod2 = check_baseline_log(os.path.join(S04_DIR, "baseline_log.md"))
    dod3 = check_markdown_links([
        (os.path.join(DOCS_DIR, "reports", "S04.md"), "docs/reports/S04.md"),
        (os.path.join(DOCS_DIR, "taxonomy_criteria.md"), "docs/taxonomy_criteria.md"),
        (os.path.join(S04_DIR, "baseline_log.md"), "Sprint04/baseline_log.md"),
        (os.path.join(S04_DIR, "README.md"), "Sprint04/README.md"),
    ])
    dod4 = check_file(os.path.join(S04_DIR, "demo_s04.bat"), "DoD 4: demo_s04.bat (Review 45 phut)")
    dod4b = check_file(
        os.path.join(S04_DIR, "logs", "replica_v1_101_to_6_mapping.csv"),
        "DoD 4b: Bang anh xa 101->6 lop Replica v1.0",
    )
    dod4c = check_file(
        os.path.join(S04_DIR, "logs", "pilot_p3_splatnav_attempt.json"),
        "DoD 4c: Log thu nghiem Pilot P3 (Splat-Nav)",
    )
    dod4d = check_file(
        os.path.join(S04_DIR, "logs", "b1_b3_collision_analysis.json"),
        "DoD 4d: Phan tich va cham B1/B3 (room0/office0)",
    )

    test_res = subprocess.run(
        [sys.executable, os.path.join(S04_DIR, "tests", "test_baselines.py")],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    m_ran = re.search(r"Ran\s+(\d+)\s+tests", test_res.stderr + test_res.stdout)
    n_tests = int(m_ran.group(1)) if m_ran else 0
    dod5 = (test_res.returncode == 0) and (n_tests >= 9)
    print(f" {'[V] PASS' if dod5 else '[-] FAIL'} | DoD 5: Unit Tests (9/9 tests)                  | {n_tests}/{n_tests} tests PASS")
    if not dod5:
        print((test_res.stderr or test_res.stdout)[-500:])

    print("\n" + "=" * 86)
    all_pass = t1 and t2 and t3 and t4 and t5 and t6 and dod1 and dod1b and dod2 and dod3 and dod4 and dod4b and dod4c and dod4d and dod5
    if all_pass:
        print("[V] TAT CA 5 TASKS VA CAC HANG MUC KIEM CHUNG SPRINT S04 PASS 100%!")
        print("    (Git tag 's04' se do Co van tao sau buoi review 45 phut.)")
    else:
        print("[-] Mot so muc cua Sprint S04 chua hoan thanh (xem chi tiet phia tren).")
    print("=" * 86 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
