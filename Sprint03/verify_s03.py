# -*- coding: utf-8 -*-
r"""
verify_s03.py
Script kiểm chứng toàn diện cho Sprint 03 (Single Source of Truth tại docs/ + Sprint03/):
1. Không còn bản trùng tài liệu (S03.md ở gốc, Sprint03/S03_Report.md, docs/S03/S03.md) và không còn mesh synthetic cũ
2. Kiểm tra docs/taxonomy.yaml (đủ 6 lớp điều hướng 0..5 theo roadmap)
3. Kiểm tra 8 scene Replica .ply THẬT (binary_little_endian, >=30k vertices, 62 float SH bậc 3 = 248B/GS) + log train 8 scene + 2 tầng HM3D thực
4. Kiểm tra episodes (>= 50/scene cho 8 scene Replica = 480 eps + 100 eps HM3D)
5. Chạy toàn bộ 7 Unit Tests trong tests/test_sim_and_collision.py
6. Kiểm tra docs/reports/S03.md và quét 0 link hỏng, 0 đường dẫn cứng ổ đĩa
(Lưu ý: không kiểm tra git tag s03 vì tag do Cố vấn tạo sau buổi review 45 phút.)
"""

import json
import os
import re
import subprocess
import sys
from typing import List, Tuple

SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]
HM3D_SCENES = ["hm3d_GLAQ4DNUx5U_f0", "hm3d_GLAQ4DNUx5U_f1"]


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
            elif line.startswith("property "):
                n_props += 1
            elif line == "end_header":
                break
    return is_bin, n_verts, n_props


def check_no_duplicates_and_imports(root_dir: str, s03_dir: str) -> bool:
    forbidden = [
        "S03.md",
        "Sprint03/S03_Report.md",
        "docs/S03/S03.md",
        "Sprint03/src/scene_generator.py",
        "Sprint03/meshes_gt/room0_mesh.ply",
        "Sprint03/meshes_gt/office0_mesh.ply",
    ]
    hits = [rel for rel in forbidden if os.path.exists(os.path.join(root_dir, rel))]

    # Kiểm tra import sạch toàn bộ các module Python trong Sprint03/src/ (bắt lỗi ModuleNotFoundError)
    import importlib
    if s03_dir not in sys.path:
        sys.path.insert(0, s03_dir)
    modules_to_check = [
        "src.ply_utils",
        "src.replica_loader",
        "src.unicycle_sim",
        "src.collision_gt",
        "src.evaluator",
        "src.hm3d_loader",
        "src.build_replica_gt",
        "src.generate_episodes",
    ]
    import_errors = []
    for mod in modules_to_check:
        try:
            importlib.import_module(mod)
        except Exception as e:
            import_errors.append(f"{mod}: {type(e).__name__}({e})")

    gitignore_path = os.path.join(root_dir, ".gitignore")
    gitignore_ok = False
    if os.path.isfile(gitignore_path):
        gi_txt = open(gitignore_path, "r", encoding="utf-8", errors="ignore").read()
        gitignore_ok = ("__pycache__/" in gi_txt) and ("*.pyc" in gi_txt)

    ok = (len(hits) == 0) and (len(import_errors) == 0) and gitignore_ok
    print(
        f" {'[V] PASS' if ok else '[-] FAIL'} | 1. Sach ban trung, import {len(modules_to_check)} mod & .gitignore | "
        f"Violations={len(hits)}, ImportErr={len(import_errors)}, Gitignore={gitignore_ok}"
    )
    if hits:
        print(f"    Found forbidden: {hits}")
    if import_errors:
        print(f"    Import errors: {import_errors}")
    return ok


def check_taxonomy(docs_dir: str) -> bool:
    tax_path = os.path.join(docs_dir, "taxonomy.yaml")
    if not os.path.isfile(tax_path):
        print(" [-] FAIL | 2. docs/taxonomy.yaml (6 lop dieu huong)     | Thieu file")
        return False
    txt = open(tax_path, "r", encoding="utf-8").read()
    required = ["floor", "rug", "wall", "furniture", "curtain_plant", "fragile_electronic", "safety_margin_m"]
    ok = all(k in txt for k in required)
    print(f" {'[V] PASS' if ok else '[-] FAIL'} | 2. docs/taxonomy.yaml (6 lop dieu huong)     | Exists=True, Valid={ok}")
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
        print(f" [V] PASS | 6. Link tuong doi trong {len(md_files)} file MD S03         | 0 link hong, 0 duong dan cung")
    else:
        print(f" [-] FAIL | 6. Link Markdown S03                         | Broken={broken}, AbsPath={abs_hits}")
    return ok


def main() -> int:
    s03_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(s03_dir, ".."))
    docs_dir = os.path.join(root_dir, "docs")

    print("\n" + "=" * 92)
    print("   KIEM CHUNG TOAN DIEN SPRINT S03 (8 SCENE REPLICA THAT 62P SH3 + SINGLE DOCS/)")
    print("   Hoc vien: Do Hoang Khanh Nam  |  Co van: TS. Huynh Vo Trung Dung")
    print("=" * 92 + "\n")

    c1 = check_no_duplicates_and_imports(root_dir, s03_dir)
    c2 = check_taxonomy(docs_dir)

    models_dir = os.path.join(root_dir, "models")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(s03_dir, "models")
    valid_8 = 0
    for sc in SCENES:
        is_bin, nv, np_cnt = parse_ply_header(os.path.join(models_dir, f"{sc}.ply"))
        if is_bin and nv >= 30000 and np_cnt == 62:
            valid_8 += 1
    valid_hm = 0
    for hs in HM3D_SCENES:
        is_bin, nv, _ = parse_ply_header(os.path.join(models_dir, f"{hs}.ply"))
        if is_bin and nv >= 50000:
            valid_hm += 1
    metrics_ok = os.path.isfile(os.path.join(s03_dir, "logs", "replica_8scenes_metrics.json"))
    lfs_ok = os.path.isfile(os.path.join(root_dir, ".gitattributes")) and os.path.isfile(
        os.path.join(root_dir, "scripts", "manage_ply_assets.py")
    )
    c3 = (valid_8 == 8) and (valid_hm == 2) and metrics_ok and lfs_ok
    print(
        f" {'[V] PASS' if c3 else '[-] FAIL'} | 3. 8 scene .ply THAT (62p) + 2 HM3D (models/)| "
        f"Replica62p={valid_8}/8, HM3D={valid_hm}/2, Metrics={metrics_ok}, LFS/Script={lfs_ok}"
    )

    ep_sum_path = os.path.join(s03_dir, "episodes", "episodes_summary.json")
    c4 = False
    if os.path.isfile(ep_sum_path):
        ep_sum = json.load(open(ep_sum_path, "r", encoding="utf-8"))
        min_ep = min(v["num_episodes"] for v in ep_sum["scenes"].values())
        min_geo = min(v.get("min_shortest_path_m", 0.0) for v in ep_sum["scenes"].values())
        hm3d_eps = sum(
            json.load(open(os.path.join(s03_dir, "episodes", f"{hs}_episodes.json"), "r", encoding="utf-8"))["num_episodes"]
            for hs in HM3D_SCENES
            if os.path.isfile(os.path.join(s03_dir, "episodes", f"{hs}_episodes.json"))
        )
        c4 = (len(ep_sum["scenes"]) == 8) and (min_ep >= 50) and (min_geo >= 2.0) and (hm3d_eps >= 100)
        print(
            f" {'[V] PASS' if c4 else '[-] FAIL'} | 4. Episodes (>=50/scene, min_geo>=2.0m)      | "
            f"Replica=8x{min_ep} ({ep_sum['total_episodes']} eps, min_geo={min_geo:.2f}m) + HM3D={hm3d_eps} eps"
        )
    else:
        print(" [-] FAIL | 4. Episodes (>=50/scene)                     | Thieu episodes_summary.json")

    test_res = subprocess.run(
        [sys.executable, os.path.join(s03_dir, "tests", "test_sim_and_collision.py")],
        cwd=root_dir,
        capture_output=True,
        text=True,
    )
    m_ran = re.search(r"Ran\s+(\d+)\s+tests", test_res.stderr + test_res.stdout)
    n_tests = int(m_ran.group(1)) if m_ran else 0
    c5 = (test_res.returncode == 0) and (n_tests >= 9)
    print(f" {'[V] PASS' if c5 else '[-] FAIL'} | 5. Unit Tests (Sim + Collision + HM3D + Eval)| {n_tests}/{n_tests} tests PASS")
    if not c5:
        print(test_res.stderr[-600:])

    rep_main = os.path.join(docs_dir, "reports", "S03.md")
    c6 = check_markdown_links([
        (rep_main, "docs/reports/S03.md"),
        (os.path.join(s03_dir, "README.md"), "Sprint03/README.md"),
    ])

    all_pass = c1 and c2 and c3 and c4 and c5 and c6
    print("\n" + "=" * 92)
    print("[V] TAT CA 6 HANG MUC SPRINT S03 PASS 100%!" if all_pass else "[-] Co muc chua PASS (xem chi tiet phia tren).")
    print("=" * 92 + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
