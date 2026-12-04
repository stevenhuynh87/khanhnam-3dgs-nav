# Sprint 03: Data Pipeline, Simulator & Evaluator

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> **Quy ước 1 bản duy nhất (Single Source of Truth):**
> - Báo cáo S03: [`../docs/reports/S03.md`](../docs/reports/S03.md)
> - Taxonomy 6 lớp điều hướng: [`../docs/taxonomy.yaml`](../docs/taxonomy.yaml)

---

## 1. Cấu trúc thư mục `Sprint03/`

```text
Sprint03/
├── README.md
├── demo_s03.bat                        # Script chạy demo review 45 phút
├── verify_s03.py                       # Kiểm chứng toàn diện S03 (0 bản trùng, taxonomy, 8 PLY 62p, 7 unit tests)
├── src/
│   ├── replica_loader.py               # Task 1 & 5: Nạp động 3DGS PLY (62p SH3) & gán nhãn GT
│   ├── unicycle_sim.py                 # Task 2: UnicycleSim 20 Hz, Exact Arc, v in [-0.3, 1.0]
│   ├── collision_gt.py                 # Task 3: CollisionGT trên SDF 2D / Mesh GT
│   ├── build_replica_gt.py             # Plan B: Dựng 2D Occupancy + SDF GT thật từ RGB-D depth Replica
│   ├── generate_episodes.py            # Task 4: Sinh 60 episodes/scene (480 eps) kèm geodesic shortest_path_m
│   ├── evaluator.py                    # Evaluator chuẩn: SR, SPL (Anderson et al. 2018), CR, SSV
│   ├── train_replica_s03.py            # Task 6: Huấn luyện thật 6 scene Replica còn lại (gsplat 1.5.3, 62p SH3)
│   └── hm3d_loader.py                  # Giải mã mesh tam giác thực HM3D-Semantics (.semantic.glb)
├── tests/
│   └── test_sim_and_collision.py       # 7 Unit Tests (Loader, UnicycleSim, CollisionGT, Episodes, HM3D, Evaluator)
├── models/                             # 8 scene Replica .ply thật (62p SH3, 9.34–17.35 MB) + 2 tầng HM3D thực
├── meshes_gt/                          # 8 bản đồ SDF GT thật từ RGB-D depth Replica + 2 SDF GT từ mesh HM3D
├── episodes/                           # 480 episodes Replica (8x60) + 100 episodes HM3D + episodes_summary.json
└── logs/                               # train_replica_s03.log, replica_8scenes_metrics.json, *_gt_vs_render.png
```

---

## 2. Chạy kiểm chứng nhanh

```bash
python Sprint03/verify_s03.py
python Sprint03/tests/test_sim_and_collision.py
```
