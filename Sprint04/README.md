# SPRINT S04: BASELINE B1, B3, B4, B5 & CHỌN SEGMENTER 2D

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Sinh viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> **Quy ước 1 bản duy nhất (Single Source of Truth):**
> - Báo cáo S04: [`../docs/reports/S04.md`](../docs/reports/S04.md)
> - Nhật ký thực nghiệm: [`./baseline_log.md`](./baseline_log.md)
> - Bảng kết quả chuẩn G2: [`../results/S04/g2_baselines.parquet`](../results/S04/g2_baselines.parquet) (cấu hình chung + SSV) & gốc S04: [`../results/S04/baselines.parquet`](../results/S04/baselines.parquet)

---

## 1. Mục tiêu & Checklist Sprint S04 (Issue #4)

### 1.1. 5 Nhiệm vụ (Tasks)
- [x] **Task 1 — `A* trên occupancy` (B1)**: [`src/baseline_b1_occupancy_astar.py`](./src/baseline_b1_occupancy_astar.py) — lưới `0.05 m`, lát cắt $z_{\text{rel}} \in [0.15, 1.30]\text{ m}$, không dùng nhãn ngữ nghĩa.
- [x] **Task 2 — `A* lưới ngữ nghĩa nhãn cứng` (B3)**: [`src/baseline_b3_semantic_astar.py`](./src/baseline_b3_semantic_astar.py) — dùng `sem_labels` rời rạc (`0..5`) + vùng đệm chi phí lớp `4, 5`.
- [x] **Task 3 — `CBF hình học` (B5)**: [`src/baseline_b5_geometric_cbf.py`](./src/baseline_b5_geometric_cbf.py) — Geometric CBF-QP trên 3DGS (`cKDTree` Top-16, `OSQP`, $v \in [-0.3, 1.0]\text{ m/s}$).
- [x] **Task 4 — `Splat-Nav / SAFER-Splat (Pilot P3)` (B4 → Fallback B5)**: [`src/baseline_b4_splatnav.py`](./src/baseline_b4_splatnav.py) — kiểm tra môi trường Windows `.venv` ([`logs/pilot_p3_splatnav_attempt.json`](./logs/pilot_p3_splatnav_attempt.json)) & thử clone/cài trong Docker Linux CUDA ([`logs/pilot_p3_docker_attempt.log`](./logs/pilot_p3_docker_attempt.log)); giữ phương án dùng **B5 (`Geom-CBF-QP`)** làm baseline 3DGS cho Gate G2 và không đặt tên B4 cho planner mới.
- [x] **Task 5 — `Chọn segmenter 2D`**: [`src/benchmark_segmenter_2d.py`](./src/benchmark_segmenter_2d.py) — đo thực tế trên **CPU** (`torch 2.14.1+cpu`): **SegFormer-B2** (`27.46M`, `753.19 ms / 1.33 FPS`) và **SegFormer-B0** (`3.75M`, `172.03 ms / 5.81 FPS`) trên ảnh thật `Replica/room0`, chọn tạm **SegFormer-B2** (trên 12 khung `room0`, xem lại khi có thêm cảnh).

### 1.2. Output kiểm chứng (Definition of Done)
- [x] **Bảng baseline 2 scene × 50 episode**: [`../results/S04/g2_baselines.parquet`](../results/S04/g2_baselines.parquet) (300 dòng G2 cấu hình chung: `B1_CBF, B3_CBF, B5_LocalCBF` × `room0, office0` × 50 eps, kèm SSV theo `docs/taxonomy.yaml`), [`../results/S04/baselines.parquet`](../results/S04/baselines.parquet) (300 dòng S04 gốc) + mở rộng HM3D [`../results/S04/hm3d_baselines.parquet`](../results/S04/hm3d_baselines.parquet).
- [x] **`baseline_log.md`**: [`./baseline_log.md`](./baseline_log.md) đã cập nhật đầy đủ số đo thật (không còn mục trống).
- [x] **Bảng ánh xạ exact-match 101→6 lớp**: [`./logs/replica_v1_101_to_6_mapping.csv`](./logs/replica_v1_101_to_6_mapping.csv) (`unmapped = 0`).
- [x] **Report `docs/reports/S04.md` (1–2 trang)**: [`../docs/reports/S04.md`](../docs/reports/S04.md) (1 bản duy nhất, 0 link hỏng).
- [x] **Buổi review 45 phút với cố vấn (17/12/2026)**: **ĐẠT** (chạy trực tiếp [`./demo_s04.bat`](./demo_s04.bat)).
- [x] **Git tag `s04`**: Đã gắn tại commit `066315f`.

---

## 2. Cấu trúc thư mục `Sprint04/`

```text
Sprint04/
├── README.md                              # Tổng quan & checklist Sprint S04
├── baseline_log.md                        # Nhật ký thực nghiệm B1/B3/B4/B5 & Segmenter 2D
├── demo_s04.bat                           # Script chạy demo review 45 phút
├── verify_s04.py                          # Kiểm chứng tự động 5 Tasks + DoD + 9 Unit Tests
├── configs/
│   └── s04_benchmark.json                 # Cấu hình chuẩn benchmark S04
├── external/                              # Nơi đặt repo Splat-Nav / SAFER-Splat (nếu dùng)
├── logs/                                  # g2_refinements_analysis.json, baselines_summary.json, b1_b3_collision_analysis.json, b1_b3_tracker_ablation.json, replica_v1_101_to_6_mapping.csv, pilot_p3_splatnav_attempt.json, segmenter_2d_benchmark.json, room0_segformer_b2_lifted_summary.json
├── src/                                   # common.py, baseline_b1/b3/b4/b5, run_baselines.py, analyze_g2_refinements.py, analyze_b1_b3_collisions.py, analyze_b1_b3_tracker_ablation.py, benchmark_segmenter_2d.py, align_and_label_replica_v1.py
└── tests/
    └── test_baselines.py                  # 9 Unit Tests (SPL, B1, B3, B4 fallback B5, B5, HM3D, Replica v1.0 6-class, Exact 101->6 & Geodesic, Empty-Room Geodesic)
```

---

## 3. Chạy kiểm chứng nhanh

```bash
python Sprint04/verify_s04.py
python Sprint04/tests/test_baselines.py
```
