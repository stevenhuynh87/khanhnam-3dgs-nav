# BASELINE EXPERIMENT LOG — SPRINT S04

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Sinh viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Khung thời gian**: Sprint S04 *(Cập nhật trên bộ nhãn 6 lớp thật `Replica-Dataset v1.0`: 13/12/2026)*
- **File kết quả chuẩn**: [`results/S04/baselines.parquet`](../results/S04/baselines.parquet)
- **File tóm tắt JSON**: [`Sprint04/logs/baselines_summary.json`](./logs/baselines_summary.json)

---

## 1. Môi trường & Cấu hình Chung (Shared Benchmark Setup)

- **Phần cứng & Môi trường**: NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM, `sm_89`); benchmark mô phỏng chạy trên Python 3.12 `.venv` (`numpy`, `scipy`, `pandas`, `pyarrow`, `osqp`).
- **Dữ liệu 3DGS & Episodes từ Sprint S03**:
  - **Replica thật (62 thuộc tính SH bậc 3 + nhãn GT 6 lớp `Replica-Dataset v1.0`)**: `room0` (`73,359` GS, 50 eps đầu từ `Sprint03/episodes/room0_episodes.json`) và `office0` (`39,497` GS, 50 eps đầu từ `Sprint03/episodes/office0_episodes.json`). Tất cả episode đều đạt `shortest_path_m >= 2.00 m`; nhãn 6 lớp thật (`0..5`, gồm `1: rug`, `4: curtain_plant`, `5: fragile_electronic`) được nạp từ `Sprint03/meshes_gt/{scene}_semantic_v1_labels.npz` (chiếu trực tiếp từ `Replica-Dataset v1.0` `habitat/mesh_semantic.ply`, độ khớp hệ tọa độ `6.9–9.1 mm`, không cần ICP).
  - **Mở rộng HM3D-Semantics (`00861-GLAQ4DNUx5U`)**: `hm3d_GLAQ4DNUx5U_f0` (5 lớp `0,2,3,4,5`, 50 eps) và `hm3d_GLAQ4DNUx5U_f1` (đủ 6 lớp `0..5`, 50 eps) — lưu ý 2 `.ply` HM3D là mẫu bề mặt mesh thực (18 thuộc tính SH0), không phải 3DGS huấn luyện từ RGB-D.
- **Lát cắt 3DGS (`Sprint04/src/common.py`)**:
  - Tính độ cao tương đối theo mặt phẳng sàn $z_{\text{rel}} = z - (ax + by + c)$ (dùng `gmap.compute_relative_height()`), cắt dải `z_rel in [0.15, 1.30] m`, `opacity > 0.20`, bán kính hình chiếu hiệu dụng $\text{clip}(\sqrt{s_x s_y}, 0.005, 0.05)\text{ m}$ (tránh các hạt anisotropic mảnh trải dọc tường trên 3DGS thật phồng thành khối vuông chặn phòng), lọc nhiễu floater đơn lẻ (`min_count = 2` trên lưới `0.05 m`).
- **Robot Unicycle (`Sprint03/src/unicycle_sim.py`)**: `robot_radius = 0.25 m`, `dt = 0.05 s` (20 Hz), `v in [-0.3, 1.0] m/s`, `omega in [-2.0, 2.0] rad/s`, `max_steps = 400`, `goal_tolerance = 0.25 m`.
- **Collision Ground-Truth (`Sprint03/src/collision_gt.py`)**: Đánh giá trên lưới Euclidean SDF 2D (`0.05 m`) tại `Sprint03/meshes_gt/{scene}_gt.json` & `{scene}_sdf.npz`; chỉ số `SPL` tính theo đường đi ngắn nhất geodesic `shortest_path_m` (*Anderson et al., 2018*).

---

## 2. Bảng Kết Quả Tổng Hợp — Replica 3DGS Thật (2 Scenes × 50 Episodes = 400 Lượt Chạy)

Số liệu trích trực tiếp từ [`results/S04/baselines.parquet`](../results/S04/baselines.parquet) và [`Sprint04/logs/baselines_summary.json`](./logs/baselines_summary.json):

| Baseline ID | Phương pháp | Scene | Episodes | SR (%) ↑ | Goal Reached (%) | Collision-Free (%) ↑ | SPL ↑ | Violation Rate (%) ↓ | Min Clearance (m) ↑ | Avg Path (m) | Latency P50 / P99 (ms) ↓ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B1** | `Occupancy-AStar` | `room0` | 50 | 40.0 | 98.0 | 42.0 | 0.3841 | 11.14 | +0.0102 | 3.7357 | 0.006 / 2.803 |
| **B3** | `HardSemantic-AStar` | `room0` | 50 | **44.0** | 98.0 | 46.0 | **0.4238** | 9.49 | +0.0193 | 3.7545 | 0.006 / 3.057 |
| **B4** | `B4-PlanB-3DGS-Corridor` | `room0` | 50 | 26.0 | 26.0 | **100.0** | 0.2558 | **0.00** | +0.1119 | 1.6865 | 2.532 / 7.246 |
| **B5** | `Geom-CBF-QP` | `room0` | 50 | 26.0 | 26.0 | **100.0** | 0.2600 | **0.00** | **+0.1361** | 1.1606 | 2.498 / 4.498 |
| **B1** | `Occupancy-AStar` | `office0` | 50 | 30.0 | 100.0 | 30.0 | 0.3000 | 13.42 | -0.0395 | 2.7530 | 0.006 / 3.564 |
| **B3** | `HardSemantic-AStar` | `office0` | 50 | 32.0 | 100.0 | 32.0 | 0.3200 | 12.49 | -0.0334 | 2.7507 | 0.006 / 4.013 |
| **B4** | `B4-PlanB-3DGS-Corridor` | `office0` | 50 | **68.0** | 68.0 | **100.0** | **0.6800** | **0.00** | +0.0765 | 2.2169 | 2.284 / 5.133 |
| **B5** | `Geom-CBF-QP` | `office0` | 50 | 16.0 | 16.0 | **100.0** | 0.1600 | **0.00** | **+0.0902** | 1.1323 | 2.488 / 4.243 |

### 2.1. Benchmark Mở Rộng trên Dữ Liệu Thực HM3D-Semantics (`00861-GLAQ4DNUx5U`, 2 Tầng × 50 Episodes)

Nguồn kết quả: [`results/S04/hm3d_baselines.parquet`](../results/S04/hm3d_baselines.parquet) và [`Sprint04/logs/hm3d_baselines_summary.json`](./logs/hm3d_baselines_summary.json):

| Baseline ID | Phương pháp | Tầng HM3D | Episodes | SR (%) ↑ | Goal Reached (%) | Collision-Free (%) ↑ | SPL ↑ | Violation Rate (%) ↓ | Min Clearance (m) ↑ | Avg Path (m) | Latency P50 / P99 (ms) ↓ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B1** | `Occupancy-AStar` | `hm3d_GLAQ4DNUx5U_f0` | 50 | 36.0 | 96.0 | 38.0 | 0.3173 | 6.77 | -0.0493 | 8.6435 | 0.006 / 2.407 |
| **B3** | `HardSemantic-AStar` | `hm3d_GLAQ4DNUx5U_f0` | 50 | **40.0** | 98.0 | 40.0 | **0.3529** | 6.41 | -0.0530 | 8.8094 | 0.006 / 2.063 |
| **B4** | `B4-PlanB-3DGS-Corridor` | `hm3d_GLAQ4DNUx5U_f0` | 50 | 30.0 | 30.0 | **100.0** | 0.2698 | **0.00** | **+0.2187** | 2.0658 | 0.000 / 4.213 |
| **B5** | `Geom-CBF-QP` | `hm3d_GLAQ4DNUx5U_f0` | 50 | 24.0 | 24.0 | **100.0** | 0.2221 | **0.00** | +0.1375 | 2.4858 | 2.924 / 19.991 |
| **B1** | `Occupancy-AStar` | `hm3d_GLAQ4DNUx5U_f1` | 50 | 38.0 | 100.0 | 38.0 | 0.2691 | 5.61 | -0.0487 | 8.9631 | 0.028 / 13.619 |
| **B3** | `HardSemantic-AStar` | `hm3d_GLAQ4DNUx5U_f1` | 50 | **48.0** | 100.0 | 48.0 | **0.3604** | 4.83 | -0.0373 | 8.9632 | 0.006 / 5.279 |
| **B4** | `B4-PlanB-3DGS-Corridor` | `hm3d_GLAQ4DNUx5U_f1` | 50 | 32.0 | 32.0 | **100.0** | 0.2794 | **0.00** | **+0.2305** | 2.2155 | 0.000 / 4.156 |
| **B5** | `Geom-CBF-QP` | `hm3d_GLAQ4DNUx5U_f1` | 50 | 22.0 | 22.0 | **100.0** | 0.1899 | **0.00** | +0.1052 | 2.4842 | 2.567 / 18.149 |

---

## 3. Nhật Ký Chi Tiết Từng Baseline

### 3.1. Baseline B1 — `A* trên occupancy` (`Occupancy-AStar`)
- **Tham số**: `resolution = 0.05 m`, lát cắt $z_{\text{rel}} \in [0.15, 1.30]\text{ m}$, `opacity > 0.20`, `min_count = 2`, nở vật cản `0.25 + 0.05 = 0.30 m`. Không dùng `sem_labels`.
- **Quan sát**: Đạt `98%–100%` `goal_reached` với độ trễ cực thấp (`P50 = 0.006–0.031 ms`). Tuy nhiên, do bám đường rút gọn Line-of-Sight mà không có bộ lọc an toàn động học liên tục (CBF), robot quẹt mép vật cản ở góc hẹp: tỷ lệ vi phạm `11.14%–13.42%` trên Replica và `5.61%–6.77%` trên HM3D, kéo `SR` xuống `30%–40%`.

### 3.2. Baseline B3 — `A* lưới ngữ nghĩa nhãn cứng` (`HardSemantic-AStar`)
- **Tham số**: Dùng `sem_labels` rời rạc (`0: floor`, `1: rug`, `2: wall`, `3: furniture`, `4: curtain_plant`, `5: fragile_electronic`), vùng đệm chi phí `soft_halo = 1.5` (class 4) và `fragile_halo = 4.0` (class 5).
- **Quan sát**:
  - Trên **Replica (`room0`, `office0`) với nhãn GT 6 lớp thật `Replica-Dataset v1.0`**: B3 **vượt nhất quán B1 trên cả 2 scene** nhờ loại bỏ vật cản giả trên thảm (`1: rug` đi được) và né vùng đệm quanh `4: curtain_plant` & `5: fragile_electronic`: `room0` tăng `SR 40.0% -> 44.0%`, `SPL 0.3841 -> 0.4238`, giảm `Viol 11.14% -> 9.49%`; `office0` tăng `SR 30.0% -> 32.0%`, `SPL 0.3000 -> 0.3200`, giảm `Viol 13.42% -> 12.49%`.
  - Trên **HM3D-Semantics** (có nhãn ngữ nghĩa thật 5–6 lớp): B3 tiếp tục cải thiện rõ rệt so với B1 ở cả hai tầng (`f0`: `SR 36.0% -> 40.0%`, `SPL 0.3173 -> 0.3529`, `Viol 6.77% -> 6.41%`; `f1`: `SR 38.0% -> 48.0%`, `SPL 0.2691 -> 0.3604`, `Viol 5.61% -> 4.83%`). Tuy vậy, thiếu CBF ở cấp điều khiển vẫn để sót `4.83%–12.49%` vi phạm.

### 3.3. Baseline B5 — `CBF hình học` (`Geom-CBF-QP`)
- **Tham số**: $\gamma = 1.5$, $l_{\text{offset}} = 0.05\text{ m}$, Top-$K = 16$ Gaussian gần nhất (`cKDTree`), `safety_margin = 0.01 m`, hộp điều khiển $v \in [-0.3, 1.0]\text{ m/s}$, solver `OSQP`.
- **Quan sát**: Bảo đảm tuyệt đối **0.00% Violation Rate** (`100%` không va chạm, `Min Clearance` luôn dương `+0.090 m` đến `+0.138 m`) trên cả 4 scene Replica & HM3D. Hạn chế: do áp dụng rào cản hình học đồng nhất quanh mọi hạt Gaussian, robot hay bị dừng bảo toàn trước lối hẹp (`SR = 16%–26%`, `P50 = 2.48–14.93 ms` khi OSQP phải kích hoạt liên tục).

### 3.4. Baseline B4 — Pilot P3: `Splat-Nav` và Plan B
- **Trạng thái Pilot P3**:
  - Đã áp dụng nhánh **Plan B (`plan_b_self_3dgs`)**: `B4-PlanB-3DGS-Corridor` (hành lang ellipsoid hai tầng lề `r + 0.08 = 0.33 m` / dự phòng phòng hẹp `r + 0.04 = 0.29 m` + làm mượt Chaikin + CBF hình học cục bộ $\gamma = 1.8$), ghi rõ trong cột `planner_status`.
  - **Lý do kỹ thuật**: Môi trường `.venv` Windows hiện dùng PyTorch CPU (không có CUDA runtime ngoài Docker) và chưa biên dịch repo ngoài `Splat-Nav` / `SAFER-Splat` trong `Sprint04/external/`. Theo đúng quy tắc rủi ro Issue #4 (*Splat-Nav lỗi → SAFER-Splat → tự cài baseline 3DGS và ghi rõ*), nhóm sử dụng `B4-PlanB-3DGS-Corridor` làm baseline 3DGS tự cài.
  - **Quan sát**: Duy trì **0.00% Violation Rate** trên cả 4 scene; đạt **SR cao nhất trên `office0` (`68.0%`, SPL `0.6800`, P50 `2.284 ms`)**, `26.0%` trên `room0` và `30%–32%` trên HM3D.

---

## 4. Khảo sát & Benchmark Thật Segmenter 2D (Task 5)

Báo cáo đo thực tế trên ảnh RGB thật `data/Replica/room0/color/0.jpg` (`512×512`) lưu tại [`Sprint04/logs/segmenter_2d_benchmark.json`](./logs/segmenter_2d_benchmark.json) kèm ảnh phân đoạn 6 lớp trực quan tại [`Sprint04/logs/room0_segformer_b2_pred.png`](./logs/room0_segformer_b2_pred.png).

| Ứng viên Mô hình | Checkpoint HuggingFace | Tham số | Xuất Logits từng pixel | Độ trễ đo thật (CPU `.venv`) | FPS (CPU) | Ghi chú chọn cho S05–S09 |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| **SegFormer-B2** *(Được chọn)* | `nvidia/segformer-b2-finetuned-ade-512-512` | 27.46M | Có (`[1, 150, 128, 128]`) | **629.98 ms** | **1.59** | Tách sắc nét vật dễ vỡ (`lamp`, `vase`, `painting`: `3.7%` pixel), xuất dense logits cho SemCal/PSSF |
| **SegFormer-B0** *(Đối chứng nhẹ)* | `nvidia/segformer-b0-finetuned-ade-512-512` | 3.75M | Có (`[1, 150, 128, 128]`) | **211.38 ms** | **4.73** | Nhanh hơn 3×, dùng làm đối chứng tốc độ/chất lượng cho thí nghiệm E4 ở S09 |
| **Mask2Former-Swin-Small** | `facebook/mask2former-swin-small-ade-semantic` | 69.0M | Có | Chưa tải (nặng 2.5× B2) | — | Dự phòng nếu cần biên vật nhỏ sắc nét hơn |

- **Đối chiếu định lượng Lifting 3D trên nhãn GT 6 lớp thật `Replica-Dataset v1.0` (`room0`, 12 khung RGB-D thật, phủ `92.75%` số Gaussian, [`Sprint04/logs/room0_segformer_b2_lifted_summary.json`](./logs/room0_segformer_b2_lifted_summary.json))**:
  - **SegFormer-B2**: `mIoU = 40.05%` (`+3.82%` so với B0), nổi bật ở lớp `3 (furniture): 70.44%` IoU (`+14.01%`) và đặc biệt lớp rủi ro cao **`5 (fragile_electronic): 91.45%` IoU** (`+23.34%` so với B0).
  - **SegFormer-B0**: `mIoU = 36.23%`, `3 (furniture): 56.43%`, `5 (fragile_electronic): 68.11%` (nhanh hơn 4.2×: `2.10 s` vs `8.92 s` cho 12 khung CPU).
  - Cả hai mô hình zero-shot ADE20K đều có `IoU(1: rug) = 0.0%` do lệch domain → khẳng định sự cần thiết của **SemCal (C2)** ở S06–S07.
- **Kết luận Task 5**: Chốt **SegFormer-B2** (`nvidia/segformer-b2-finetuned-ade-512-512`) làm Segmenter 2D chính cho Sprint S05 (`lift.py`) và S09 (`E4`); giữ **SegFormer-B0** làm đối chứng tốc độ cho thí nghiệm E4.
