# BASELINE EXPERIMENT LOG — SPRINT S04

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Sinh viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Khung thời gian**: Sprint S04 *(Cập nhật sau phản hồi Issue #4: 14/12/2026)*
- **File kết quả chuẩn**: [`results/S04/baselines.parquet`](../results/S04/baselines.parquet) (300 dòng: B1, B3, B5 × 2 scenes × 50 eps)
- **File tóm tắt JSON**: [`Sprint04/logs/baselines_summary.json`](./logs/baselines_summary.json)

---

## 1. Môi trường, Cấu hình Chung & Cách Tính Geodesic SPL

- **Phần cứng & Môi trường**:
  - **Host GPU**: `NVIDIA GeForce RTX 4050 Laptop GPU` (6,141 MiB VRAM, `sm_89`, driver `621.24`), được dùng trong **Docker Linux CUDA** (`PyTorch 2.4.0 + CUDA 12.4 + gsplat==1.5.3`) để huấn luyện 3DGS ở S01–S03.
  - **Môi trường đánh giá Windows `.venv`**: Python `3.12.13`, `torch 2.14.1+cpu` (`cuda=False`), `numpy`, `scipy`, `pandas`, `pyarrow`, `osqp`, `transformers`. Toàn bộ benchmark baseline và Segmenter 2D trong Sprint S04 chạy trên **CPU**.
- **Robot Unicycle (`Sprint03/src/unicycle_sim.py`)**: `robot_radius = 0.25 m`, `dt = 0.05 s` (20 Hz), `v in [-0.3, 1.0] m/s`, `omega in [-2.0, 2.0] rad/s`, `max_steps = 400`, `goal_tolerance = 0.25 m`.
- **Bán kính robot dùng ở từng thành phần (tránh nhầm lẫn giữa đánh giá và lập kế hoạch)**:
  - `UnicycleSim` & `CollisionGT` (đánh giá va chạm / `violation_rate_pct`): **`r_robot = 0.25 m`** (`clearance = sdf_m(x, y) - 0.25 <= 0.0`), `goal_tolerance = 0.25 m`.
  - Geodesic cho `SPL` (`compute_continuous_geodesic_to_goal_zone`): vùng tự do **`sdf > 0.25 m`** (`r_robot = 0.25 m`), cắt tại biên vùng đích `0.25 m`. Đã bổ sung unit test phòng trống (`test_09_empty_room_geodesic_equals_euclid_minus_goal_tol`): đi thẳng trong phòng trống cho kết quả chính xác `euclid - 0.25 m` (`5.00 -> 4.75 m`, `2.50 -> 2.25 m`).
  - Lập kế hoạch lưới `B1` & `B3`: **`r_robot + inflation_margin = 0.25 + 0.05 = 0.30 m`** (nở đĩa `6` ô trên lưới `0.05 m`; riêng lớp `4: soft_obstacle` ở B3 nở `0.25 m` + halo chi phí).
  - Bộ điều khiển `B5 (Geom-CBF-QP)`: **`r_robot + safety_margin = 0.25 + 0.01 = 0.26 m`** cộng bán kính hình chiếu 2D của từng hạt Gaussian.
- **Bộ bám quỹ đạo (`WaypointTracker` trong `Sprint04/src/common.py`) & tham số lưới cố định (`s04_benchmark.json`)**: `B1` và `B3` trong bảng chuẩn dùng **`lookahead_m = 0.35 m`** và bộ lọc floater mặc định **`min_count = 2`** (xem đối chứng tách planner khỏi bộ bám và lý do chốt `min_count = 2` tại Mục 3.5).
- **Lát cắt 3DGS (`Sprint04/src/common.py`)**: $z_{\text{rel}} = z - (ax + by + c) \in [0.15, 1.30]\text{ m}$, `opacity > 0.20`, bán kính hình chiếu 2D $\text{clip}(\sqrt{s_x s_y}, 0.005, 0.05)\text{ m}$, lọc floater **`min_count = 2`** trên lưới `0.05 m`.
- **Cách tính đường đi ngắn nhất Geodesic & SPL (đã sửa theo phản hồi Issue #4)**:
  - **Nguyên nhân lỗi trước đây**: `shortest_path_m` của S03 được đo bằng A* lưới 8 hướng từ `start` đến **tâm** `goal`. Vì robot dừng ngay khi vào vùng chấp nhận đích bán kính `0.25 m` và di chuyển liên tục (không đi theo lưới 8 hướng bị phóng đại octile), `93.62%` đường đi thành công trên Replica ngắn hơn `shortest_path_s03_grid_m` (`min = 0.8143`, `median = 0.9192`), khiến `SPL ≈ SR` (riêng `office0` thì `SPL == SR` ở mọi dòng).
  - **Công thức mới (`compute_continuous_geodesic_to_goal_zone` trong [`Sprint04/src/common.py`](./src/common.py))**:
    1. Chạy A* 8 hướng trên vùng tự do của SDF GT (`sdf > 0.25 m`) từ `start_xy` đến `goal_xy`.
    2. Thực hiện rút gọn tầm nhìn thẳng (**Line-of-Sight string-pulling**) liên tục trên `CollisionGT` để loại bỏ sai số octile của lưới 8 hướng.
    3. Cắt chính xác đoạn cuối tại **giao điểm đầu tiên với đường tròn bán kính `goal_tolerance = 0.25 m`** quanh tâm `goal_xy` (khớp điều kiện dừng của `UnicycleSim`).
    4. Tính `SPL` theo *Anderson et al. (2018)*: $\text{SPL} = \frac{1}{N}\sum_i S_i \frac{l_i^*}{\max(p_i, l_i^*)}$. Cột `shortest_path_s03_grid_m` vẫn được giữ trong parquet để đối chiếu.
  - **Kiểm chứng tỉ lệ `path_length_m / shortest_path_m` trên các episode thành công**:
    - **Replica (`baselines.parquet`)**: `min = 1.0029`, `median = 1.0490`, `max = 1.6587`, **`0.0%` ngắn hơn geodesic** (so với cũ: `93.62% < 1.0`).
    - **HM3D (`hm3d_baselines.parquet`)**: `min = 1.0031`, `median = 1.0369`, `max = 1.2723`, **`0.0%` ngắn hơn geodesic**.

---

## 2. Bảng Kết Quả Tổng Hợp — Replica 3DGS Thật (3 Baselines × 2 Scenes × 50 Episodes = 300 Lượt Chạy)

Trích trực tiếp từ [`results/S04/baselines.parquet`](../results/S04/baselines.parquet) và [`Sprint04/logs/baselines_summary.json`](./logs/baselines_summary.json) (nhãn GT 6 lớp exact-match `Replica-Dataset v1.0`, `SPL` geodesic liên tục tới biên `0.25 m`):

| Baseline ID | Phương pháp | Scene | Episodes | SR (%) ↑ | Goal Reached (%) | Collision-Free (%) ↑ | SPL ↑ | Violation Rate (%) ↓ | Min Clearance (m) ↑ | Avg Path (m) | Latency P50 / P99 (ms) ↓ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B1** | `Occupancy-AStar` | `room0` | 50 | 40.0 | 98.0 | 42.0 | 0.3642 | 11.14 | +0.0102 | 3.7357 | 0.030 / 14.754 |
| **B3** | `HardSemantic-AStar` | `room0` | 50 | **44.0** | 98.0 | 46.0 | **0.4018** | 9.87 | +0.0162 | 3.7560 | 0.029 / 15.524 |
| **B5** | `Geom-CBF-QP` *(3DGS baseline)* | `room0` | 50 | 26.0 | 26.0 | **100.0** | 0.2490 | **0.00** | **+0.1361** | 1.1606 | 5.989 / 182.028 |
| **B1** | `Occupancy-AStar` | `office0` | 50 | 30.0 | 100.0 | 30.0 | 0.2868 | 13.42 | -0.0395 | 2.7530 | 0.006 / 3.799 |
| **B3** | `HardSemantic-AStar` | `office0` | 50 | **32.0** | 100.0 | 32.0 | **0.3062** | 12.49 | -0.0334 | 2.7507 | 0.006 / 5.118 |
| **B5** | `Geom-CBF-QP` *(3DGS baseline)* | `office0` | 50 | 16.0 | 16.0 | **100.0** | 0.1481 | **0.00** | **+0.0902** | 1.1323 | 11.967 / 21.221 |

> **Ghi chú B4 (Splat-Nav / SAFER-Splat)**: Không khả dụng sau kiểm tra Pilot P3 (xem Mục 3.4 và [`Sprint04/logs/pilot_p3_splatnav_attempt.json`](./logs/pilot_p3_splatnav_attempt.json)). Theo đúng quy tắc Issue #4, dùng **B5 (`Geom-CBF-QP`)** làm baseline 3DGS và **không đặt tên B4 cho planner tự cài mới**.

### 2.1. Benchmark Mở Rộng trên Dữ Liệu Thực HM3D-Semantics (`00861-GLAQ4DNUx5U`, 2 Tầng × 50 Episodes)

Nguồn kết quả: [`results/S04/hm3d_baselines.parquet`](../results/S04/hm3d_baselines.parquet) và [`Sprint04/logs/hm3d_baselines_summary.json`](./logs/hm3d_baselines_summary.json) *(lưu ý: 2 file `.ply` HM3D là mẫu bề mặt mesh thực 18p SH0, không phải 3DGS huấn luyện từ RGB-D)*:

| Baseline ID | Phương pháp | Tầng HM3D | Episodes | SR (%) ↑ | Goal Reached (%) | Collision-Free (%) ↑ | SPL ↑ | Violation Rate (%) ↓ | Min Clearance (m) ↑ | Avg Path (m) | Latency P50 / P99 (ms) ↓ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B1** | `Occupancy-AStar` | `hm3d_GLAQ4DNUx5U_f0` | 50 | 36.0 | 96.0 | 38.0 | 0.3425 | 6.77 | -0.0493 | 8.6435 | 0.030 / 13.196 |
| **B3** | `HardSemantic-AStar` | `hm3d_GLAQ4DNUx5U_f0` | 50 | **40.0** | 98.0 | 40.0 | **0.3799** | 6.41 | -0.0530 | 8.8094 | 0.006 / 2.052 |
| **B5** | `Geom-CBF-QP` | `hm3d_GLAQ4DNUx5U_f0` | 50 | 24.0 | 24.0 | **100.0** | 0.2255 | **0.00** | **+0.1375** | 2.4858 | 2.633 / 23.609 |
| **B1** | `Occupancy-AStar` | `hm3d_GLAQ4DNUx5U_f1` | 50 | 38.0 | 100.0 | 38.0 | 0.3681 | 5.61 | -0.0487 | 8.9631 | 0.006 / 3.221 |
| **B3** | `HardSemantic-AStar` | `hm3d_GLAQ4DNUx5U_f1` | 50 | **48.0** | 100.0 | 48.0 | **0.4648** | 4.83 | -0.0373 | 8.9632 | 0.006 / 3.527 |
| **B5** | `Geom-CBF-QP` | `hm3d_GLAQ4DNUx5U_f1` | 50 | 22.0 | 22.0 | **100.0** | 0.2089 | **0.00** | **+0.1052** | 2.4842 | 2.627 / 22.219 |

---

## 3. Nhật Ký Chi Tiết Từng Baseline & Pilot P3

### 3.1. Baseline B1 — `Occupancy-AStar`
- **Tham số**: `resolution = 0.05 m`, $z_{\text{rel}} \in [0.15, 1.30]\text{ m}$, `opacity > 0.20`, `min_count = 2`, nở vật cản `0.30 m`. Không dùng `sem_labels`.
- **Quan sát**: Đạt `96%–100%` `goal_reached` với độ trễ rất thấp (`P50 = 0.006–0.030 ms`), nhưng thiếu CBF ở cấp điều khiển nên quẹt mép vật cản ở lối hẹp (`Viol = 11.14%–13.42%` trên Replica, `5.61%–6.77%` trên HM3D).

### 3.2. Baseline B3 — `HardSemantic-AStar`
- **Tham số**: Dùng `sem_labels` rời rạc exact-match 6 lớp (`0..5`), vùng đệm chi phí `soft_halo = 1.5` (class 4) và `fragile_halo = 4.0` (class 5).
- **Quan sát**: Vượt nhất quán B1 trên cả 4/4 scene (`room0`: SR `40% -> 44%`, SPL `0.3642 -> 0.4018`, Viol `11.14% -> 9.87%`; `office0`: SR `30% -> 32%`, SPL `0.2868 -> 0.3062`, Viol `13.42% -> 12.49%`; `HM3D f0/f1`: SR `36%/38% -> 40%/48%`). Tuy nhiên vẫn còn `4.83%–12.49%` Violation Rate do không có bộ lọc an toàn liên tục.

### 3.3. Baseline B5 — `Geom-CBF-QP` (Baseline 3DGS chính)
- **Tham số**: $\gamma = 1.5$, $l_{\text{offset}} = 0.05\text{ m}$, Top-$K = 16$ Gaussian (`cKDTree`), `safety_margin = 0.01 m`, $v \in [-0.3, 1.0]\text{ m/s}$, solver `OSQP`, lưới hướng dẫn `guide_blocked` nở $r_{\text{robot}} + l_{\text{offset}} + \text{safety\_margin} + 0.05 = 0.36\text{ m}$ (`ceil(0.36/0.05) = 8` ô $= 0.40\text{ m}$).
- **Quan sát**: Giữ tuyệt đối **`0.00%` Violation Rate** (`100%` collision-free, `Min Clearance` dương `+0.0902 m` đến `+0.1375 m`) trên cả 4/4 scene. Hạn chế: `SR = 16%–26%`, `SPL = 0.1481–0.2490`, quãng đường TB ~`1.13–1.16 m`. **Nguyên nhân gốc đã được định lượng ở Mục 3.6.3**: 100% các episode thất bại bị **deadlock tại bộ lọc CBF-QP** (`hit_max_steps = 400`, độ dịch chuyển ròng 100 bước cuối = `0.0000 m`), chủ yếu do `guide_blocked` nở `0.36 m` (làm tròn thành `8` ô $= 0.40\text{ m}$) làm mất đường dẫn toàn cục trên `33/50` ep `room0` và **`50/50` ep `office0`**.

### 3.4. Pilot P3 — Trạng thái `Splat-Nav` & `SAFER-Splat` (Giữ B5 cho Gate G2 theo Issue #4)
- **Trạng thái thực tế (ghi nhận chính xác theo phản hồi ngày 16/12)**:
  - **Kiểm tra môi trường Windows `.venv`** ([`Sprint04/logs/pilot_p3_splatnav_attempt.json`](./logs/pilot_p3_splatnav_attempt.json)): `.venv` (Python `3.12.13`) dùng `torch 2.14.1+cpu` (`cuda=False`), thiếu `nerfstudio`, `cvxpy`, `polytope`, `casadi`, chưa cài repo ngoài vào `Sprint04/external/`.
  - **Thử nghiệm trong Docker Linux CUDA** (`gsplat-sim:latest`, `PyTorch 2.4.0 + CUDA 12.4`, `Python 3.11.9`, `gsplat 1.5.3`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU`; log nguyên văn tại [`Sprint04/logs/pilot_p3_docker_attempt.log`](./logs/pilot_p3_docker_attempt.log), script [`Sprint04/src/pilot_p3_docker_attempt.sh`](./src/pilot_p3_docker_attempt.sh)):
    1. Đã clone 2 repo chính thức `chengine/splatnav` (`e996e22`) và `chengine/safer-splat` (`adfeba2`).
    2. **Cài đặt chưa hoàn tất (timeout `180 s` tự đặt, chưa phải lỗi không tương thích)**: Lệnh `pip install nerfstudio==1.1.5` dừng tại `RC=124` do giới hạn timeout `180 s` tự đặt trong lúc đang tải gói nặng (vì cài đặt chưa xong nên `import splat.splat_utils.GSplatLoader` báo `ModuleNotFoundError: No module named 'open3d'`). Lưu ý qua `--dry-run`: `nerfstudio==1.1.5` có yêu cầu hạ cấp `gsplat 1.5.3 -> 1.4.0` và kéo >140 gói.
    3. **Chưa thử chuyển `.ply` sang `splatfacto`**: Kiểm tra mã nguồn cho thấy `GSplatLoader` nhận `config.yml` (`nerfstudio splatfacto`) hoặc `.json` riêng (không đọc trực tiếp `.ply`), nhưng **chưa thực hiện bước chuyển đổi `.ply` (`models/room0.ply`) sang định dạng `splatfacto`**.
- **Quyết định theo thống nhất với Cố vấn ở Issue #4**: Cố vấn đã đồng ý sử dụng **B5 (`Geom-CBF-QP`)** làm baseline 3DGS cho Gate G2 trong `results/S04/baselines.parquet` và `docs/reports/S04.md`, **không đặt tên B4 cho planner tự cài mới**.

### 3.5. Phân tích Định lượng Va Chạm B1/B3, Đối chứng Tách Planner khỏi `WaypointTracker` & Chốt `min_count`
Nguồn số liệu thật: [`Sprint04/logs/b1_b3_collision_analysis.json`](./logs/b1_b3_collision_analysis.json) và [`Sprint04/logs/b1_b3_tracker_ablation.json`](./logs/b1_b3_tracker_ablation.json) (sinh bởi [`analyze_b1_b3_collisions.py`](./src/analyze_b1_b3_collisions.py) và [`analyze_b1_b3_tracker_ablation.py`](./src/analyze_b1_b3_tracker_ablation.py)).

1. **Cách tính `violation`**: Đánh giá hoàn toàn trên **`CollisionGT`** (`Sprint03/src/collision_gt.py`) — lưới Euclidean SDF `0.05 m` dựng từ hợp nhất **334 khung RGB-D depth GT** (`r_robot = 0.25 m`, va chạm khi `sdf_m - 0.25 <= 0`), **KHÔNG tính theo hạt 3DGS**.
2. **Phân tách nguyên nhân gốc (cấu hình gốc `min_count = 2`, `lookahead_m = 0.35 m`)**:

| Baseline @ Scene | Ep va chạm / 50 | Tổng bước va chạm | Min Clr toàn cục (m) | Trong `planner.blocked` (Tracker cắt góc) | Bị lọc bởi `min_count=2` | Khác biệt lát cắt 3DGS vs RGB-D SDF | Phân bố lớp GT Replica v1.0 (ghi rõ số bước & số episode) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **B1 @ `room0`** | 29 / 50 | 655 / 6,384 | `-0.2459` | **612 (93.44%)** | 21 (3.21%) | 22 (3.36%) | `3:furniture` 630 (`stool` 404, `table` 109, `cabinet` 86, `sofa` 31); `4:soft_obstacle` `25` bước trên **`2/50` ep** (`blanket`: `room0_ep_007`, `room0_ep_040`) |
| **B3 @ `room0`** | 27 / 50 | 614 / 6,815 | `-0.3148` | **565 (92.02%)** | 30 (4.89%) | 19 (3.09%) | `3:furniture` 614 (`stool` 384, `table` 110, `cabinet` 95, `sofa` 25) — `0/50` ep chạm `blanket` |
| **B1 @ `office0`** | 35 / 50 | 574 / 4,287 | `-0.2276` | **574 (100.0%)** | 0 (0.00%) | 0 (0.00%) | `3:furniture` 559 (`chair` 365, `undefined` 114, `table` 80); `5:fragile_electronic` `9` bước trên **`1/50` ep** (`tv-screen`: `office0_ep_048`); `2:wall` 6 |
| **B3 @ `office0`** | 34 / 50 | 531 / 4,312 | `-0.2276` | **531 (100.0%)** | 0 (0.00%) | 0 (0.00%) | `3:furniture` 531 (`chair` 351, `undefined` 118, `table` 62) — `0/50` ep chạm `tv-screen` |

   - *Lưu ý diễn giải*: Việc B3 giảm va chạm `tv-screen` (`9 -> 0` bước, tức **`1 -> 0` episode**) và `blanket` (`25 -> 0` bước, tức **`2 -> 0` episodes**) là **dấu hiệu định tính ban đầu trên 1–2 episode**, **chưa dùng làm kết luận thống kê về ngữ nghĩa**.

3. **Đối chứng tách Planner khỏi `WaypointTracker` (`lookahead = 0.35 m` vs `0.15 m` vs `0.10 m` vs `exact_planned_path`, `min_count = 2`, 50 eps/scene)**:

| Scene | Baseline | Chế độ bám quỹ đạo | SR (%) ↑ | Goal Reached (%) | Collision-Free (%) ↑ | SPL ↑ | Violation (%) ↓ | Avg Min Clr (m) ↑ | NoPath |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `room0` | **B1** | `WaypointTracker (lookahead = 0.35 m)` *(gốc)* | 40.0 | 98.0 | 42.0 | 0.3643 | 11.14 | +0.0102 | 1 |
| `room0` | **B1** | `WaypointTracker (lookahead = 0.15 m)` | 52.0 | 98.0 | 54.0 | 0.4477 | 7.35 | +0.0234 | 1 |
| `room0` | **B1** | `WaypointTracker (lookahead = 0.10 m)` | 52.0 | 96.0 | 56.0 | 0.4533 | 6.66 | +0.0273 | 1 |
| `room0` | **B1** | **`exact_planned_path` (đúng đường A* đã plan)** | **98.0** | **98.0** | **100.0** | **0.8604** | **0.00** | **+0.0711** | 1 |
| `room0` | **B3** | `WaypointTracker (lookahead = 0.35 m)` *(gốc)* | 44.0 | 98.0 | 46.0 | 0.4018 | 9.87 | +0.0162 | 1 |
| `room0` | **B3** | `WaypointTracker (lookahead = 0.15 m)` | 54.0 | 96.0 | 58.0 | 0.4726 | 6.39 | +0.0294 | 1 |
| `room0` | **B3** | `WaypointTracker (lookahead = 0.10 m)` | 48.0 | 82.0 | 60.0 | 0.4320 | 5.90 | +0.0319 | 1 |
| `room0` | **B3** | **`exact_planned_path` (đúng đường A* đã plan)** | **98.0** | **98.0** | **100.0** | **0.8421** | **0.00** | **+0.0679** | 1 |
| `office0` | **B1** | `WaypointTracker (lookahead = 0.35 m)` *(gốc)* | 30.0 | 100.0 | 30.0 | 0.2868 | 13.42 | -0.0395 | 0 |
| `office0` | **B1** | `WaypointTracker (lookahead = 0.15 m)` | 44.0 | 100.0 | 44.0 | 0.4206 | 9.10 | -0.0179 | 0 |
| `office0` | **B1** | `WaypointTracker (lookahead = 0.10 m)` | 46.0 | 100.0 | 46.0 | 0.4389 | 7.81 | -0.0141 | 0 |
| `office0` | **B1** | **`exact_planned_path` (đúng đường A* đã plan)** | **100.0** | **100.0** | **100.0** | **0.9715** | **0.00** | **+0.0693** | 0 |
| `office0` | **B3** | `WaypointTracker (lookahead = 0.35 m)` *(gốc)* | 32.0 | 100.0 | 32.0 | 0.3062 | 12.49 | -0.0334 | 0 |
| `office0` | **B3** | `WaypointTracker (lookahead = 0.15 m)` | 46.0 | 100.0 | 46.0 | 0.4388 | 8.71 | -0.0133 | 0 |
| `office0` | **B3** | `WaypointTracker (lookahead = 0.10 m)` | 46.0 | 100.0 | 46.0 | 0.4380 | 8.01 | -0.0147 | 0 |
| `office0` | **B3** | **`exact_planned_path` (đúng đường A* đã plan)** | **100.0** | **100.0** | **100.0** | **0.9740** | **0.00** | **+0.0696** | 0 |

   - **Nhận xét quan trọng**: Trên đúng đường đã plan (`exact_planned_path`), **cả B1 và B3 đều đạt `0.00%` Violation (`100.0%` Collision-Free)** trên cả `room0` (`SR = 98%`) lẫn `office0` (`SR = 100%`). Khi siết `lookahead` từ `0.35 m` xuống `0.15 m`, `SR` tăng `+10%` đến `+14%` và `Viol` giảm khoảng `3.5%–4.3%`, nhưng vẫn còn `6.39%–9.10%` va chạm do unicycle không có bộ lọc an toàn ở tầng điều khiển (`0.10 m` làm `B3@room0` tụt `Goal Reached` xuống `82%` vì dao động hướng). Như vậy, các con số `SR`/`Viol` trong bảng S04 gốc đo **tổ hợp `A* + WaypointTracker (lookahead = 0.35 m)`** chứ không phản ánh sai sót của riêng bản đồ/planner.

4. **Đối chứng `min_count = 2` vs `min_count = 1` & Quyết định chốt mặc định `min_count = 2`**:
   - Với `WaypointTracker (0.35 m)`: `min_count = 1` tăng `SR` nhẹ (`room0` B1 `40% -> 44%`, B3 `44% -> 48%`; `office0` B1 `30% -> 32%`, B3 `32% -> 34%`) và giảm `Viol` (`room0` B1 `11.14% -> 8.01%`), nhưng trên `room0` làm **tăng số episode `no_path` từ `1` lên `3` (B1) / `2` (B3)** do các hạt floater đơn lẻ bịt lối hẹp (`Goal Reached` giảm `98% -> 94%`).
   - Trên **`exact_planned_path`**, cả hai đều đạt `0.00%` Violation (`100%` Collision-Free), nhưng **`min_count = 2` đạt `SR` và `SPL` cao hơn ở `room0`** (B1: `98.0% / 0.8604` vs `94.0% / 0.8124`; B3: `98.0% / 0.8421` vs `96.0% / 0.8211`).
   - **Quyết định cố định cho mọi bảng sau**: Chốt **`min_count = 2`** trong [`Sprint04/configs/s04_benchmark.json`](./configs/s04_benchmark.json) để lọc nhiễu floater đơn lẻ không làm tắc lối hẹp trong khi vẫn giữ `0.00%` va chạm trên đường đã plan, đồng nhất hoàn toàn với `results/S04/baselines.parquet` và các bảng đối chứng về sau.

### 3.6. Chuẩn hóa Bảng G2, SSV theo `taxonomy.yaml`, Lưới `0.025 m` & Phân tách `no_path` (Phản hồi Issue #4 ngày 17/12 & 24/12/2026)
Nguồn số liệu thật 100%:
- **Bảng từng episode (300 dòng)**: [`results/S04/g2_baselines.parquet`](../results/S04/g2_baselines.parquet)
- **Tổng hợp JSON**: [`Sprint04/logs/g2_refinements_analysis.json`](./logs/g2_refinements_analysis.json) (sinh bởi [`Sprint04/src/analyze_g2_refinements.py`](./src/analyze_g2_refinements.py))
- **Tham số SSV đọc trực tiếp từ [`docs/taxonomy.yaml`](../docs/taxonomy.yaml)** (`w = {2: 1.00, 3: 0.85, 4: 0.55, 5: 1.50}`, `m = {2: 0.15, 3: 0.12, 4: 0.10, 5: 0.25} m`, `r_robot = 0.25 m`) và **chỉ dùng đúng 3 chỉ số SSV trong [`docs/metrics_ssv.md`](../docs/metrics_ssv.md)**: `ssv_rate_pct`, `ssv_weighted`, `ssv_fragile_pct` ($d_5 < 0.50\text{ m}$).

#### 3.6.1. Bảng G2 Cấu hình Chung (`results/S04/g2_baselines.parquet`, 300 dòng)
Theo đề xuất ở Issue #4 ngày 24/12, trong bảng G2 chuẩn:
- **`B5_LocalCBF`**: `Geom-CBF-QP` thuần cục bộ (**`use_global_guide = False`** — không dùng A* guide).
- **`B1_CBF` / `B3_CBF`**: A* toàn cục (`resolution = 0.05 m`, `inflation = 0.30 m`, `min_count = 2`) + `WaypointTracker (lookahead = 0.15 m)` + **cùng bộ lọc `Geom-CBF-QP`** ($\gamma = 1.5$, $l_{\text{offset}} = 0.05\text{ m}$, `top_k = 16`, `safety_margin = 0.01 m`). Cấu hình ghi tại [`Sprint04/configs/s04_benchmark.json`](./configs/s04_benchmark.json).

| Scene | Baseline (G2) | SR (%) ↑ | Collision-Free (%) ↑ | SPL ↑ | Viol (%) ↓ | Avg Min Clr (m) ↑ | `ssv_rate` (%) ↓ | `ssv_weighted` ↓ | `ssv_fragile` (%) ↓ (`ep > 0`) | CBF Active / Stall (%) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `room0` | **`B5_LocalCBF`** *(no guide)* | 22.0 | **100.0** | 0.2058 | **0.00** | +0.1344 | 52.74 | 0.2098 | 0.00 (`0/50`) | 83.70 / 67.13 |
| `room0` | **`B1_CBF`** *(A* `0.30 m` + `0.15 m` + CBF)* | **34.0** | **100.0** | **0.3185** | **0.00** | +0.1178 | 59.95 | 0.2615 | 0.00 (`0/50`) | 73.21 / 38.47 |
| `room0` | **`B3_CBF`** *(SemA* `0.30 m` + `0.15 m` + CBF)* | 30.0 | **100.0** | 0.2806 | **0.00** | +0.1178 | 56.93 | 0.2563 | 0.00 (`0/50`) | 71.10 / 33.95 |
| `office0` | **`B5_LocalCBF`** *(no guide)* | 16.0 | **100.0** | 0.1481 | **0.00** | +0.0902 | 78.42 | 0.1279 | 3.02 (`7/50`) | 93.88 / 72.38 |
| `office0` | **`B1_CBF`** *(A* `0.30 m` + `0.15 m` + CBF)* | 80.0 | **100.0** | 0.7625 | **0.00** | +0.0729 | 45.05 | 0.1308 | 5.99 (`9/50`) | 63.55 / 14.95 |
| `office0` | **`B3_CBF`** *(SemA* `0.30 m` + `0.15 m` + CBF)* | **82.0** | **100.0** | **0.7800** | **0.00** | +0.0722 | **43.41** | **0.1210** | **4.84 (`7/50`)** | 61.30 / 14.52 |

#### 3.6.2. Đối chứng B3 vs B1 đầy đủ cả 2 mức `lookahead` (`0.15 m` & `0.35 m` + CBF, `exact_path`) và so sánh theo cặp `both_reached`
Để tránh sai lệch do các episode đứng kẹt kéo dài tới 400 bước, bảng dưới báo **đồng thời toàn bộ 50 episode** và **tập con ghép cặp `both_reached` (chỉ tính các episode mà cả B1 và B3 đều tới đích)** kèm số episode có `ssv_fragile_pct > 0`:

| Scene | Cấu hình | Toàn bộ 50 ep: B1 → B3 (`SR`, `ssv_w`, `ssv_frag` [`ep>0`]) | Tập ghép cặp `both_reached` ($n$) | Paired `ssv_weighted` (B1 → B3; thắng/hòa/thua) | Paired `ssv_fragile` % (B1 → B3; `ep>0`; thắng/hòa/thua) |
|:---:|:---|:---|:---:|:---|:---|
| `office0` | **`0.15 m + CBF`** *(G2)* | SR `80→82%`; `ssv_w` `0.1308→0.1210`; `frag` `5.99%(9)→4.84%(7)` | $n = 40$ | `0.0859 → 0.0805` (`7 / 29 / 4`) | **`2.06% (6) → 1.23% (4)`** (**`3 / 37 / 0`**) |
| `office0` | **`0.35 m + CBF`** | SR `42→44%`; `ssv_w` `0.1670→0.1681`; `frag` `4.29%(7)→5.41%(8)` | $n = 21$ | `0.0730 → 0.0681` (`5 / 14 / 2`) | **`1.97% (4) → 1.48% (4)`** (**`1 / 20 / 0`**) |
| `office0` | `exact_planned_path` | SR `100→100%`; `ssv_w` `0.0789→0.0684`; `frag` `2.11%(6)→0.55%(3)` | $n = 50$ | `0.0789 → 0.0684` (`12 / 34 / 4`) | **`2.11% (6) → 0.55% (3)`** (`5 / 44 / 1`) |
| `room0` | **`0.15 m + CBF`** *(G2)* | SR `34→30%`; `ssv_w` `0.2615→0.2563`; `frag` `0.00%(0)→0.00%(0)` | $n = 15$ | `0.0475 → 0.0496` (`2 / 10 / 3`) | `0.00% (0) → 0.00% (0)` (`0 / 15 / 0`) |
| `room0` | **`0.35 m + CBF`** | SR `22→22%`; `ssv_w` `0.2789→0.2683`; `frag` `0.00%(0)→0.00%(0)` | $n = 10$ | `0.0162 → 0.0141` (`1 / 9 / 0`) | `0.00% (0) → 0.00% (0)` (`0 / 10 / 0`) |
| `room0` | `exact_planned_path` | SR `98→98%`; `ssv_w` `0.1429→0.1487`; `frag` `0.00%(0)→0.00%(0)` | $n = 49$ | `0.1458 → 0.1518` (`9 / 15 / 25`) | `0.00% (0) → 0.00% (0)` (`0 / 49 / 0`) |

- **Kết luận trung thực**:
  1. Ở `office0` với `0.35 m + CBF`, trên toàn bộ 50 episode B3 có `ssv_fragile` cao hơn B1 (`5.41%` vs `4.29%`) **do 1 episode B3 bị kẹt đứng yên trong vùng `0.50 m` gần `tv-screen`**. Khi loại nhiễu kẹt bằng so sánh cặp `both_reached` ($n = 21$ ở `0.35 m`, $n = 40$ ở `0.15 m`), B3 giảm `ssv_fragile` nhất quán và **không thua B1 ở bất kỳ episode ghép cặp nào** (`1/20/0` và `3/37/0`).
  2. Tuy nhiên, **khác biệt của B3 (nhãn cứng) so với B1 còn hẹp**: chỉ tập trung trên `3–6` episode đi sát `tv-screen` ở `office0`, chênh lệch SR chỉ `1–2` episode (`+2%` ở `office0`, `-4%` ở `room0`), và trên `room0` cả hai đều có `ssv_fragile = 0.00%` (`0/50` ep) vì đồ dễ vỡ nằm trên bàn/kệ cách sàn `>= 0.67 m`.

#### 3.6.3. Phân tách nguyên nhân `no_path` (`0.30 / 0.35 / 0.40 m`) & Thử nghiệm lưới mịn `0.025 m` trên `room0`
1. **Phân tách `no_path` trên lưới `0.05 m` (`min_count = 2`)**:

| Scene | Inflation | `no_path` (/50) | `raw_start` bị chặn | `raw_goal` bị chặn | Không cứu được sau `_find_nearest_free(max_r=8)` | Lối đi bị bịt (`corridor_sealed`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `room0` | `0.30 m` (6 ô) | **1** | 4 | 7 | **0** | **1** (`room0_ep_017`) |
| `room0` | `0.35 m` (7 ô) | **34** | 8 | 12 | **0** | **34** |
| `room0` | `0.40 m` (8 ô) | **33** | 18 | 17 | **0** | **33** |
| `office0` | `0.30 m` (6 ô) | **0** | 9 | 9 | **0** | **0** |
| `office0` | `0.35 m` (7 ô) | **0** | 17 | 17 | **0** | **0** |
| `office0` | `0.40 m` (8 ô) | **50** | 42 | 39 | **2** | **48** |

   - **Giải thích chính xác vì sao `room0` có `34/50` `no_path` ở `0.35 m` nhưng lại `33/50` ở `0.40 m`**: Khác biệt nằm ở đúng **1 episode: `room0_ep_033`**. Ở `0.35 m`, ô gốc `start = [12, 18]` nằm trong vùng bị chặn (`raw_start_blocked = True`) và `_find_nearest_free(..., max_r=8)` đẩy `start` sang ô trống `[11, 21]` thuộc một **hốc cục bộ bị cô lập** không thông tới `goal = [32, 78]` (`corridor_sealed`). Khi nở lên `0.40 m`, chính ô `[11, 21]` bị lấp theo nên `_find_nearest_free` đẩy `start` ra xa hơn vào **vùng liên thông chính** cùng phía với `goal`, khiến đúng 1 episode này từ `no_path` thành tìm được đường.

2. **Thử nghiệm lưới mịn `0.025 m` trên `room0` (kiểm chứng giả thuyết làm tròn ô)**:

| `resolution` | Inflation (`r_cells`) | `no_path` (/50) | `B1 + 0.15 m + CBF` SR / Viol / Stall (%) | `B3 + 0.15 m + CBF` SR / Viol / Stall (%) | `B1 exact_planned_path` SR / Viol (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `0.050 m` *(chuẩn)* | `0.300 m` (6 ô) | 1 | **34.0** / 0.00 / 38.47 | **30.0** / 0.00 / 33.95 | **98.0** / **0.00** |
| `0.025 m` *(mịn)* | `0.300 m` (12 ô) | **0** | 18.0 / 0.00 / 52.59 | 20.0 / 0.00 / 52.04 | 46.0 / **10.04** |
| `0.025 m` *(mịn)* | `0.325 m` (13 ô) | 18 | 18.0 / 0.00 / 36.15 | 18.0 / 0.00 / 35.99 | 42.0 / 4.76 |
| `0.025 m` *(mịn)* | `0.350 m` (14 ô) | 31 | 20.0 / 0.00 / 15.46 | 20.0 / 0.00 / 15.46 | 30.0 / 1.42 |

   - **Phát hiện quan trọng**: Hạ lưới xuống `0.025 m` **không cải thiện SR trên `room0` mà còn làm giảm mạnh** (`34% -> 18%` ở `+CBF`; `exact_planned_path` tụt `98% -> 46%` với `10.04%` va chạm). Nguyên nhân: khi thu nhỏ kích thước ô xuống `1/2` (diện tích giảm **`4×`**) nhưng vẫn giữ bộ lọc `min_count = 2` hạt/ô, nhiều ô bề mặt vật cản thưa hạt rơi xuống còn `0–1` hạt và bị lọc mất, tạo **lỗ hổng giả** trên bản đồ A*. A* dẫn robot đi sát/xuyên qua vùng hở đó rồi va ngay vào rào CBF thực tế (`cbf_stall` tăng lên `52.6%`). Vì vậy giữ nguyên lưới **`0.05 m`** (đồng bộ độ phân giải với `CollisionGT`).

#### 3.6.4. Phân tích nguyên nhân gốc B5 (`Geom-CBF-QP`) dừng sớm
- **B5 gốc S04 (`use_global_guide = True`, `baselines.parquet`)**: Trong `baseline_b5_geometric_cbf.py:72`, `guide_blocked` nở $0.25 + 0.05 + 0.01 + 0.05 = 0.36\text{ m}$ → làm tròn thành $\lceil 0.36/0.05 \rceil = 8\text{ ô} = 0.40\text{ m}$ — khớp chính xác bảng `no_path` ở Mục 3.6.3 (`50/50` vô nghiệm trên `office0`, `33/50` trên `room0`), khiến B5 rơi về `fallback_local_cbf` và bị **CBF-QP deadlock** hết 400 bước ở `100%` ca trượt (`37/37` `room0`, `42/42` `office0`, độ dịch chuyển 100 bước cuối = `0.0000 m`).
- **B5 chuẩn G2 (`B5_LocalCBF`, `use_global_guide = False`, `g2_baselines.parquet`)**: Tách bạch hẳn thành CBF thuần cục bộ không guide (`room0`: `SR = 22.0%`, `SPL = 0.2058`, `CBF Stall = 67.13%`; `office0`: `SR = 16.0%`, `SPL = 0.1481`, `CBF Stall = 72.38%`), đối chiếu trực tiếp với `B1_CBF` và `B3_CBF` có đường dẫn toàn cục.

---

## 4. Ánh Xạ Chính Xác 101→6 Lớp `Replica-Dataset v1.0` & Phân Tích Mật Độ Gaussian

- **Đổi sang so khớp chính xác (exact-match)**: Hàm `map_replica_v1_class_to_nav` trong [`Sprint04/src/align_and_label_replica_v1.py`](./src/align_and_label_replica_v1.py) đã bỏ hoàn toàn so chuỗi con, thay bằng từ điển exact-match đủ **101/101 lớp** (`unmapped = 0`). Bảng đầy đủ xuất tại [`Sprint04/logs/replica_v1_101_to_6_mapping.csv`](./logs/replica_v1_101_to_6_mapping.csv) và [`Sprint04/logs/replica_v1_101_to_6_mapping.json`](./logs/replica_v1_101_to_6_mapping.json):
  - **Sửa lỗi chuỗi con**: `tv-stand`, `plant-stand`, `wall-cabinet` → `3 (furniture)`; `cupboard`/`mattress` không bị khớp nhầm `cup`/`mat`.
  - **`stair` → `2 (wall/structural obstacle)`** (không còn là sàn đi được `0` vì robot unicycle 2D không leo cầu thang).
  - **`picture` → `2 (wall/wall-mounted decor)`** (tách khỏi lớp `5: fragile_electronic`).
  - **`undefined`** (nhãn đặc biệt trong metadata Replica v1.0): gán tường minh về `3 (furniture)` theo nguyên tắc bảo toàn an toàn (không âm thầm rơi vào nhánh mặc định).
- **Tiêu chí xếp lớp & chuẩn hóa lớp 4, 5 ([`docs/taxonomy_criteria.md`](../docs/taxonomy_criteria.md) & [`docs/taxonomy.yaml`](../docs/taxonomy.yaml))**:
  - Phân lớp theo **chi phí va chạm & hậu quả vật lý** cho robot 2D (khả năng đi qua, độ cứng/biến dạng, độ dễ vỡ/hư hại).
  - Đổi tên lớp `4`: `curtain_plant` → **`soft_obstacle`** *(giữ `legacy_alias: "curtain_plant"` cho log S03/S05)* để phản ánh đúng nhóm vật cản mềm/dễ biến dạng (`curtain`, `blinds`, `indoor-plant`, `blanket`, `pillow`, `cushion`, `comforter`, `towel`, `clothing`).
  - Chuyển thiết bị gia dụng nặng, vỏ cứng **`refrigerator` và `major-appliance`** từ lớp `5` sang **lớp `3 (furniture)`** *(đã kiểm chứng: cả 2 lớp có `0` đối tượng trong toàn bộ 8 cảnh Replica nên không làm đổi bất kỳ nhãn hay số đo benchmark Replica nào)*.
- **Giải thích vì sao lớp `4 (soft_obstacle)` chiếm ~35% Gaussian mỗi phòng trong khi `floor` ở `room0` chỉ có `1,876` hạt** (trích từ [`Sprint04/logs/replica_v1_alignment_report.json`](./logs/replica_v1_alignment_report.json)):
  - **Công thức bán kính 2D dùng trong báo cáo căn chỉnh (`gs_scale_xy_formula`)**: Các thuộc tính `scale_0, scale_1, scale_2` trong file `.ply` được giải mã sang đơn vị mét bằng hàm mũ **`np.exp`** ngay trong `ReplicaGSLoader` (`Sprint03/src/replica_loader.py:124`), KHÔNG dùng giá trị log thô. Bán kính hình chiếu 2D của từng hạt là $r_{xy,i} = \sqrt{\max(\exp(\text{scale\_0}_i), 10^{-6}) \cdot \max(\exp(\text{scale\_1}_i), 10^{-6})}$ (mét), sau đó lấy trung vị theo từng lớp (`median_gs_scale_xy_by_class_m`).
  - Ở cả 3 phòng (`room0`, `room1`, `room2`), lớp 4 chiếm `35.4%–39.2%` chủ yếu do **`blinds` (mành rèm sọc)** và đồ vải:
    - `room0` (`73,359` GS): lớp 4 = `25,991` GS (`35.4%`, riêng `blinds` = `22,066` GS = `30.1%`), bán kính trung vị lớp 4 = **`1.11 mm`** vs `floor` = `1,876` GS (`2.6%`, bán kính trung vị **`35.80 mm`**).
    - `room1` (`71,830` GS): lớp 4 = `25,682` GS (`35.8%`, riêng `blinds` = `16,428` GS = `22.9%` + chăn/gối/đệm), bán kính trung vị lớp 4 = **`8.33 mm`** vs `floor` = `2,873` GS (`4.0%`, bán kính trung vị **`27.03 mm`**).
    - `room2` (`63,968` GS): lớp 4 = `25,095` GS (`39.2%`, riêng `blinds` = `24,825` GS = `38.8%`), bán kính trung vị lớp 4 = **`3.39 mm`** vs `floor` = `1,687` GS (`2.6%`, bán kính trung vị **`26.17 mm`**).
  - **Nguyên nhân vật lý trong 3DGS Adaptive Densification**: Các bề mặt có tần số không gian và độ tương phản cao như mành rèm (`blinds`) kích hoạt `split/clone` rất mạnh tạo ra hàng chục nghìn hạt cực nhỏ (ở `room0`, bán kính trung vị lớp 4 là `1.11 mm`). Ngược lại, sàn phẳng đơn sắc (`floor`) chỉ cần rất ít hạt lớn để phủ kín bề mặt (bán kính trung vị `35.80 mm` ở `room0`, **lớn gấp `32.2×` về bán kính / ~1,000× về diện tích**), đồng thời phần lớn diện tích sàn `room0` bị thảm (`rug`: `4,195` GS, bán kính trung vị `24.88 mm`) che phủ nên số hạt `floor` lộ ra chỉ là **`1,876` GS (`2.56%`)**.

---

## 5. Benchmark Segmenter 2D (CPU) & Ablation Tách Riêng Tranh Treo Tường (`picture`/`painting`)

### 5.1. Benchmark Tốc Độ Đơn Khung trên CPU (`data/Replica/room0/color/0.jpg`, `512×512`)
Nguồn: [`Sprint04/logs/segmenter_2d_benchmark.json`](./logs/segmenter_2d_benchmark.json) (chạy trên **CPU**, `torch 2.14.1+cpu`, `cuda_available = false`):

| Mô hình | Checkpoint HuggingFace | Tham số | Thiết bị đo | Độ trễ (ms) | FPS | Logits |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **SegFormer-B2** *(Chọn tạm cho S05)* | `nvidia/segformer-b2-finetuned-ade-512-512` | 27.46M | **CPU** | **753.19 ms** | **1.33** | `[1, 150, 128, 128]` |
| **SegFormer-B0** *(Đối chứng E4)* | `nvidia/segformer-b0-finetuned-ade-512-512` | 3.75M | **CPU** | **172.03 ms** | **5.81** | `[1, 150, 128, 128]` |

### 5.2. Lifting 3D 12 Khung `room0` vs GT `Replica-Dataset v1.0` (Tách Riêng vs Gộp Tranh Treo Tường)
Nguồn: [`Sprint04/logs/room0_segformer_b2_lifted_summary.json`](./logs/room0_segformer_b2_lifted_summary.json) (độ phủ quan sát `92.75%`, chạy trên **CPU**):

| Mô hình | Cấu hình ánh xạ `picture`/`painting` | Thiết bị | Accuracy (%) | mIoU (%) | IoU 0 (`floor`) | IoU 1 (`rug`) | IoU 2 (`wall`) | IoU 3 (`furn`) | IoU 4 (`curt`) | **IoU 5 (`fragile`)** |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **SegFormer-B2** | **Tách riêng → lớp 2 `wall` (Chuẩn)** | CPU | 55.06 | **37.02** | 29.77 | 0.00 | 44.37 | **70.84** | 12.35 | **64.80** |
| **SegFormer-B0** | **Tách riêng → lớp 2 `wall` (Chuẩn)** | CPU | **57.01** | 32.81 | 31.26 | 0.00 | 48.02 | 57.33 | 21.37 | **38.86** |
| *SegFormer-B2* | *Gộp vào lớp 5 (Đối chứng cũ)* | CPU | *54.64* | *40.11* | *29.77* | *0.00* | *36.34* | *70.86* | *12.35* | ***91.33*** |
| *SegFormer-B0* | *Gộp vào lớp 5 (Đối chứng cũ)* | CPU | *55.44* | *36.24* | *31.25* | *0.00* | *40.26* | *56.69* | *21.37* | ***67.84*** |

- **3 nhận xét quan trọng**:
  1. **Ảnh hưởng của tranh treo tường (`picture`: `5,997` GS trong `room0`) & cỡ mẫu đánh giá**: Khi tách riêng tranh treo tường sang lớp `2 (wall)`, IoU lớp `5 (fragile_electronic)` của **SegFormer-B2 giảm mạnh `-26.53%`** (từ `91.33%` xuống **`64.80%` — tính trên cỡ mẫu 12 khung hình của 1 cảnh `room0`, độ phủ `92.75%` GS**), và của **B0 giảm `-28.98%`** (từ `67.84%` xuống **`38.86%`** trên cùng 12 khung `room0`). Con số `91.45%` trước đây quả thật bị thổi phồng do tranh treo tường diện tích lớn dễ phân đoạn. Tuy vậy, trên nhóm vật dễ vỡ thật (`lamp`, `vase`, `plate`, `candle`), **B2 vẫn vượt B0 tới `+25.94%`** (`64.80%` vs `38.86%`) và vượt `+13.51%` ở lớp `3 (furniture)`.
  2. **Accuracy tổng của B0 cao hơn B2 & Quyết định tạm thời (Provisional)**: Ở cả hai cấu hình, **SegFormer-B0 đạt Accuracy tổng cao hơn B2** (`57.01%` vs `55.06%` khi tách tranh; `55.44%` vs `54.64%` khi gộp tranh) do B0 dự đoán tốt hơn ở các lớp nền chiếm nhiều Gaussian (`wall` `48.02%` vs `44.37%`, `soft_obstacle/blinds` `21.37%` vs `12.35%`). Do B2 vượt trội về `mIoU` (`37.02%` vs `32.81%`, trên 12 khung `room0`) và đặc biệt ở các lớp vật cản rủi ro cao (`3: furniture`, `5: fragile_electronic`), chọn **SegFormer-B2 là quyết định tạm thời (provisional)** cho S05 và sẽ **xem xét lại khi đánh giá thêm nhiều cảnh khác** (giữ B0 cho đối chứng E4).
  3. **Benchmark đang chạy trên CPU**: Toàn bộ độ trễ `753.19 ms` (B2) và `172.03 ms` (B0) là đo trên CPU (`.venv` PyTorch CPU), chưa phải tốc độ suy luận GPU RTX 4050 (sẽ chạy trong Docker CUDA ở S05–S06). Cả hai mô hình đều bị `IoU(1: rug) = 0.0%` zero-shot → khẳng định vai trò bắt buộc của **SemCal (C2)** ở S06–S07.
