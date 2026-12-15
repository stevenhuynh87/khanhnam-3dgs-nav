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
- **Lát cắt 3DGS (`Sprint04/src/common.py`)**: $z_{\text{rel}} = z - (ax + by + c) \in [0.15, 1.30]\text{ m}$, `opacity > 0.20`, bán kính hình chiếu 2D $\text{clip}(\sqrt{s_x s_y}, 0.005, 0.05)\text{ m}$, lọc floater `min_count = 2` trên lưới `0.05 m`.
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
- **Tham số**: $\gamma = 1.5$, $l_{\text{offset}} = 0.05\text{ m}$, Top-$K = 16$ Gaussian (`cKDTree`), `safety_margin = 0.01 m`, $v \in [-0.3, 1.0]\text{ m/s}$, solver `OSQP`.
- **Quan sát**: Giữ tuyệt đối **`0.00%` Violation Rate** (`100%` collision-free, `Min Clearance` dương `+0.0902 m` đến `+0.1375 m`) trên cả 4/4 scene. Hạn chế: bảo toàn hình học đồng nhất gây kẹt cục bộ trước lối hẹp (`SR = 16%–26%`, `SPL = 0.1481–0.2490`), tạo động lực trực tiếp cho **PSSF (C1)** và **SemCal (C2)** ở S05–S07.

### 3.4. Pilot P3 — Trạng thái `Splat-Nav` & `SAFER-Splat` (Giữ B5 cho Gate G2 theo Issue #4)
- **Trạng thái thực tế (đã thử kiểm chứng nhanh trong Docker Linux CUDA, vẫn giữ quyết định dùng B5 cho Gate G2 theo phương án (b) của Cố vấn)**:
  - **Kiểm tra môi trường Windows `.venv`** ([`Sprint04/logs/pilot_p3_splatnav_attempt.json`](./logs/pilot_p3_splatnav_attempt.json)): `.venv` (Python `3.12.13`) dùng `torch 2.14.1+cpu` (`cuda=False`), thiếu `nerfstudio`, `cvxpy`, `polytope`, `casadi`, chưa cài repo ngoài vào `Sprint04/external/`.
  - **Thử nghiệm thực tế trong Docker Linux CUDA** (`gsplat-sim:latest`, `PyTorch 2.4.0 + CUDA 12.4`, `Python 3.11.9`, `gsplat 1.5.3`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU`; log nguyên văn tại [`Sprint04/logs/pilot_p3_docker_attempt.log`](./logs/pilot_p3_docker_attempt.log), script [`Sprint04/src/pilot_p3_docker_attempt.sh`](./src/pilot_p3_docker_attempt.sh)):
    1. Đã clone thành công 2 repo chính thức: `chengine/splatnav` (`e996e22`) và `chengine/safer-splat` (`adfeba2`).
    2. **Xung đột môi trường với `gsplat==1.5.3`**: `pip install --dry-run nerfstudio==1.1.5` bắt buộc **hạ cấp `gsplat 1.5.3 -> 1.4.0`** và kéo theo **>140 gói** (`open3d`, `viser==0.2.7`, `nuscenes-devkit`, `nerfacc==0.5.2`, `jupyterlab`, ...); khi chạy cài thật `pip install nerfstudio==1.1.5` bị timeout sau `180 s` (`RC=124`) trong lúc tải gói nặng, dẫn đến `import splat.splat_utils.GSplatLoader` báo lỗi trực tiếp `ModuleNotFoundError: No module named 'open3d'`. Ngoài ra `Splat-Nav` còn yêu cầu thêm 8 thư viện (`Clarabel`, `dijkstra3d`, `polytope`, `cvxopt`, `cvxpy`, `unfoldNd`, `LightGlue`, `viser`).
    3. **Không hỗ trợ nạp trực tiếp `.ply`**: Kiểm tra mã nguồn `splatnav/splat/splat_utils.py` và `safer-splat/splat/gsplat_utils.py` xác nhận `GSplatLoader.__init__` chỉ chấp nhận `config.yml` (checkpoint `nerfstudio splatfacto` + `dataparser_transforms.json`) hoặc `.json` tự định nghĩa (`means`, `rotations`, `colors`, `opacities`, `scalings`), **không đọc trực tiếp file `.ply` độc lập (`models/room0.ply`)**.
- **Quyết định theo thống nhất với Cố vấn ở Issue #4**: Chưa triển khai benchmark đầy đủ Splat-Nav/SAFER-Splat (giữ đúng tinh thần phương án (b) không tốn thêm thời gian dựng lại môi trường Nerfstudio riêng cho G2), đồng thời cung cấp đầy đủ log lỗi thực tế trong Docker; sử dụng **B5 (`Geom-CBF-QP`)** làm baseline 3DGS chính trong `results/S04/baselines.parquet` và `docs/reports/S04.md`, **không đặt tên B4 cho planner tự cài mới**.

### 3.5. Phân tích Định lượng Các Điểm Va Chạm của B1 và B3 (`room0` & `office0`, 50 Episodes/Scene)
Nguồn số liệu thật: [`Sprint04/logs/b1_b3_collision_analysis.json`](./logs/b1_b3_collision_analysis.json) (sinh trực tiếp bởi [`Sprint04/src/analyze_b1_b3_collisions.py`](./src/analyze_b1_b3_collisions.py)).

1. **Cách tính `violation`**: Được đánh giá hoàn toàn trên **`CollisionGT`** (`Sprint03/src/collision_gt.py`) — lưới Euclidean SDF `0.05 m` dựng từ hợp nhất **334 khung ảnh độ sâu RGB-D GT** (`data/Replica/{scene}/depth`, `r_robot = 0.25 m`, vi phạm khi `sdf_m - 0.25 <= 0`), **KHÔNG tính theo hạt 3DGS**.
2. **Phân tách nguyên nhân gốc tại mọi bước va chạm (tại sao va chạm dù lưới đã nở `0.30 m`)**:

| Baseline @ Scene | Ep va chạm / 50 | Tổng bước va chạm | Min Clr toàn cục (m) | Trong `planner.blocked` (Tracker cắt góc) | Bị lọc bởi `min_count=2` | Khác biệt lát cắt 3DGS vs RGB-D SDF | Phân bố lớp GT Replica v1.0 tại điểm va chạm |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **B1 @ `room0`** | 29 / 50 | 655 / 6,384 | `-0.2459` | **612 (93.44%)** | 21 (3.21%) | 22 (3.36%) | `3:furniture` 630 (`stool` 404, `table` 109, `cabinet` 86, `sofa` 31); `4:soft_obstacle` 25 (`blanket`) |
| **B3 @ `room0`** | 27 / 50 | 614 / 6,815 | `-0.3148` | **565 (92.02%)** | 30 (4.89%) | 19 (3.09%) | `3:furniture` 614 (`stool` 384, `table` 110, `cabinet` 95, `sofa` 25) — **0 va chạm `blanket`** |
| **B1 @ `office0`** | 35 / 50 | 574 / 4,287 | `-0.2276` | **574 (100.0%)** | 0 (0.00%) | 0 (0.00%) | `3:furniture` 559 (`chair` 365, `undefined` 114, `table` 80); **`5:fragile_electronic` 9 (`tv-screen`)**; `2:wall` 6 |
| **B3 @ `office0`** | 34 / 50 | 531 / 4,312 | `-0.2276` | **531 (100.0%)** | 0 (0.00%) | 0 (0.00%) | `3:furniture` 531 (`chair` 351, `undefined` 118, `table` 62) — **loại sạch 9/9 va chạm `tv-screen` (lớp 5)** |

3. **Đối chứng bộ lọc `min_count=2` vs `min_count=1` (50 eps/scene)**:
   - `room0`: B1 `min_count=2 -> 1` tăng `SR` `40.0% -> 44.0%`, `Collision-Free` `42.0% -> 50.0%`, `Viol` `11.14% -> 8.01%`; B3 tăng `SR` `44.0% -> 48.0%`, `Collision-Free` `46.0% -> 52.0%`, `Viol` `9.87% -> 7.81%`. Toàn bộ `43` bước (B1) / `49` bước (B3) lệch bản đồ ở `room0` rơi vào **`stool`** (ghế đẩu thấp/nhỏ).
   - `office0`: B1 `min_count=2 -> 1` chỉ đổi `SR` `30.0% -> 32.0%`, `Viol` `13.42% -> 13.34%`; B3 đổi `SR` `32.0% -> 34.0%`, `Viol` `12.49% -> 11.96%`.
4. **Kết luận định lượng (trung thực theo số liệu)**:
   - Nguyên nhân **chính (`92.02%–100.0%` bước va chạm)** **KHÔNG phải** do `min_count=2` bỏ mất vật mỏng (chỉ chiếm `0%` ở `office0` và `3.21%–4.89%` ở `room0`), mà do **lỗi bám quỹ đạo / cắt góc ở cấp điều khiển**: A* đi sát biên vùng nở `0.30 m` và `WaypointTracker` (`lookahead_m = 0.35 m`, unicycle phi holonomic, không có bộ lọc an toàn CBF) kéo robot cắt vào chính các ô đã bị đánh dấu `planner.blocked` (cũng giải thích vì sao `B5 Geom-CBF-QP` đạt `0.00%` vi phạm).
   - Bằng chứng thực tế cho hướng ngữ nghĩa nằm ở chỗ: trên `office0`, `B1` va chạm **`9` bước vào `tv-screen` (lớp 5 dễ vỡ)** và trên `room0` va chạm `25` bước vào `blanket` (lớp 4), trong khi `B3` (có halo ngữ nghĩa) giảm cả hai về **`0`** — tạo động lực kết hợp **lề rủi ro ngữ nghĩa + lọc an toàn liên tục CBF (PSSF-CBF-QP)**.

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
| **SegFormer-B2** *(Chọn tạm cho S05)* | `nvidia/segformer-b2-finetuned-ade-512-512` | 27.46M | **CPU** | **590.19 ms** | **1.69** | `[1, 150, 128, 128]` |
| **SegFormer-B0** *(Đối chứng E4)* | `nvidia/segformer-b0-finetuned-ade-512-512` | 3.75M | **CPU** | **131.73 ms** | **7.59** | `[1, 150, 128, 128]` |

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
  3. **Benchmark đang chạy trên CPU**: Toàn bộ độ trễ `590.19 ms` (B2) và `131.73 ms` (B0) là đo trên CPU (`.venv` PyTorch CPU), chưa phải tốc độ suy luận GPU RTX 4050 (sẽ chạy trong Docker CUDA ở S05–S06). Cả hai mô hình đều bị `IoU(1: rug) = 0.0%` zero-shot → khẳng định vai trò bắt buộc của **SemCal (C2)** ở S06–S07.
