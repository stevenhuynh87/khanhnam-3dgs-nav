# BÁO CÁO KẾT QUẢ SPRINT S01

- **Đề tài**: Semantic 3DGS Real-time Path Planning (Điều hướng thời gian thực an toàn trên bản đồ 3D Gaussian Splatting ngữ nghĩa)
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Thời gian thực hiện**: 05/10/2026 – 08/11/2026 *(Cập nhật đính chính theo nhận xét cố vấn: 22/11/2026)*
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> Bản báo cáo đồng bộ chuẩn tại [`../docs/reports/S01.md`](../docs/reports/S01.md).

---

## 1. Mục tiêu của Sprint S01

1. Thiết lập môi trường Docker container chuẩn hóa (`pytorch:2.4.0-cuda12.4-cudnn9-devel` + `gsplat 1.5.3`) trên GPU RTX 4050 Laptop.
2. Kiểm chứng nhân CUDA qua `smoke_test_gsplat.py` và `image_fitting.py`.
3. Đo lường và lập hồ sơ phần cứng tại [`../docs/compute_profile.md`](../docs/compute_profile.md).
4. Hoàn thành ma trận tài liệu [`../docs/lit-matrix.md`](../docs/lit-matrix.md) và [`../docs/lit-matrix.csv`](../docs/lit-matrix.csv) ($\ge 20$ bài, có cột `DOI_URL`).
5. Chuẩn bị script/metadata tải tập dữ liệu Replica và HM3D-Semantics.

---

## 2. Kết quả thực hiện (Có bằng chứng trong repo)

- **Docker & GPU**: [`./docker/Dockerfile`](./docker/Dockerfile) hoạt động trên `NVIDIA GeForce RTX 4050 Laptop GPU` (6,141 MiB, `sm_89`, driver `621.01`), CPU `13th Gen Intel(R) Core(TM) i7-13620H`, log kiểm chứng tại [`./logs/gpu_container_check.log`](./logs/gpu_container_check.log).
- **Smoke test**: [`./logs/smoke_test.log`](./logs/smoke_test.log) ghi nhận `1.8 ms/frame` (TB 20 lần sau JIT `0.63 s`) và in `gsplat rasterization smoke test: PASS`.
- **Image fitting**: [`./logs/image_fitting.log`](./logs/image_fitting.log) ghi nhận 1,000 bước với 2,000 Gaussians đạt `Loss: 0.00028`, `PSNR: 35.53 dB`; script mô phỏng 50k Gaussians [`./docker/test_simulation.py`](./docker/test_simulation.py) chạy trong `1.16 s` (`19.3 MB` VRAM).
- **Train scene Garden**: *Chưa đo* (chưa tải Mip-NeRF 360 ~12 GB).
- **Literature Review & 10 Bài Tier A**: Hoàn thành **32 bài** (gồm đầy đủ 10 bài nền tảng Tier A `A1–A10`) trong [`./lit-matrix.csv`](./lit-matrix.csv) và [`./lit-matrix.md`](./lit-matrix.md) có cột `DOI_URL`, xác minh trực tiếp `SemSafe-3DGS` (`arXiv:2609.19330`, Khass, Cosse & Motee, 2026); bộ PDF lưu local tại `Research/Tier_A_Papers/`.
- **Ảnh kết quả thực nghiệm**: [`./results/simulation_result.gif`](./results/simulation_result.gif) và [`./results/target_vs_render.png`](./results/target_vs_render.png).
- **Dữ liệu Replica & HM3D-Semantics**:
  - *Replica*: Đã tải 2 scene pilot (`room0` 3.004 files RGB-D + Pose + Intrinsic; `office0` 2.004 files RGB + Pose + Intrinsic; tổng ~1.248 MB) vào `data/Replica/` qua [`./scripts/download_replica_rgbd.py`](./scripts/download_replica_rgbd.py) (log kiểm kê: [`./logs/replica_check.log`](./logs/replica_check.log)); sẵn có [`./scripts/download_replica.bat`](./scripts/download_replica.bat) và [`./Replica/`](./Replica) nếu cần tải gói raw mesh ~30 GB.
  - *HM3D-Semantics*: Đã đóng gói metadata & cấu hình mẫu tại [`./HM3D-Semantics/`](./HM3D-Semantics), đồng thời tải và giải nén gói mẫu công khai **v0.2 (`example` split, 14 files, 907 semantic instances)** từ GitHub LFS `matterport/habitat-matterport-3dresearch` vào `data/HM3D_example/` (log kiểm kê: [`./logs/hm3d_example_check.log`](./logs/hm3d_example_check.log), tích hợp mô phỏng qua [`../Sprint03/src/hm3d_loader.py`](../Sprint03/src/hm3d_loader.py)); các gói đầy đủ (`minival`/`train`/`val`) cần tài khoản Academic EULA & `HF_TOKEN` qua [`./HM3D-Semantics/download_minival.bat`](./HM3D-Semantics/download_minival.bat) hoặc [`./scripts/download_hm3d_semantics.bat`](./scripts/download_hm3d_semantics.bat).

---

## 3. Đối chiếu Definition of Done (Issue S01)

- [x] `docs/compute_profile.md` (đầy đủ CPU, GPU, driver, phiên bản `gsplat`)
- [x] `docs/lit-matrix.csv` $\ge 20$ bài (32 bài có `DOI_URL`)
- [x] Report `docs/reports/S01.md` (1–2 trang) dùng đường dẫn tương đối
- [ ] Buổi review 45 phút với cố vấn (demo chạy thật qua [`./demo_s01.bat`](./demo_s01.bat))
- [ ] Git tag `s01` đã tạo và push lên GitHub remote
