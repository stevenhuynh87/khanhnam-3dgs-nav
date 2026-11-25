# Sprint 01: Onboarding, Đo GPU Trường & Bắt Đầu Literature (Gói Đóng Gói Hoàn Chỉnh)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

---

## 1. Cấu Trúc Đóng Gói Khép Kín `Sprint01/`

Toàn bộ mã nguồn, Docker, scripts tải dữ liệu, 7 file log kiểm chứng, kết quả trực quan (`.gif`/`.png`) và tài liệu báo cáo của Sprint 01 được gom tập trung tại `Sprint01/` (gọn nhẹ 36 files, tất cả đều `< 2 MB`, đồng bộ với `docs/` ở gốc dự án):

```text
Sprint01/
├── README.md                              # Tổng quan gói đóng gói Sprint 01 & checklist DoD
├── demo_s01.bat                           # Script chạy demo trực tiếp cho buổi review 45 phút
├── verify_s01.py                          # Kiểm chứng tự động toàn diện (parse log, link, schema, Git)
├── S01_Report.md                          # Báo cáo tổng kết Sprint 01
├── compute_profile.md                     # Hồ sơ phần cứng & số đo thực tế (đồng bộ docs/compute_profile.md)
├── lit-matrix.md                          # Ma trận tổng quan 32 bài báo (đồng bộ docs/lit-matrix.md)
├── lit-matrix.csv                         # File CSV 32 bài báo có cột DOI_URL (đồng bộ docs/lit-matrix.csv)
├── docs/
│   └── reports/
│       └── S01.md                         # Bản sao chuẩn cấu trúc docs/reports/S01.md
├── docker/
│   ├── Dockerfile                         # Ghim pytorch:2.4.0-cuda12.4-cudnn9-devel & gsplat==1.5.3
│   ├── docker-compose.yml / entrypoint.sh / build.bat / run.bat / run_simulation.bat
│   └── test_simulation.py                 # Mô phỏng tối ưu 50,000 hạt Gaussian trên GPU
├── scripts/
│   ├── smoke_test_gsplat.py               # Smoke test CUDA rasterization (RGB + RGB+ED)
│   ├── download_replica_rgbd.py           # Tải dữ liệu Replica RGB-D từ HuggingFace vào data/Replica/
│   ├── download_replica.bat               # Tải bộ Replica raw mesh chính thức (~30 GB)
│   └── download_hm3d_semantics.bat        # Tải HM3D-Semantics (minival/train/val) qua HF_TOKEN
├── logs/
│   ├── gpu_host_config.txt                # Thông số nvidia-smi trên máy host
│   ├── gpu_container_check.log            # Kiểm tra nvidia-smi, nvcc, PyTorch, gsplat 1.5.3 trong container
│   ├── smoke_test.log                     # 1.8 ms/frame, in dòng PASS
│   ├── image_fitting.log                  # 1000 bước, Loss 0.04128 -> 0.00028, PSNR 35.53 dB
│   ├── replica_check.log                  # Kiểm kê 5,008 files Replica đã tải (room0, office0)
│   ├── hm3d_example_check.log             # Kiểm kê 14 files HM3D v0.2 example (907 semantic instances)
│   └── hm3d_minival_check.log             # Kiểm kê 40 files HM3D v0.2 minival (10 scenes, 3,384 instances)
├── results/
│   ├── simulation_result.gif              # Ảnh động hội tụ 50,000 Gaussians thực tế
│   └── target_vs_render.png               # Ảnh đối chiếu Target | Render sau tối ưu
├── Replica/
│   ├── download.sh / win_download.bat     # Script tải bộ Replica chính thức
│   └── LICENSE
└── HM3D-Semantics/
    ├── metadata.csv                       # Metadata chính thức 1,000 tòa nhà HM3D
    ├── GLAQ4DNUx5U.semantic.txt           # Bảng 907 semantic instances mẫu thực tế
    ├── hm3d_annotated_basis.scene_dataset_config.json
    ├── hm3d_annotated_minival_basis.scene_dataset_config.json
    └── download_minival.bat               # Launcher tải gói minival (~1.1 GB, 10 scenes)
```

---

## 2. Bảng Đối Chiếu 5 Mục Cần Nộp Khi Xong Task (Issue S01)

| STT | Yêu cầu deliverables | Trạng thái | Vị trí file kiểm chứng trong `Sprint01/` |
|:---:|:---|:---:|:---|
| 1 | `docker/Dockerfile` trong repo, build được từ đầu | **[x] ĐẠT** | [`./docker/Dockerfile`](./docker/Dockerfile) (`gsplat==1.5.3`) |
| 2 | Log cho thấy `nvidia-smi` và PyTorch thấy GPU bên trong container | **[x] ĐẠT** | [`./logs/gpu_container_check.log`](./logs/gpu_container_check.log) |
| 3 | `scripts/smoke_test_gsplat.py` in dòng PASS | **[x] ĐẠT** | [`./scripts/smoke_test_gsplat.py`](./scripts/smoke_test_gsplat.py) & [`./logs/smoke_test.log`](./logs/smoke_test.log) |
| 4 | Ví dụ gsplat chạy xong: `image_fitting.py` | **[x] ĐẠT** | [`./logs/image_fitting.log`](./logs/image_fitting.log), [`./docker/test_simulation.py`](./docker/test_simulation.py) & [`./results/target_vs_render.png`](./results/target_vs_render.png) |
| 5 | `docs/compute_profile.md` ghi cấu hình máy, phần mềm & số đo thật | **[x] ĐẠT** | [`./compute_profile.md`](./compute_profile.md) & [`../docs/compute_profile.md`](../docs/compute_profile.md) |

---

## 3. Trạng thái Chuẩn bị Dữ liệu & Definition of Done

- **Dữ liệu Replica & HM3D-Semantics**:
  - *Replica*: Đã tải 2 scene pilot (`room0` 3.004 files, `office0` 2.004 files, tổng ~1.248 MB) vào `data/Replica/` qua [`./scripts/download_replica_rgbd.py`](./scripts/download_replica_rgbd.py) (log kiểm kê: [`./logs/replica_check.log`](./logs/replica_check.log)); sẵn có [`./scripts/download_replica.bat`](./scripts/download_replica.bat) cho gói raw mesh ~30 GB.
  - *HM3D-Semantics*: Đã đăng ký Academic EULA Matterport và tải + giải nén đầy đủ **gói `HM3D-Semantics v0.2 minival`** (4 gói `.tar`, **10 scenes, 40 files, `1,095.17 MB`**, 4 scene có nhãn ngữ nghĩa chi tiết với **3,384 semantic instances**) vào `data/HM3D/` — log kiểm kê thật tại [`./logs/hm3d_minival_check.log`](./logs/hm3d_minival_check.log); kèm gói mẫu `example` tại `data/HM3D_example/` ([`./logs/hm3d_example_check.log`](./logs/hm3d_example_check.log)) và metadata tại [`./HM3D-Semantics/`](./HM3D-Semantics).
- **DoD**:
  - [x] `docs/compute_profile.md` (CPU `i7-13620H`, RTX 4050 `sm_89`, driver `621.01`, `gsplat==1.5.3` / `1.6.0`)
  - [x] `docs/lit-matrix.csv` $\ge 20$ bài (32 bài có `DOI_URL`, gồm đầy đủ 10 bài Tier A `A1–A10` tại [`./lit-matrix.csv`](./lit-matrix.csv); PDF lưu local tại `Research/Tier_A_Papers/`)
  - [x] `docs/reports/S01.md` (1–2 trang, đường dẫn tương đối, bản đóng gói tại [`./docs/reports/S01.md`](./docs/reports/S01.md))
  - [ ] Buổi review 45 phút với cố vấn (chạy [`./demo_s01.bat`](./demo_s01.bat) và `python Sprint01/verify_s01.py`)
  - [ ] Git tag `s01` đã tạo và push lên GitHub remote
