# Sprint 01: Onboarding, Đo GPU & Khởi Động Literature Review

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> **Quy ước 1 bản duy nhất (Single Source of Truth):** Toàn bộ báo cáo và tài liệu tổng hợp nằm duy nhất tại thư mục gốc [`../docs/`](../docs):
> - Báo cáo S01: [`../docs/reports/S01.md`](../docs/reports/S01.md)
> - Hồ sơ phần cứng: [`../docs/compute_profile.md`](../docs/compute_profile.md)
> - Literature Matrix (32 bài, 100% `DOI_URL`): [`../docs/lit-matrix.csv`](../docs/lit-matrix.csv) & [`../docs/lit-matrix.md`](../docs/lit-matrix.md)

---

## 1. Cấu Trúc Thư Mục `Sprint01/`

```text
Sprint01/
├── README.md                              # Tổng quan mã nguồn & bằng chứng Sprint 01
├── demo_s01.bat                           # Script chạy demo trực tiếp cho buổi review 45 phút
├── verify_s01.py                          # Kiểm chứng tự động toàn diện (parse log, DOI_URL, links)
├── docker/                                # Dockerfile (gsplat==1.5.3), compose, entrypoint, test_simulation.py
├── scripts/                               # smoke_test_gsplat.py, download_replica_rgbd.py, download_hm3d_semantics.bat
├── logs/                                  # 7 file log kiểm chứng thật (GPU, smoke test, image fitting, Replica, HM3D)
├── results/                               # simulation_result.gif & target_vs_render.png
├── Replica/                               # Script tải chính thức Replica (download.sh, win_download.bat, LICENSE)
└── HM3D-Semantics/                        # metadata.csv, scene_dataset_config JSON, GLAQ4DNUx5U.semantic.txt, download_minival.bat
```

---

## 2. Đối Chiếu 5 Mục Cần Nộp & Trạng Thái Dữ Liệu

| STT | Yêu cầu deliverables | Trạng thái | Đường dẫn kiểm chứng trong repo |
| :---: | :--- | :---: | :--- |
| 1 | `docker/Dockerfile` build được từ đầu (`gsplat==1.5.3`) | **[x] ĐẠT** | [`./docker/Dockerfile`](./docker/Dockerfile) |
| 2 | Log `nvidia-smi` và PyTorch thấy GPU trong container | **[x] ĐẠT** | [`./logs/gpu_container_check.log`](./logs/gpu_container_check.log) |
| 3 | `scripts/smoke_test_gsplat.py` in dòng PASS | **[x] ĐẠT** | [`./scripts/smoke_test_gsplat.py`](./scripts/smoke_test_gsplat.py) & [`./logs/smoke_test.log`](./logs/smoke_test.log) |
| 4 | Ví dụ `gsplat` chạy xong (`image_fitting.py`) | **[x] ĐẠT** | [`./logs/image_fitting.log`](./logs/image_fitting.log) & [`./results/target_vs_render.png`](./results/target_vs_render.png) |
| 5 | `docs/compute_profile.md` ghi cấu hình & số đo thật | **[x] ĐẠT** | [`../docs/compute_profile.md`](../docs/compute_profile.md) *(laptop cá nhân RTX 4050; chờ đo GPU trường)* |

- **Replica (`data/Replica/`, gitignored)**: Đã tải 2/8 scene (`room0`: 3.004 files RGB-D; `office0`: 3.004 files RGB-D; tổng **6.008 files, 1.592 MB**) — log [`./logs/replica_check.log`](./logs/replica_check.log). *Lưu ý: nguồn `ReplicaOcc` chỉ có color, depth, pose, intrinsic; chưa có mesh hay nhãn ngữ nghĩa 3D.*
- **HM3D-Semantics v0.2 `minival` (`data/HM3D/`, gitignored)**: Đã tải & giải nén **10 scenes hình học (40 files, `1,095.17 MB`), trong đó 4 scenes có nhãn ngữ nghĩa (`00800`, `00802`, `00803`, `00808`, tổng `3,384` instances)** — log [`./logs/hm3d_minival_check.log`](./logs/hm3d_minival_check.log).
