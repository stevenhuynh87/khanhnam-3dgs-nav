# Sprint 02: Chốt RQ, Positioning & Pilot P2 3DGS (Gate G1)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> **Quy ước 1 bản duy nhất (Single Source of Truth):** Toàn bộ tài liệu báo cáo của Sprint 02 nằm duy nhất tại [`../docs/`](../docs):
> - Báo cáo S02 & Gate G1: [`../docs/reports/S02.md`](../docs/reports/S02.md)
> - Positioning Memo: [`../docs/positioning_memo.md`](../docs/positioning_memo.md)
> - Research Questions: [`../docs/RQ_v1.md`](../docs/RQ_v1.md)
> - Literature Matrix (32 bài, 100% `DOI_URL`): [`../docs/lit-matrix.csv`](../docs/lit-matrix.csv) & [`../docs/lit-matrix.md`](../docs/lit-matrix.md)

---

## 1. Cấu Trúc Thư Mục `Sprint02/`

```text
Sprint02/
├── README.md
├── demo_s02.bat                              # Script chạy demo review 45 phút
├── train_replica_pilot.py                    # Huấn luyện 3DGS (SH=3, PLY 62 thuộc tính, --mode pilot / control_default)
├── inspect_models.py                         # Kiểm tra cấu trúc nhị phân 62-float (248 B/GS) của 4 file .ply
├── verify_s02.py                             # Kiểm chứng tự động (0 bản trùng/synthetic, log/JSON/.ply 62p/links)
├── logs/
│   ├── train_replica_pilot.log               # Log 4 lượt pilot (kèm thống kê clone/split/prune)
│   ├── pilot_p2_metrics.json                 # Số liệu 4 lượt pilot (62-prop PLY)
│   ├── train_room0_default_control.log       # Log đối chứng tham số mặc định gsplat 1.5.3 trên room0
│   ├── pilot_p2_default_control.json         # Số liệu đối chứng tham số mặc định gsplat 1.5.3
│   └── *_gt_vs_render.png                    # Ảnh đối chiếu GT | Render trên tập test (room0 & office0)
└── models/                                   # 4 file .ply chuẩn 3DGS 62 thuộc tính SH bậc 3 (9.15 – 17.35 MB/file)
```

---

## 2. Tóm tắt Kết quả Pilot P2 & Đối chứng Tham số Mặc định

- **Định dạng PLY**: Cả 4 file trong `models/` đều xuất đầy đủ **62 thuộc tính `float32` (248 byte/Gaussian)** gồm `x, y, z, nx, ny, nz, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3` (đầy đủ SH bậc 3 phụ thuộc hướng nhìn).
- **4 lượt Pilot rút gọn mật độ** (`grow_grad2d=0.0005`, `grow_scale3d=0.015`, `prune_opa=0.01`, `refine_every=200`):
  - **`room0`**: `half-res 7k` đạt **36.38 dB** (`33.1 s`, `35k -> 54,609` hạt, `108.3 / 150.0 MB`, PLY `12.92 MB`); `full-res 30k` đạt **33.75 dB** (`295.0 s`, `35k -> 73,359` hạt, `160.7 / 236.0 MB`, PLY `17.35 MB`).
  - **`office0`**: `half-res 7k` đạt **42.79 dB** (`30.9 s`, `35k -> 38,684` hạt, `79.9 / 122.0 MB`, PLY `9.15 MB`); `full-res 30k` đạt **40.19 dB** (`224.3 s`, `35k -> 39,497` hạt, `124.1 / 180.0 MB`, PLY `9.34 MB`).
- **Lượt đối chứng tham số mặc định `gsplat 1.5.3` trên `room0`** (`grow_grad2d=0.0002`, `grow_scale3d=0.01`, `prune_opa=0.005`, `refine_every=100`):
  - `half-res 7k`: `35k -> 185,223` hạt (`5.29×` so với `num_init 35,000`; `3.39×` so với pilot `54,609`), `70.0 s` (`2.11×` so với pilot), `332.4 / 428.0 MB` (`3.07×` alloc / `2.85×` res so với pilot), **38.30 dB** (`+1.92 dB` so với pilot).
  - `full-res 30k`: `35k -> 415,322` hạt (`11.87×` so với `num_init 35,000`; `5.66×` so với pilot `73,359`), `769.5 s` (~12.8 phút; `2.61×` so với pilot), `739.2 / 1,118.0 MB` (`4.60×` alloc / `4.74×` res so với pilot), **36.01 dB** (`+2.26 dB` so với pilot).
- *(Lưu ý: PSNR `half-res` và `full-res` đo ở 2 độ phân giải khác nhau nên không so sánh trực tiếp; test split là nội suy dọc quỹ đạo. Xem chi tiết tại [`../docs/reports/S02.md`](../docs/reports/S02.md)).*
