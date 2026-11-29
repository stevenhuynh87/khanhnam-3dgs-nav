# Sprint 02: Chốt RQ, Positioning & Pilot P2 3DGS Chuẩn (Gate G1)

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
├── demo_s02.bat                   # Script chạy demo review 45 phút
├── train_replica_pilot.py         # Huấn luyện 3DGS chuẩn (SH=3 + DefaultStrategy, 7k half / 30k full)
├── inspect_models.py              # Kiểm tra thuộc tính nhị phân của 4 file .ply thật
├── verify_s02.py                  # Kiểm chứng tự động toàn diện (0 bản trùng, log/JSON/.ply/links)
├── logs/
│   ├── train_replica_pilot.log    # Log huấn luyện chuẩn 4 cấu hình trên Docker GPU RTX 4050
│   ├── pilot_p2_metrics.json      # Bảng số liệu VRAM, thời gian, Gaussians, Test PSNR/SSIM
│   └── *_gt_vs_render.png         # Ảnh đối chiếu GT | Render trên tập test (room0 & office0)
└── models/                        # 4 file .ply huấn luyện thật (2.51 – 4.70 MB/file)
```

---

## 2. Tóm tắt Kết quả Pilot P2 (3DGS Chuẩn: SH=3 + `DefaultStrategy`)

- **`room0` (RGB-D)**: `half-res 7k` đạt **36.39 dB** (`31.8 s`, `35k -> 54.5k` hạt, `107.5 MB`); `full-res 30k` đạt **33.71 dB** (`288.1 s`, `35k -> 72.4k` hạt, `159.5 MB`).
- **`office0` (RGB-D)**: `half-res 7k` đạt **42.61 dB** (`30.5 s`, `35k -> 38.6k` hạt, `79.9 MB`); `full-res 30k` đạt **40.17 dB** (`220.4 s`, `35k -> 39.7k` hạt, `124.3 MB`).
- *(Chi tiết đầy đủ & ghi chú test-split nội suy dọc quỹ đạo xem tại [`../docs/reports/S02.md`](../docs/reports/S02.md)).*
