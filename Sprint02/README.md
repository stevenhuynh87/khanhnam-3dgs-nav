# Sprint 02: Chốt RQ, Positioning & Mô hình Pilot 3DGS (Gate G1)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

---

## 1. Cấu Trúc Thư Mục `Sprint02/`

```text
Sprint02/
├── README.md
├── demo_s02.bat
├── train_replica_pilot.py         # Script huấn luyện 3DGS thật bằng gsplat==1.5.3 trên Docker GPU
├── inspect_models.py              # Kiểm tra thuộc tính file nhị phân .ply
├── verify_s02.py                  # Kiểm chứng toàn diện DoD Sprint 02 (parse log, JSON, .ply, links)
├── generate_pilot_models.py       # Script sinh synthetic placeholder (chỉ dùng test schema .ply)
├── positioning_memo.md            # Đồng bộ với docs/positioning_memo.md
├── RQ_v1.md                       # Đồng bộ với docs/RQ_v1.md
├── lit-matrix.md                  # Đồng bộ với docs/lit-matrix.md (32 bài)
├── lit-matrix.csv                 # Đồng bộ với docs/lit-matrix.csv (100% có DOI_URL)
├── S02_Report_Gate_G1.md          # Đồng bộ với docs/reports/S02.md
├── logs/
│   ├── train_replica_pilot.log    # Log huấn luyện thật 4 cấu hình trên RTX 4050
│   ├── pilot_p2_metrics.json      # Số liệu VRAM, thời gian, Test PSNR/SSIM thực tế
│   └── *_gt_vs_render.png         # Ảnh đối chiếu Ground-Truth | Render trên tập test
└── models/                        # 4 file .ply huấn luyện thật (80,000 Gaussians, 5.19 MB/file)
```

---

## 2. Trạng thái Nhiệm vụ & Output Kiểm chứng

- [x] **Hoàn tất `lit-matrix >= 30 bài`**: 32 bài báo có cột `DOI_URL` 100% hợp lệ ([`./lit-matrix.csv`](./lit-matrix.csv)).
- [x] **Viết `positioning_memo.md` & `RQ_v1.md`**: Xác nhận khoảng trống nghiên cứu của C1 (PSSF) & C2 (SemCal) trước SemSafe-3DGS (*Khass, Cosse & Motee*, arXiv:2609.19330v1), Splat-Nav, SAFER-Splat, Uncertainty-Aware GS.
- [x] **Pilot P2 — Huấn luyện 3DGS thật trên Replica (`room0`, `office0`, half-res & full-res)**:
  - Chạy trong Docker `gsplat-sim:latest` (`gsplat==1.5.3`, RTX 4050 6GB) bằng [`./train_replica_pilot.py`](./train_replica_pilot.py):
    - `room0` (`half-res` / `full-res`): **34.68 dB** (`18.5 s`, `47.0 MB`) / **29.80 dB** (`35.4 s`, `108.5 MB`)
    - `office0` (`half-res` / `full-res`, RGB-only): **19.68 dB** (`18.4 s`, `58.8 MB`) / **19.51 dB** (`46.7 s`, `126.6 MB`)
  - Log & ảnh kiểm chứng tại [`./logs/train_replica_pilot.log`](./logs/train_replica_pilot.log) và [`./logs/pilot_p2_metrics.json`](./logs/pilot_p2_metrics.json).
- [ ] **Review 45 phút & push `git tag s02` lên GitHub**.
