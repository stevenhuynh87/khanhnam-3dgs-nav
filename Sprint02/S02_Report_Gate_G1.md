# BÁO CÁO KẾT QUẢ SPRINT S02 & HỒ SƠ NGHIỆM THU GATE G1

- **Đề tài**: Semantic 3DGS Real-time Path Planning (Điều hướng thời gian thực an toàn trên bản đồ 3D Gaussian Splatting ngữ nghĩa)
- **Học viên thực hiện**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Khung thời gian**: Sprint S02 · Mốc quyết định **Gate G1: Research & Novelty** *(Cập nhật số liệu huấn luyện thật trên Docker GPU: 25/11/2026)*
- **Kho lưu trữ (Repository)**: `khanhnam-3dgs-nav`

> Bản báo cáo đồng bộ chuẩn tại [`../docs/reports/S02.md`](../docs/reports/S02.md).

---

## 1. Tóm tắt Mục tiêu & Kết quả Sprint S02

1. **Literature Review (32 bài có `DOI_URL`)**: Hoàn thành [`./lit-matrix.md`](./lit-matrix.md) và [`./lit-matrix.csv`](./lit-matrix.csv) (đồng bộ 100% với `docs/` và `Sprint01/`), đối chiếu trực tiếp PDF gốc cho `SemSafe-3DGS` (*Khass, Cosse & Motee*, Lehigh University, [arXiv:2609.19330v1](https://arxiv.org/abs/2609.19330), 16/09/2026).
2. **Định vị tính mới & Câu hỏi nghiên cứu**: Hoàn thành [`./positioning_memo.md`](./positioning_memo.md) và [`./RQ_v1.md`](./RQ_v1.md) (RQ1–RQ5).
3. **Pilot P2 — Huấn luyện 3DGS thật trên Replica trong Docker GPU (`gsplat==1.5.3`)**:
   - **Môi trường & Lệnh chạy thực tế**: Docker `gsplat-sim:latest` (`PyTorch 2.4.0`, `CUDA 12.4`, `gsplat==1.5.3`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU 6GB`):
     ```bash
     docker run --gpus all --rm --ipc=host -e TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions -v "$PWD":/workspace -w /workspace gsplat-sim:latest python -u /workspace/Sprint02/train_replica_pilot.py --steps 4000 --num_init 80000
     ```
   - **Tập dữ liệu & Phân chia**: `data/Replica/room0` (RGB-D + Pose, 175 train / 25 held-out test views) và `data/Replica/office0` (RGB-only + Pose, 175 train / 25 held-out test views).
   - **Bằng chứng kiểm chứng trong repo**: Log đầy đủ tại [`./logs/train_replica_pilot.log`](./logs/train_replica_pilot.log), JSON số đo tại [`./logs/pilot_p2_metrics.json`](./logs/pilot_p2_metrics.json), ảnh đối chiếu GT | Render tại [`./logs/room0_full_gt_vs_render.png`](./logs/room0_full_gt_vs_render.png) & [`./logs/office0_full_gt_vs_render.png`](./logs/office0_full_gt_vs_render.png), và 4 mô hình `.ply` thật tại [`./models/`](./models) (`80,000` Gaussians, `5.19 MB`/file).

| Scene (Replica) | Độ phân giải | Khởi tạo | Số bước | Thời gian (s) | Peak VRAM Alloc / Res (MB) | Test PSNR (dB) ↑ | Test SSIM ↑ | File `.ply` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`room0`** | `half-res` (`600×340`) | RGB-D depth | 4,000 | **18.5 s** | `47.0 / 70.0` | **34.68 dB** | **0.9402** | `models/room0_half.ply` (5.19 MB) |
| **`room0`** | `full-res` (`1200×680`) | RGB-D depth | 4,000 | **35.4 s** | `108.5 / 148.0` | **29.80 dB** | **0.8724** | `models/room0.ply` (5.19 MB) |
| **`office0`** | `half-res` (`600×340`) | RGB-only frustum | 4,000 | **18.4 s** | `58.8 / 88.0` | **19.68 dB** | **0.6427** | `models/office0_half.ply` (5.19 MB) |
| **`office0`** | `full-res` (`1200×680`) | RGB-only frustum | 4,000 | **46.7 s** | `126.6 / 182.0` | **19.51 dB** | **0.7076** | `models/office0.ply` (5.19 MB) |

> **Nhận xét kỹ thuật trung thực**: `room0` có kênh depth khởi tạo đám mây điểm chính xác nên hội tụ sắc nét (`34.68 dB` half-res, `29.80 dB` full-res) chỉ trong `18–35 s` với `< 150 MB` VRAM; `office0` trong gói RGB-only chưa có depth/SfM nên khởi tạo ngẫu nhiên theo tia nhìn chỉ đạt `~19.5–19.7 dB` — khẳng định tầm quan trọng của khởi tạo hình học từ depth/COLMAP ở các sprint tiếp theo.

---

## 2. Trạng thái Gate G1 & Definition of Done

- [x] `docs/lit-matrix.csv` (32 bài có `DOI_URL` 100%), `docs/positioning_memo.md`, `docs/RQ_v1.md`
- [x] Dữ liệu thực nghiệm sẵn sàng: Replica (`room0`, `office0`, 5.008 files) & **HM3D-Semantics v0.2 `minival`** (10 scenes, 40 files, 3,384 semantic instances — [`../Sprint01/logs/hm3d_minival_check.log`](../Sprint01/logs/hm3d_minival_check.log))
- [x] Pilot P2: Huấn luyện 3DGS thật trên `room0` & `office0` (`half-res` và `full-res`) trong Docker GPU kèm log, JSON, ảnh render và 4 file `.ply` thật
- [x] Báo cáo chuẩn `docs/reports/S02.md` & script kiểm chứng [`./verify_s02.py`](./verify_s02.py) PASS 100%
- [ ] Buổi review 45 phút với cố vấn & push `git tag s02`
