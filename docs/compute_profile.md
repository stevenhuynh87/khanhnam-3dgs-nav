# Compute profile (Sprint S01)

- **Ngày đo**: 06/11/2026 – 08/11/2026 *(Cập nhật cấu hình CPU & phiên bản gsplat: 22/11/2026)*
- **Người thực hiện**: Đỗ Hoàng Khánh Nam
- **Người hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Đề tài**: Semantic 3DGS Real-time Path Planning · Sprint S01

---

## 1. Phần cứng (Máy tính cá nhân của sinh viên — chưa đo trên GPU trường)

- **Phân loại máy**: **Laptop cá nhân của sinh viên** *(không phải GPU máy chủ của trường; sẽ đo bổ sung trên GPU trường ngay khi được cấp quyền SSH/Docker để hoàn tất tiêu chí phần cứng của Gate G1)*.
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU × 1
  - VRAM: 6.00 GB GDDR6 (6,141 MiB)
  - Kiến trúc: Ada Lovelace
  - Compute Capability: `sm_89`
- **Driver NVIDIA**: Phiên bản `621.01` (WDDM 3.2, CUDA UMD 13.5, `nvidia-smi` 620.70.03)
- **CPU**: `13th Gen Intel(R) Core(TM) i7-13620H` (16 logical processors)
- **RAM hệ thống**: 16.0 GB
- **Ổ đĩa trống**:
  - Ổ `D:\`: 418.42 GB trống (nơi đặt project, cache và dataset)
  - Ổ `C:\`: 193.21 GB trống
- **Cơ chế chia sẻ GPU**: Dedicated (chạy cục bộ trực tiếp trên GPU máy trạm qua Docker container).

---

## 2. Phần mềm & Môi trường Container

- **Docker**: Docker Desktop 4.98.0 / Docker Engine 29.9.2
- **NVIDIA Container Toolkit / Runtime**: `nvidia` (WSL2 backend)
- **Base Image**: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel`
- **PyTorch (trong container)**: `2.4.0`
- **CUDA Runtime (trong container)**: `12.4` (`nvcc 12.4.131`)
- **cuDNN**: `9.1.0`
- **gsplat (đã ghim phiên bản)**:
  - Trong [`Sprint01/docker/Dockerfile`](../Sprint01/docker/Dockerfile) & container `gsplat-sim:latest`: **`gsplat==1.5.3`** (xác minh trong [`Sprint01/logs/gpu_container_check.log`](../Sprint01/logs/gpu_container_check.log))
  - Mã nguồn local tham chiếu (`gsplat/version.py`): **`gsplat 1.6.0`**
- **Cấu hình kiến trúc CUDA (`TORCH_CUDA_ARCH_LIST`)**: `8.9`
- **Cache thư viện mở rộng (`TORCH_EXTENSIONS_DIR`)**: `/workspace/.cache/torch_extensions`

---

## 3. Bảng kết quả đo lường thực tế

> **Quy tắc**: Chỉ ghi các số liệu đã đo thực tế trên hệ thống. Ô nào chưa đo ghi rõ "Chưa đo" kèm lý do.

| Thử nghiệm | Lệnh thực thi | Thời gian chạy | VRAM đỉnh | Ghi chú & Đánh giá |
|:---|:---|:---|:---|:---|
| **Smoke test rasterization** | `python Sprint01/scripts/smoke_test_gsplat.py` | Lần đầu: 0.63 s<br>20 lần sau: **1.8 ms/frame** (~555 FPS) | ~19.3 MB | **PASS**. Render 1000 Gaussians ra độ phân giải 320×240 kèm 4 kênh RGB+ED thành công ([`smoke_test.log`](../Sprint01/logs/smoke_test.log)). |
| **Image fitting (50k Gaussians)** | `python Sprint01/docker/test_simulation.py` | **1.16 s** (~129.4 FPS cho 150 bước Adam) | **19.3 MB** | Loss giảm từ 0.16681 xuống 0.00254. |
| **Image fitting (Official gsplat)** | `python gsplat/.../examples/image_fitting.py --num_points 2000 --iterations 1000` | Rasterization: 0.842 s<br>Backward: 1.156 s<br>(Tổng ~2.10 s) | 45.0 MB | **PASS**. Loss giảm từ 0.04128 xuống 0.00028, PSNR **35.53 dB** (`Sprint01/logs/image_fitting.log`). |
| **Train scene Garden (Mip-NeRF 360)** | `python simple_trainer.py default ...` | *Chưa đo* | - | Chưa tải bộ Mip-NeRF 360 (~12 GB) để ưu tiên băng thông và dung lượng cho Replica Dataset. |

---

## 4. Các vấn đề kỹ thuật phát sinh và cách giải quyết

1. **Lỗi `"WARNING: The NVIDIA Driver was not detected"` khi nhấn Run trên Docker Desktop**: Cấu hình `"default-runtime": "nvidia"` trong `daemon.json` và khởi động lại Docker service.
2. **Container tự tắt ngay (`Exited 0`) khi chạy nền**: Dùng `entrypoint.sh` giữ container sống ở cổng `8080`.
3. **Trễ JIT compile lần đầu (~80 s)**: Mount `TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions` ra host để tái sử dụng `gsplat_cuda.so`.
