# Positioning Memo: Định Vị Đề Tài & Phân Tích Khoảng Trống Nghiên Cứu

- **Đề tài**: Semantic 3DGS Real-time Path Planning (Điều hướng thời gian thực an toàn trên bản đồ 3D Gaussian Splatting ngữ nghĩa)
- **Học viên**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Ngày cập nhật**: 29/11/2026 *(Chỉnh sửa theo nhận xét của Cố vấn trên Issue #2)*
- **Mục tiêu tài liệu**: Đối chiếu định vị khoa học của Đóng góp **C1 (PSSF)** và **C2 (SemCal)** so với các công trình liên quan đã công bố, phục vụ buổi đánh giá **Gate G1 (Research & Novelty)**.

---

## 1. Tóm tắt Hướng Đóng góp Dự kiến của Đề tài

Đề tài tập trung vào bài toán: **Làm thế nào để robot di chuyển an toàn trong môi trường trong nhà phức tạp dựa trên bản đồ 3D Gaussian Splatting (3DGS) mang nhãn ngữ nghĩa có sai số và bất định phân lớp?**

Hai đóng góp chính dự kiến triển khai (chưa có kết quả thực nghiệm ở giai đoạn G1; sẽ xây dựng và kiểm chứng tại S05–S09):
- **Đóng góp C1 — PSSF (Probabilistic Semantic Safety Field)**: Trường an toàn ngữ nghĩa xác suất kết hợp ràng buộc Control Barrier Function (CBF-QP) tích hợp phân bố xác suất nhãn lớp trên từng hạt Gaussian. Thay vì gán nhãn cứng nhị phân, PSSF hướng tới tính toán biên an toàn thích ứng theo kỳ vọng rủi ro và rủi ro đuôi (CVaR).
- **Đóng góp C2 — SemCal (Semantic Confidence Calibration)**: Mô-đun hiệu chuẩn độ tin cậy ngữ nghĩa gọn nhẹ (dự kiến triển khai ở Sprint S06–S07) nhằm giảm sai số hiệu chuẩn (ECE) và hạn chế hiện tượng tự tin thái quá (overconfidence) của xác suất ngữ nghĩa nâng từ ảnh 2D lên 3D Gaussian.

---

## 2. Nhật Ký Tra Cứu Tài Liệu (Search Log)

Đánh giá khoảng trống nghiên cứu dựa trên lượt tra cứu có hệ thống gần nhất vào ngày **25/11/2026**:

| Ngày tra cứu | Nguồn cơ sở dữ liệu | Chuỗi truy vấn (Queries) | Số bài sàng lọc | Kết quả chính ghi nhận |
| :---: | :--- | :--- | :---: | :--- |
| 25/11/2026 | arXiv (`cs.RO`, `cs.CV`), Google Scholar | `"3D Gaussian Splatting" AND ("safe navigation" OR "control barrier function")` | 48 | `Splat-Nav`, `SAFER-Splat`, `SemSafe-3DGS` (`2609.19330`), `FOCI` |
| 25/11/2026 | arXiv, IEEE Xplore, OpenReview | `"semantic" AND "Gaussian Splatting" AND "uncertainty" AND ("path planning" OR "navigation")` | 35 | `Uncertainty-Aware Gaussian Map` (`2605.26503`), `LiftNav` (`2605.31376`), `Splatblox` (`2511.18525`) |
| 25/11/2026 | Google Scholar, arXiv | `"confidence calibration" AND "semantic" AND "Gaussian Splatting" AND "safety"` | 19 | **Chưa ghi nhận** công trình kết hợp trực tiếp semantic calibration với probabilistic semantic CBF trên 3DGS |

*Ghi chú phạm vi:* Kết luận khoảng trống dưới đây mang tính **chưa thấy công trình trùng lặp trực tiếp trong lượt tra cứu ngày 25/11/2026** trên các nguồn nêu trên (không khẳng định tuyệt đối ngoài phạm vi tra cứu).

---

## 3. Ma trận So sánh với Các Công trình Gần nhất

| Tiêu chí so sánh | Splat-Nav<br>(IEEE T-RO 2025) | SAFER-Splat<br>(IEEE ICRA 2025) | Uncertainty-Aware GS<br>(arXiv:2605.26503*) | SemSafe-3DGS<br>(arXiv:2609.19330v1) | **Đề xuất dự kiến<br>(PSSF + SemCal)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Biểu diễn bản đồ** | 3DGS hình học | 3DGS hình học | Semantic 3DGS | Semantic 3DGS | **Semantic 3DGS** |
| **Thông tin ngữ nghĩa** | Có (hỗ trợ mục tiêu ngữ nghĩa/ngôn ngữ ở tầng planning; hành lang an toàn thuần hình học) | Không (chỉ đo khoảng cách ellipsoid) | Có (nhúng đặc trưng ngữ nghĩa) | Có (gán lớp rủi ro theo nhãn ngữ nghĩa) | **Có (phân bố xác suất phân lớp trên từng Gaussian)** |
| **Mô hình hóa bất định** | Không | Không | Hình học, ngữ nghĩa & diện mạo | Bất định hình học vị trí/hiệp phương sai (`AV@R`) | **Bất định phân lớp ngữ nghĩa (Semantic Uncertainty)** |
| **Hiệu chuẩn xác suất** | Không | Không | Không | Không | **Dự kiến: SemCal (S06–S07)** |
| **Cơ chế bảo đảm an toàn** | Hành lang an toàn (Safe Flight Corridor) | CBF-QP hình học | Value map cho chọn góc nhìn VLN | CBF-QP với trọng số lớp rủi ro | **CBF-QP xác suất trên trường PSSF & CVaR** |
| **Đánh giá lan truyền lỗi 2D** | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá | **Dự kiến đánh giá tác động lỗi segmentation 2D** |

*\*Ghi chú:* Bản PDF của `Uncertainty-Aware Gaussian Map for Vision-Language Navigation` (*Gao et al.*, `arXiv:2605.26503v1`, 26/05/2026) ghi tiêu đề *"Published as a conference paper at ICLR 2026"*; thông tin venue ICLR 2026 hiện **chưa xác nhận độc lập trên trang arXiv**.

---

## 4. Phân tích Khác biệt Đối với Từng Công trình Gần nhất

### 4.1. So với SemSafe-3DGS (`arXiv:2609.19330v1` — Đối thủ gần nhất)
- **Thông tin đối chiếu từ PDF gốc**: Amirhossein Mollaei Khass, Athanasios Cosse, Nader Motee (*Department of Mechanical Engineering and Mechanics, Lehigh University*, `{ammb23,asc425,motee}@lehigh.edu`), [arXiv:2609.19330v1 \[cs.RO\]](https://arxiv.org/abs/2609.19330), ngày công bố `16 Sep 2026`.
- **Điểm tương đồng**: Cùng sử dụng bản đồ Semantic 3DGS và cơ chế Control Barrier Function (CBF-QP) kết hợp kiểm soát rủi ro ngữ nghĩa.
- **Khác biệt định hướng nghiên cứu**:
  1. Theo trang tóm tắt (abstract) và Phần III–IV của `SemSafe-3DGS`, công trình này mô hình hóa **bất định hình học** (qua `AV@R` trên khoảng cách) và nhân trọng số rủi ro theo lớp ngữ nghĩa gán sẵn (nhãn chưa khớp gán `unknown`), **chưa hiệu chuẩn phân bố xác suất phân lớp ngữ nghĩa** từ mạng phân đoạn 2D.
  2. Hướng đề xuất của đề tài tập trung vào **bất định phân lớp ngữ nghĩa đã hiệu chuẩn** (dự kiến xây dựng mô-đun `SemCal` ở S06–S07) và đưa vào trường an toàn xác suất `PSSF`.

### 4.2. So với Splat-Nav (IEEE T-RO 2025) và SAFER-Splat (IEEE ICRA 2025)
- `Splat-Nav` có hỗ trợ truy vấn mục tiêu ngữ nghĩa/ngôn ngữ ở bước định vị mục tiêu, nhưng lớp bảo đảm an toàn va chạm (Safe Flight Corridor) vẫn xử lý thuần hình học; `SAFER-Splat` dùng CBF-QP hình học cứng không phân biệt mức độ rủi ro giữa các lớp vật thể.
- Đề tài hướng tới phân biệt biên an toàn động theo ngữ cảnh rủi ro lớp (vật mềm như rèm/cây so với vật cứng/dễ vỡ).

### 4.3. So với Uncertainty-Aware Gaussian Map (`arXiv:2605.26503`)
- Công trình của *Gao et al.* ước lượng bất định hình học, ngữ nghĩa và diện mạo để xây dựng 3D Value Map phục vụ bài toán **Vision-Language Navigation (VLN)** (chọn waypoint theo chỉ dẫn ngôn ngữ), chưa xây dựng hàm rào điều khiển động học tránh va chạm (CBF) hay phân tích an toàn va chạm theo rủi ro lớp.

---

## 5. Ghi chú cho Buổi Đánh giá Gate G1

- **Trạng thái bằng chứng hiện tại**: Trong lượt tra cứu ngày `25/11/2026`, chưa ghi nhận công trình trùng lặp trực tiếp với tổ hợp **PSSF (C1) + SemCal (C2)**; hiệu quả thực tế của `SemCal` và `PSSF` sẽ được kiểm chứng định lượng ở các Sprint S05–S09.
- **Thẩm quyền quyết định Gate G1**: Quyết định phê duyệt nhánh thực hiện (**Plan A** hay chuyển sang **Plan B**) thuộc thẩm quyền đánh giá của **Cố vấn hướng dẫn (TS. Huỳnh Võ Trung Dũng)** tại buổi review Gate G1.
