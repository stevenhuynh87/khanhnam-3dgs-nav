# Research Questions (RQ Version 1.0)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Sinh viên**: Đỗ Hoàng Khánh Nam
- **Cố vấn hướng dẫn**: TS. Huỳnh Võ Trung Dũng (Steven Huynh)
- **Ngày cập nhật**: 29/11/2026 *(Chuẩn hóa tên metric, mục tiêu giả định và cấu hình phần cứng theo nhận xét Cố vấn)*
- **Mã tài liệu**: `docs/RQ_v1.md` (Gate G1 Deliverable)

> **Lưu ý chung về các ngưỡng mục tiêu (Targets)**: Toàn bộ các con số phần trăm và độ trễ nêu trong các giả thuyết dưới đây (ví dụ: giảm `30%`, `ECE < 5%`, `15–30 ms`, giảm `40%`) là **target giả định ban đầu (chưa có dữ liệu pilot định lượng)** và **sẽ được hiệu chỉnh lại tại mốc Gate G3/G4** sau khi có số đo thực nghiệm trên hệ thống.

---

## Danh Sách 5 Câu Hỏi Nghiên Cứu Chính Thức (RQ1 – RQ5)

### Nhóm câu hỏi cho Bài báo Hội nghị (Conference Paper — $\le$ 6 tháng):

#### RQ1 (Hiệu quả của Trường An toàn Ngữ nghĩa Xác suất — PSSF):
> *"Việc sử dụng biên an toàn động dựa trên phân bố xác suất ngữ nghĩa (kỳ vọng rủi ro và CVaR) trong Trường An toàn Ngữ nghĩa Xác suất (PSSF — Probabilistic Semantic Safety Field) có làm giảm đáng kể tỷ lệ vi phạm an toàn ngữ nghĩa (`SSV`) và tỷ lệ va chạm (`Collision Rate`) so với phương pháp gán nhãn cứng (hard-assignment) khi bản đồ có nhiễu phân lớp hay không?"*
- **Giả thuyết ban đầu**: PSSF giúp giảm $\ge 30\%$ `SSV` / `Collision Rate` trong các kịch bản có độ mập mờ ngữ nghĩa cao mà không làm tăng độ dài quỹ đạo quá $5\%$ *(target giả định, sẽ hiệu chỉnh ở G3/G4)*.
- **Thước đo kiểm chứng (thống nhất với Roadmap)**: `SSV` (Semantic Safety Violation rate, %), `Collision Rate` (%), `SR` (Success Rate, %), `SPL`, `Path Length` (m), `Min Clearance` (m).

#### RQ2 (Vai trò của Hiệu chuẩn Xác suất Ngữ nghĩa — SemCal):
> *"Mô-đun hiệu chuẩn ngữ nghĩa nhẹ `SemCal` có giúp giảm sai số hiệu chuẩn kỳ vọng (`ECE`) trên các hạt Gaussian 3D và cải thiện trực tiếp `SSV` / `Collision Rate` so với xác suất thô chưa hiệu chuẩn hoặc Temperature Scaling hay không?"*
- **Giả thuyết ban đầu**: `SemCal` giúp giảm `ECE` xuống dưới $5\%$ trên tập dữ liệu đánh giá có nhãn ngữ nghĩa Ground-Truth và hạn chế các dự đoán sai mang độ tự tin cao *(target giả định, sẽ hiệu chỉnh ở G3/G4)*.
- **Thước đo kiểm chứng**: `ECE` (%), `Brier Score`, `NLL`, `SSV` (%), `Collision Rate` (%).

#### RQ3 (Khả năng đáp ứng thời gian thực trong Simulation):
> *"Vòng lặp tính toán trường an toàn `PSSF` và giải bài toán tối ưu bậc hai `CBF-QP` trên bản đồ 3DGS có đạt tần số thời gian thực $\ge 20\text{ Hz}$ (độ trễ $P99 \le 50\text{ ms}$) trên **GPU máy chủ của trường** (và đối chiếu với laptop cá nhân) hay không?"*
- **Giả thuyết ban đầu**: Nhờ phân vùng không gian cục bộ (Spatial Hashing / KD-Tree) lọc các Gaussian lân cận robot, độ trễ giải `CBF-QP` đạt khoảng $15\text{–}30\text{ ms}$ ($P99 \le 50\text{ ms}$) *(target giả định, sẽ hiệu chỉnh ở G3/G4)*.
- **Xác nhận phần cứng (theo yêu cầu Gate G1)**:
  - GPU `NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM)` đang dùng ở S01–S02 là **máy tính cá nhân của sinh viên**, **không phải GPU máy chủ của trường**.
  - Cần bổ sung số đo thực tế trên **GPU của trường** ngay khi được cấp quyền truy cập để hoàn tất đầy đủ tiêu chí phần cứng của Gate G1 / RQ3.
- **Thước đo kiểm chứng**: `Latency P50 / P95 / P99` (ms), Tần số điều khiển (Hz), `Peak VRAM` (MB).

---

### Nhóm câu hỏi mở rộng cho Bài báo Tạp chí (Journal Paper — $\le$ 12 tháng):

#### RQ4 (Độ bền vững với Trễ quan sát và Độ cũ của bản đồ — LA-PSSF):
> *"Biên an toàn bù trễ (Latency-Aware PSSF) có bảo đảm tính bất biến tập an toàn (Forward Invariance) khi bản đồ 3DGS bị trễ cập nhật thời gian $\tau$ hay không?"*
- **Giả thuyết ban đầu**: Bổ sung số hạng bù sai số tích lũy theo độ trễ $\tau$ giúp duy trì `Collision Rate = 0%` và giảm `SSV` ở mức trễ cảm biến tới $200\text{ ms}$ *(target giả định, sẽ hiệu chỉnh ở G3/G4)*.
- **Thước đo kiểm chứng**: `SSV` (%), `Collision Rate` (%), `Min Clearance` dưới độ trễ $\tau$.

#### RQ5 (Tối ưu tốc độ tái lập quỹ đạo bằng Heuristic Học được — RiskHeur):
> *"Hàm heuristic học được tích hợp kênh rủi ro ngữ nghĩa (`RiskHeur`) có làm giảm số lượng nút duyệt trong thuật toán A\* khi tái lập quỹ đạo mà không làm tăng `SSV` / `Collision Rate` so với TransPath hay không?"*
- **Giả thuyết ban đầu**: `RiskHeur` giảm $\ge 40\%$ số nút mở rộng (`Expanded Nodes`) trong môi trường phức tạp *(target giả định, sẽ hiệu chỉnh ở G3/G4)*.
- **Thước đo kiểm chứng**: `Expanded Nodes`, `Suboptimality Gap`, `Replanning Latency` (ms), `SSV` (%), `Collision Rate` (%).
