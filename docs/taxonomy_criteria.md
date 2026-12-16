# TIÊU CHÍ XẾP LỚP NGỮ NGHĨA ĐIỀU HƯỚNG (6-CLASS TAXONOMY CRITERIA)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên**: Đỗ Hoàng Khánh Nam | **Cố vấn**: TS. Huỳnh Võ Trung Dũng
- **Nguồn chuẩn (Single Source of Truth)**: [`docs/taxonomy.yaml`](./taxonomy.yaml)
- **Bảng ánh xạ đầy đủ 101→6 lớp Replica-Dataset v1.0**: [`Sprint04/logs/replica_v1_101_to_6_mapping.csv`](../Sprint04/logs/replica_v1_101_to_6_mapping.csv)

---

## 1. Tiêu chí Xếp lớp Cốt lõi (Classification Criterion)

Phân lớp 6 nhãn điều hướng được định nghĩa theo **chi phí va chạm & hậu quả vật lý đối với robot Unicycle 2D (`r = 0.25 m`, $v \le 1.0\text{ m/s}$)** — kết hợp đồng thời:
1. **Khả năng đi qua (Traversability)** trên mặt phẳng 2D (không leo bậc/cầu thang).
2. **Độ cứng / khả năng biến dạng (Rigidity / Deformability)** khi tiếp xúc.
3. **Độ dễ vỡ / hư hại & giá trị thiệt hại (Fragility / Damage Cost)** nếu robot va quẹt.

Không xếp lớp theo chức năng sử dụng thuần túy (ví dụ: đồ điện gia dụng hạng nặng vỏ thép không dễ vỡ xếp cùng nội thất cứng, không xếp vào đồ dễ vỡ).

---

## 2. Bảng Tiêu chí 6 Lớp Chuẩn

| ID | Tên lớp chuẩn | Tên cũ (alias S03) | Đi qua được? | Trọng số rủi ro $w_k$ | Biên an toàn $m_k$ (m) | Tiêu chí vật lý & Chi phí va chạm | Ví dụ tiêu biểu (Replica v1.0 / HM3D) |
|:---:|:---|:---|:---:|:---:|:---:|:---|:---|
| **`0`** | `floor` | `floor` | Có | `0.00` | `0.00` | Mặt sàn cứng, phẳng, di chuyển tự do không phạt rủi ro. | `floor` *(không gồm `stair`)* |
| **`1`** | `rug` | `rug` | Có | `0.15` | `0.00` | Bề mặt mềm trên sàn đi qua được, có ma sát/gờ nhẹ nên mang trọng số nhỏ. | `rug`, `mat`, `carpet` |
| **`2`** | `wall` | `wall` | Không | `1.00` | `0.15` | Cấu trúc kiến trúc cố định, vật gắn tường không đi qua được hoặc ranh giới mất an toàn cho robot bánh xe 2D. | `wall`, `ceiling`, `door`, `window`, `pillar`, `beam`, `stair`, `picture`, `handrail`, `panel` |
| **`3`** | `furniture` | `furniture` | Không | `0.85` | `0.12` | Vật cản cứng, khối lượng trung bình–lớn, **không dễ vỡ** (va chạm gây dừng/trầy xước nhưng không vỡ mảnh hay hư hại điện tử tinh vi), bao gồm cả thiết bị gia dụng lớn vỏ cứng. | `chair`, `table`, `sofa`, `bed`, `cabinet`, `shelf`, `tv-stand`, `plant-stand`, `wall-cabinet`, `refrigerator`, `major-appliance` |
| **`4`** | `soft_obstacle` | `curtain_plant` | Không | `0.55` | `0.10` | **Vật cản mềm / dễ biến dạng** (vải rèm, mành sọc, đồ vải, cây cảnh): vẫn tránh nhưng hậu quả va quẹt nhẹ nhất trong các vật cản → cho phép đi sát hơn ($m_4 = 0.10\text{ m}$). | `curtain`, `blinds`, `indoor-plant`, `blanket`, `pillow`, `cushion`, `comforter`, `towel`, `cloth`, `clothing`, `set-of-clothing`, `scarf`, `table-runner` |
| **`5`** | `fragile_electronic` | `fragile_electronic` | Không | `1.50` | `0.25` | **Vật dễ vỡ (thủy tinh, gốm, đèn) hoặc thiết bị điện tử nhỏ–trung nhạy cảm/giá trị cao** có nguy cơ đổ vỡ hoặc hư hại lớn khi va quẹt → biên an toàn lớn nhất ($m_5 = 0.25\text{ m}$). | `tv-screen`, `monitor`, `laptop`, `desktop-computer`, `lamp`, `vase`, `bottle`, `cup`, `bowl`, `plate`, `candle`, `clock`, `camera`, `phone`, `tablet`, `sculpture`, `small-appliance`, `microwave` |

---

## 3. Nguồn & Cách chọn Trọng số $w_k$ và Biên an toàn $m_k$

- **Nguồn gốc**: Bộ tham số $w_k = [0.00,\, 0.15,\, 1.00,\, 0.85,\, 0.55,\, 1.50]$ và $m_k = [0.00,\, 0.00,\, 0.15,\, 0.12,\, 0.10,\, 0.25]\text{ m}$ là **tham số khởi tạo tự đặt theo kinh nghiệm kỹ thuật (heuristic design)**, **không trích nguyên văn từ một bài báo cụ thể nào**.
- **Nguyên tắc thiết kế ban đầu**:
  - Giữ đúng thứ tự ưu tiên rủi ro vật lý: $m_5 > m_2 > m_3 > m_4 > m_0 = m_1 = 0$ và $w_5 > w_2 > w_3 > w_4 > w_1 > w_0 = 0$.
  - Chọn độ lớn $m_k$ tương thích với bán kính robot ($r_{\text{robot}} = 0.25\text{ m}$) và độ phân giải lưới (`0.05 m`): biên lớp dễ vỡ $m_5 = 0.25\text{ m}$ (= $1\times r_{\text{robot}}$), cấu trúc cứng $m_2 = 0.15\text{ m}$ (`3` ô lưới), nội thất cứng $m_3 = 0.12\text{ m}$, vật cản mềm $m_4 = 0.10\text{ m}$ (`2` ô lưới).
- **Kế hoạch hiệu chỉnh**: Các giá trị này là mốc khởi điểm cố định cho S03–S05 và sẽ được **phân tích độ nhạy / tinh chỉnh (sensitivity ablation)** ở các sprint sau (S06–S08) khi đánh giá đầy đủ PSSF-E và SSV.

---

## 4. Quyết định Xử lý Các Trường hợp Biên (Edge Cases)

1. **Đổi tên lớp `4`: `curtain_plant` → `soft_obstacle`** *(giữ `legacy_alias: "curtain_plant"` để tương thích ngược log S03/S05)*:
   - Phản ánh đúng bản chất nhóm vật cản mềm/dễ biến dạng gồm rèm/mành (`curtain`, `blinds`), cây cảnh (`indoor-plant`) và đồ vải (`blanket`, `pillow`, `cushion`, `comforter`, `towel`, `clothing`, `scarf`, `table-runner`).
2. **Xem xét lại thiết bị gia dụng lớn (`refrigerator`, `major-appliance`)**:
   - Đã chuyển `refrigerator` và `major-appliance` từ lớp `5 (fragile_electronic)` sang **lớp `3 (furniture)`** vì đây là vật thể nặng, vỏ kim loại cứng, không dễ vỡ hay đổ ngã khi robot 2D va chạm nhẹ (khác với màn hình, đèn bàn, bình gốm).
   - *Kiểm chứng tác động trên dữ liệu thật*: Cả `refrigerator` và `major-appliance` đều có **`0` đối tượng** trong toàn bộ 8 cảnh Replica (`room0..2`, `office0..4`), nên việc chỉnh phân lớp này **không làm thay đổi bất kỳ nhãn hay số đo benchmark Replica nào** đã chạy ở S04.
   - `microwave` và `small-appliance` giữ ở lớp `5` vì kích thước nhỏ/trung, đặt trên kệ/bàn dễ rơi vỡ hoặc có cửa kính.
3. **`stair` → lớp `2 (wall)`**: Robot Unicycle 2D không leo được cầu thang nên không được gán `0 (floor)`.
4. **`picture` / `anonymize_picture` → lớp `2 (wall)`**: Tranh gắn phẳng trên tường, tách khỏi lớp `5` để không làm sai lệch IoU lớp dễ vỡ.
5. **`undefined` / `non-plane` / `other-leaf` → lớp `3 (furniture)`**: Xếp bảo toàn là vật cản cứng không đi qua được để tránh tạo lỗ hổng an toàn.
