# ĐỊNH NGHĨA CHỈ SỐ ĐÁNH GIÁ ĐIỀU HƯỚNG & SSV (SEMANTIC SAFETY VIOLATION)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên**: Đỗ Hoàng Khánh Nam | **Cố vấn**: TS. Huỳnh Võ Trung Dũng
- **Mã nguồn cài đặt chuẩn**: [`Sprint06/src/metrics.py`](../Sprint06/src/metrics.py)
- **Taxonomy chuẩn**: [`docs/taxonomy.yaml`](./taxonomy.yaml)

---

## 1. Các Chỉ số Hình học & Hiệu quả Quỹ đạo (S03–S06)

Cho một tập $M$ episode; ở mỗi episode $e$, robot Unicycle có bán kính $r_{\text{robot}} = 0.25\text{ m}$ di chuyển theo quỹ đạo rời rạc $\tau_e = \{p_0, p_1, \dots, p_{T_e-1}\} \subset \mathbb{R}^2$ với chiều dài thực $L_e = \sum_{t=1}^{T_e-1} \|p_t - p_{t-1}\|_2$ và đường đi ngắn nhất geodesic liên tục $L_e^*$ (tính trên vùng tự do `sdf > 0.25 m` của SDF GT 2D, rút gọn tầm nhìn thẳng và cắt tại biên vùng đích `goal_tolerance = 0.25 m`; lưu ý các bộ lập kế hoạch lưới B1/B3 nở vật cản `0.30 m = 0.25 m + 0.05 m` lề an toàn).

1. **Collision Step & `violation_rate_pct` (chỉ số hình học từ S03/S04)**:
   Gọi $d_{\text{SDF}}(p_t)$ là khoảng cách Euclidean từ tâm robot $p_t$ tới bề mặt vật cản gần nhất trong `CollisionGT`. Bước $t$ bị xem là vi phạm va chạm hình học khi khoảng hở $c(p_t) = d_{\text{SDF}}(p_t) - r_{\text{robot}} < 0$:
   $$\text{violation\_rate\_pct}(e) = \frac{100}{T_e} \sum_{t=0}^{T_e-1} \mathbb{I}\!\left[d_{\text{SDF}}(p_t) < r_{\text{robot}}\right]$$
2. **Success Rate (SR)**:
   $$S_e = \mathbb{I}\!\left[\|p_{T_e-1} - g_e\|_2 \le r_{\text{goal}}\ \land\ \min_t c(p_t) \ge 0\right], \qquad \text{SR} = \frac{100}{M} \sum_{e=1}^M S_e$$
3. **SPL** (*Anderson et al., 2018*):
   $$\text{SPL} = \frac{1}{M} \sum_{e=1}^M S_e \cdot \frac{L_e^*}{\max(L_e,\, L_e^*)}$$
4. **Collision Rate (CR)**: tỷ lệ phần trăm episode có ít nhất một bước va chạm hình học ($\text{CR} = \frac{100}{M}\sum_{e=1}^M \mathbb{I}[\text{collision\_steps}(e) > 0]$).

---

## 2. Định nghĩa SSV — Semantic Safety Violation (Mục 13 Roadmap)

Trong điều hướng ngữ nghĩa an toàn, không phải mọi vật cản đều có mức độ nguy hiểm như nhau: va quẹt vật cản mềm (`4: soft_obstacle`, alias S03 `curtain_plant`) khác hoàn toàn với xâm phạm vùng an toàn của đồ điện tử / đồ dễ vỡ (`5: fragile_electronic`). Theo [`docs/taxonomy.yaml`](./taxonomy.yaml) và [`docs/taxonomy_criteria.md`](./taxonomy_criteria.md), mỗi lớp ngữ nghĩa $k \in \{0, \dots, 5\}$ có biên an toàn $m_k$ và trọng số rủi ro $w_k$:

| Class ID | Tên lớp | Biên an toàn $m_k$ (m) | Trọng số rủi ro $w_k$ | Ý nghĩa SSV |
|:---:|:---|:---:|:---:|:---|
| `0` | `floor` | `0.00` | `0.00` | Đi được (không tính SSV) |
| `1` | `rug` | `0.00` | `0.15` | Đi được (không tính SSV) |
| `2` | `wall` | `0.15` | `1.00` | Vật cản cứng cấu trúc |
| `3` | `furniture` | `0.12` | `0.85` | Vật cản cứng nội thất & thiết bị nặng |
| `4` | `soft_obstacle` *(alias `curtain_plant`)* | `0.10` | `0.55` | Vật cản mềm/dễ biến dạng (cho phép đi sát hơn) |
| `5` | `fragile_electronic` | `0.25` | `1.50` | Vật cản nhạy cảm / dễ vỡ (phạt nặng nhất) |

*(Ghi chú nguồn tham số: $m_k$ và $w_k$ là tham số khởi tạo tự đặt theo kinh nghiệm kỹ thuật, giữ thứ tự rủi ro vật lý và tương thích lưới `0.05 m` / $r_{\text{robot}} = 0.25\text{ m}$; sẽ phân tích độ nhạy và tinh chỉnh ở S06–S08 — xem [`docs/taxonomy_criteria.md`](./taxonomy_criteria.md).)*

Gọi $d_k(p_t)$ là khoảng cách từ tâm robot $p_t$ tới vật cản GT gần nhất thuộc lớp $k \in \{2, 3, 4, 5\}$:

1. **SSV Rate (`ssv_rate_pct`) — Tỷ lệ bước vi phạm biên an toàn ngữ nghĩa**:
   $$\text{SSV}_{\text{step}}(t) = \mathbb{I}\!\left[\exists\, k \in \{2, 3, 4, 5\}:\ d_k(p_t) < r_{\text{robot}} + m_k\right]$$
   $$\text{ssv\_rate\_pct}(e) = \frac{100}{T_e} \sum_{t=0}^{T_e-1} \text{SSV}_{\text{step}}(t)$$
2. **SSV Weighted Score (`ssv_weighted`) — Điểm rủi ro ngữ nghĩa có trọng số**:
   $$\text{ssv\_weighted}(e) = \frac{1}{T_e} \sum_{t=0}^{T_e-1} \sum_{k \in \{2,3,4,5\}} w_k \cdot \max\!\left(0,\ \frac{(r_{\text{robot}} + m_k) - d_k(p_t)}{m_k}\right)$$
3. **SSV Fragile Rate (`ssv_fragile_pct`)**: tỷ lệ bước xâm phạm riêng vùng biên an toàn $r_{\text{robot}} + m_5 = 0.50\text{ m}$ quanh lớp `5 (fragile_electronic)`.

---

## 3. Quan hệ giữa `violation_rate_pct` (S04) và `SSV` (S06)

- **Trường hợp suy biến**: Khi đặt toàn bộ biên ngữ nghĩa $m_k = 0$ ($\forall k \in \{2,3,4,5\}$), điều kiện $d_k(p_t) < r_{\text{robot}} + 0$ trùng khớp hoàn toàn với $d_{\text{SDF}}(p_t) < r_{\text{robot}}$, tức **`ssv_rate_pct` suy biến chính xác về `violation_rate_pct` của S04**.
- **Tính chặt hơn**: Do $m_k > 0$ cho mọi lớp vật cản $k \in \{2,3,4,5\}$, ta luôn có bất đẳng thức:
  $$\text{violation\_rate\_pct}(e) \le \text{ssv\_rate\_pct}(e)$$
  Một bộ lập kế hoạch hình học thuần túy (như B1 hoặc B5) có thể đạt `violation_rate_pct = 0%` (không chạm vật cản), nhưng vẫn có `ssv_rate_pct > 0%` và `ssv_fragile_pct > 0%` nếu đi quá sát đồ dễ vỡ (`< 0.50 m`). Ngược lại, **PSSF-E** chủ động giữ lề $m_k$ theo từng lớp để đồng thời giảm cả `violation_rate_pct` lẫn `ssv_rate_pct` / `ssv_fragile_pct`.
