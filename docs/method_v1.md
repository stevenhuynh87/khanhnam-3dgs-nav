# METHOD v1: MULTI-VIEW SEMANTIC LIFTING & PROBABILISTIC SEMANTIC SAFETY FIELD (PSSF v1)

- **Đề tài**: Semantic 3DGS Real-time Path Planning
- **Học viên**: Đỗ Hoàng Khánh Nam | **Cố vấn**: TS. Huỳnh Võ Trung Dũng
- **Phiên bản**: `v1.0` (Sprint S05 — Gate G2 Prototype, cập nhật 13/12/2026 theo nhãn thật 6 lớp Replica-Dataset v1.0)
- **Mã nguồn chuẩn**: [`Sprint05/src/`](../Sprint05/src/)

---

## 1. Biểu diễn 3D Gaussian Splatting & Chiếu Ellipsoid 2D

Mỗi hạt 3D Gaussian $i \in \{1, \dots, N\}$ có tâm $\mu_i \in \mathbb{R}^3$, độ mờ $o_i \in (0, 1)$, tỉ lệ $s_i = (s_{ix}, s_{iy}, s_{iz}) > 0$ và quaternion đơn vị $q_i \in \mathbb{R}^4$ tương ứng ma trận xoay $R_i = R(q_i) \in SO(3)$. Hiệp phương sai 3D là $\Sigma_i = R_i \operatorname{diag}(s_i^2) R_i^\top$.

Với điều hướng phẳng của robot Unicycle ($r_{\text{robot}} = 0.25\text{ m}$), ta lọc các hạt nằm trong lát cắt thân robot theo độ cao tương đối $z_{\text{rel},i} = \mu_{iz} - (a \mu_{ix} + b \mu_{iy} + c) \in [0.15, 1.30]\text{ m}$ (hỗ trợ cả mặt sàn ngang lẫn mặt sàn nghiêng như `room2`) và $o_i > 0.20$. Hình chiếu hiệp phương sai xuống mặt phẳng XY là $\Sigma_{i,2D} = \Sigma_i[:2, :2] \in \mathbb{S}_{++}^2$ (giới hạn trị riêng trong $[s_{\min}^2, s_{\max}^2] = [0.008^2, 0.06^2]$ để đảm bảo ổn định số học và tránh phồng quá mức các hạt phẳng dọc tường).

### Khoảng cách Ellipsoid có dấu khả vi (`ellipsoid_dist.py`)
Đặt $Q_i = \Sigma_{i,2D}^{-1}$, $\Delta_i = p - \mu_{i,2D}$ với $p = [x, y]^\top \in \mathbb{R}^2$, và hằng số làm trơn $\varepsilon = 10^{-6}$:

$$\rho_i(p) = \sqrt{\|\Delta_i\|_2^2 + \varepsilon^2}, \qquad m_i(p) = \sqrt{\Delta_i^\top Q_i \Delta_i + \varepsilon^2}$$

$$d_{\text{ellip},i}(p) = \rho_i(p)\left(1 - \frac{1}{m_i(p)}\right)$$

- **Tính chất hình học**: $d_{\text{ellip},i}(p) = 0$ trên biên ellipsoid $1\sigma$ ($m_i = 1$), âm bên trong ($m_i < 1$) và dương bên ngoài ($m_i > 1$, đơn vị mét).
- **Gradient giải tích chính xác**:

$$\nabla_p d_{\text{ellip},i}(p) = \left(1 - \frac{1}{m_i(p)}\right)\frac{\Delta_i}{\rho_i(p)} + \frac{\rho_i(p)}{m_i(p)^3}\, Q_i \Delta_i$$

---

## 2. Multi-View Soft-Probability Semantic Lifting (`lift.py`)

Thay vì bỏ phiếu nhãn cứng (dễ gãy dưới nhiễu phân đoạn 2D), mỗi hạt Gaussian $i$ tích lũy tham số phân bố **Dirichlet** $\alpha_i = (\alpha_i^{(0)}, \dots, \alpha_i^{(K-1)}) \in \mathbb{R}_{>0}^K$ ($K = 6$ lớp theo [`docs/taxonomy.yaml`](./taxonomy.yaml)) từ tập khung nhìn 2D $\mathcal{V}(i)$ thỏa điều kiện nhất quán độ sâu $|z_{\text{cam},i,v} - D_v(u_{i,v})| \le \tau_d$:

$$\alpha_i^{(k)} = \alpha_0 + \sum_{v \in \mathcal{V}(i)} w_{i,v}\, P_v(k \mid u_{i,v}), \qquad w_{i,v} = o_i \exp\!\left(-\frac{|z_{\text{cam},i,v} - D_v(u_{i,v})|}{0.15}\right)$$

Từ $\alpha_i$ với tổng bằng chứng $S_i = \sum_{c=0}^{K-1} \alpha_i^{(c)}$, ta suy ra phân bố hậu nghiệm và **độ bất định nhận thức (epistemic uncertainty)**:

$$p_i^{(k)} = \frac{\alpha_i^{(k)}}{S_i}, \qquad u_i = \frac{K}{S_i} \in (0, 1]$$

*(Ở Sprint S06, mô-đun **SemCal v0** triển khai bộ hiệu chuẩn **MLP + Cross-Entropy (CE)** nhằm giảm ECE so với bỏ phiếu nhãn cứng hướng tới target giả định trong `RQ_v1.md`; phần hiệu chuẩn **Evidential / Dirichlet** thuộc phạm vi Sprint S07.)*

---

## 3. Trường An toàn Ngữ nghĩa Xác suất — PSSF v1 (`pssf.py`, `spatial_hash.py`)

Với vectơ trọng số rủi ro $w = [0.00, 0.15, 1.00, 0.85, 0.55, 1.50]$ và biên an toàn $m = [0.00, 0.00, 0.15, 0.12, 0.10, 0.25]\text{ m}$ từ `docs/taxonomy.yaml`, mỗi hạt Gaussian $i$ mang:

$$\bar{w}_i = \sum_{k=0}^{K-1} p_i^{(k)} w_k, \qquad \bar{m}_i = \sum_{k=0}^{K-1} p_i^{(k)} m_k + \beta_u\, u_i\, m_{\max}$$

$$h_i(p) = d_{\text{ellip},i}(p) - r_{\text{robot}} - \bar{m}_i$$

Sử dụng bảng băm không gian 2D `SpatialHash2D` (ô lưới `0.50 m`, truy vấn $O(1)$ cục bộ trong bán kính $R_q = 1.50\text{ m}$) để lấy tập lân cận $\mathcal{N}(p)$ có $\bar{w}_i \ge 0.20$, trường an toàn trơn **PSSF v1** được định nghĩa bằng Log-Sum-Exp có trọng số rủi ro ($\kappa = 12.0$):

$$h_{\text{PSSF}}(p) = -\frac{1}{\kappa} \log \left( \sum_{i \in \mathcal{N}(p)} \bar{w}_i \exp\!\left(-\kappa\, h_i(p)\right) \right)$$

Gradient giải tích của $h_{\text{PSSF}}(p)$ là tổ hợp lồi softmax của các gradient ellipsoid thành phần:

$$\omega_i(p) = \frac{\bar{w}_i \exp(-\kappa h_i(p))}{\sum_{j \in \mathcal{N}(p)} \bar{w}_j \exp(-\kappa h_j(p))}, \qquad \nabla_p h_{\text{PSSF}}(p) = \sum_{i \in \mathcal{N}(p)} \omega_i(p)\, \nabla_p d_{\text{ellip},i}(p)$$

---

## 4. Bộ lọc An toàn PSSF-CBF-QP (20 Hz)

Áp dụng điểm điều khiển tịnh tiến $p_{\text{ctrl}} = [x + l\cos\theta,\, y + l\sin\theta]^\top$ ($l = 0.05\text{ m}$) với Jacobian $J(\theta) = \begin{bmatrix}\cos\theta & -l\sin\theta \\ \sin\theta & l\cos\theta\end{bmatrix}$, bộ điều khiển PSSF-CBF-QP chỉ cần **một ràng buộc rào cản trơn duy nhất**:

$$\min_{v, \omega, s \ge 0} \frac{1}{2}\Big((v - v_{\text{nom}})^2 + w_\omega(\omega - \omega_{\text{nom}})^2 + \rho s^2\Big)$$

$$\text{s.t.}\quad \nabla_p h_{\text{PSSF}}(p_{\text{ctrl}})^\top J(\theta) \begin{bmatrix} v \\ \omega \end{bmatrix} + \gamma\, h_{\text{PSSF}}(p_{\text{ctrl}}) + s \ge 0, \quad v \in [-0.3, 1.0],\ \omega \in [-2.0, 2.0]$$

Giải trực tiếp bằng `OSQP` (dự phòng `SLSQP`), riêng bước `PSSF_CBF_QP_Step` đạt độ trễ **P50 = 1.14–1.69 ms** (P99 $\le 2.34\text{ ms}$, trích [`results/S05/latency.csv`](../results/S05/latency.csv) trên CPU `.venv`). Tổng độ trễ thời gian thực $T_{\text{total}} = T_{\text{semantic}} + T_{\text{3DGS}} + T_{\text{planning}}$ cho Gate G3 được đo tách từng thành phần tại [`results/S06/e6_pilot.csv`](../results/S06/e6_pilot.csv) (đã đồng bộ cùng đợt cập nhật S05 sau tag `s04`).
