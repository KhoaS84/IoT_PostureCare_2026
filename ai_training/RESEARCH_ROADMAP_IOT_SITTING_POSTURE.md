# PHẦN 4: TỔNG HỢP NGHIÊN CỨU & MÔ HÌNH AI NHẬN DIỆN TƯ THẾ NGỒI

> **Phụ trách:** Lê Văn Quang (`102220035`) + Võ Quốc Hiếu (`102220017`)  
> **Cập nhật:** `2026-12-05` — Tài liệu tóm gọn toàn bộ nền tảng học thuật, 3 nhánh mô hình AI đã huấn luyện/kiểm chứng, bộ hợp nhất hình học thân trên và máy trạng thái chống báo giả. *(Định vị đường dẫn tự động qua `project_paths.py`).*

---

## 1. 4 Trụ cột Bài báo Nền tảng (`papers/`)

| Trụ cột | Bài báo tiêu biểu | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **1. Trích xuất 3D Keypoint** | **Bazarevsky et al. (2020)** — *BlazePose* (`arXiv:2006.10204`) | Nền tảng MediaPipe Pose xuất 3D World Landmarks (đơn vị mét, gốc tại trung điểm hông) chạy CPU ARM64 |
| **2. Bất biến góc nhìn** | **Zhang et al. (TPAMI 2019)** & **KeypointNet (2025)** | Cơ sở tăng cường xoay đa góc 3D (**MVS**) và chuẩn hóa hệ trục thân người khử góc xoay `Yaw` |
| **3. Phân loại nhẹ & LOSO** | **Liu et al. (2024 — KAN)** & **Carneros-Prado et al. (IEEE Access 2024)** | Cung cấp bộ dữ liệu mở `MultiPosture (Zenodo 14230872, 4.794 mẫu, 13 người)` với 5 lớp thân trên chuẩn ISO 11226 (`TUP, TLF, TLB, TLL, TLR`) |
| **4. Công thái học & Side-View** | **ISO 11226:2000**, **Estrada et al. (2023)**, **ALIGN (2026)** | Ngưỡng góc cổ/thân trên, cơ sở lọc thời gian `Grace ≥ 3–5s` chống báo giả và pipeline 3 điểm Đầu–Vai–Hông |

---

## 2. 3 Nhánh Mô hình AI Đã Triển khai & Đối chuẩn

| Nhánh AI | Mã nguồn & Trọng số | Đầu vào & Số lớp | Độ chính xác kiểm chứng | Tốc độ trên RPi 5 | Vai trò hiện tại |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **1. 25-Keypoint Multi-View ML** *(Nhánh chính chạy mặc định)* | `src_direction1_ml75/` $\to$ `models/weight_multiview/` (`xgboost`, `svm`, `rf`, `vote`) | **25 khớp thân trên + tay (`0..24` = 75 tọa độ)**, tăng cường 13 góc `yaw ∈ [-90°..+90°]` (`49.842` mẫu) — **5 lớp** | Trên `data.csv` 5 góc (`0°..90°`): `SVM 94.2%–95.5%`, `RF 93.2%–99.5%`. Trên RPi 5 (5 lớp × 7 góc): **`35/35 (100%)`** cả 4 mode | `mv_xgboost`: **`6.76 ms`**<br>`mv_svm`: **`7.46 ms`**<br>`mv_rf`: `48.60 ms` | **Đang chạy mặc định trên RPi 5** (`mv_xgboost`), đổi nóng sang `mv_svm`, `mv_rf`, `mv_vote` |
| **2. 7-Keypoint View-Invariant KAN/MLP** *(Hướng 1 nghiên cứu)* | `src_direction1/` $\to$ `models/upper_body_kan_np.npz`, `mlp_np.npz` | **7 khớp thân trên** + chuẩn hóa khử `Yaw` + 6 góc ISO = **27 đặc trưng** — **5 lớp** | 13-Fold LOSO đa góc (`-90°..+90°`): **`RF 95.17%`**, **`MLP 93.82%`**, **`KAN 93.44%`** (`3.584` params) — tăng `+54%–56%` so với tọa độ thô (`37.6%`) | `KAN`: **`0.58 ms`**<br>`MLP`: **`0.11 ms`** *(thuần NumPy)* | Mô hình đối chứng nhẹ, dùng fallback không phụ thuộc thư viện ML |
| **3. 3-Keypoint Side-View KAN** *(Hướng 2 góc ngang)* | `src_direction2/` $\to$ `models/sideview_kan_np.npz` | **3 khớp Đầu–Vai–Hông** (6 góc hình học ALIGN) trên `Roboflow (655 ảnh)` — **2 lớp** (`GOOD`/`BAD`) | 5-Fold CV: `RF 99.69%`, `KNN 99.54%`, **`Side-View KAN (672 params) 96.95%`** (Official Test `100%`, Recall `8/8` ca gù trên Pi) | `Side-View KAN`: **`0.45 ms`** *(thuần NumPy)* | Baseline đối chứng khi đặt camera nhìn ngang `90°` |

---

## 3. Tối ưu Thực tế cho Bàn học (Hiệu chuẩn 1 chạm & Hợp nhất Hình học)
Khi ngồi sau bàn học, mép bàn thường che khớp hông và tay đặt lên bàn phím (lệch phân bố `z = ±3.3` ở hông và `-2.0` ở tay so với `MultiPosture`). Hệ thống giải quyết triệt để bằng 3 cơ chế trong `02_Phan_Mem/rpi5_posture_system/posture_engine.py`:
1. **Làm mượt EMA (`smoother_25_3d`, `smoother_25_2d`):** Chống rung keypoint và nhảy nhãn từng frame.
2. **Hiệu chuẩn ngồi thẳng 1 chạm:** Lưu đồng thời chênh lệch 75 tọa độ ($\Delta x_{75}$ so với `TUP` xoay theo góc camera), mốc góc lệch hai vai (`slope_offset`) và mốc tỷ lệ đứng Mũi–Trung điểm hai vai (`nose_sh_ref`).
3. **Bộ hợp nhất hình học (`_apply_geometry_posture_fusion` — miễn nhiễm bàn che hông):**
   - **Độ lệch hai vai (`|Lệch vai| ≥ 9°` hoặc `|Roll| ≥ 12°`):** Tách dứt khoát vai trái thấp hơn $\to$ **`TLL` (Nghiêng trái)**, vai phải thấp hơn $\to$ **`TLR` (Nghiêng phải)**, tránh nhầm sang `TLF`.
   - **Độ thu hẹp khoảng cách Mũi – Trung điểm hai vai (`≥ 24%` khi hai vai cân bằng):** Bắt nhạy **`TLF` (Cúi gập trước)** *(trên `MultiPosture`, khoảng cách này thu hẹp trung bình `-50.5%` khi cúi trước và mở rộng `+11.5%` khi ngả sau)*.

---

## 4. Máy Trạng thái Chống Báo giả (`Temporal Hysteresis FSM`)

| Tham số | Chế độ **Demo** *(Bảo vệ)* | Chế độ **Work** *(Học tập)* | Mục đích |
| :--- | :---: | :---: | :--- |
| **Grace Period** *(bỏ qua hành động ngắn)* | `3 giây` | `5 giây` | Bỏ qua cúi nhặt bút, uống nước (`0` báo giả) |
| **Warning** *(bật LED Đỏ nhắc nhẹ)* | `5 giây` | `15 giây` | Nhắc nhẹ chưa hú còi |
| **Alarm** *(bật LED Đỏ + kêu Buzzer)* | **`10 giây`** | **`30 giây`** | Cảnh báo ngồi sai kéo dài |
| **Reset Good / Cooldown** | `2s` / `10s` | `3s` / `45s` | Chống còi bật-tắt liên tục ở biên góc |
| **Rời ghế (`AWAY`) / Tạm dừng (`PAUSED`)** | Tự reset sau `3s` | Tự reset sau `3s` | Không báo giả; khi `PAUSED` tắt Camera/LED và để vùng trống `OFF` trên trục 24h |
