# PostureCare-IoT — Hệ thống Edge AI Giám sát & Cảnh báo Tư thế Ngồi trên Raspberry Pi 5

> **Báo cáo môn Công nghệ IoT** — Khoa Công nghệ Thông tin, Trường Đại học Bách khoa — Đại học Đà Nẵng  
> **Nhóm thực hiện:** Võ Quốc Hiếu (`102220017`) · Lê Hải Khoa (`102220026`) · Lê Văn Quang (`102220035`) · Nguyễn Minh Tuệ (`102220045`)

---

## Tổng quan

**PostureCare-IoT** là hệ thống IoT xử lý AI hoàn toàn tại biên (**Edge-first, Privacy-by-Design**) trên **Raspberry Pi 5** giúp nhận diện 5 tư thế ngồi theo thời gian thực (`12 FPS`), cảnh báo tại chỗ qua **LED/Buzzer**, lưu lịch sử **24 giờ + khung xương 3D 25 khớp** và đồng bộ telemetry số ẩn danh lên **ThingsBoard Cloud**.

- **Phần cứng:** Raspberry Pi 5 (ARM64), Camera CSI `OV5647` Night Vision (Full-FoV), Buzzer (`GPIO 17 / Pin 11`), LED Xanh (`GPIO 27 / Pin 13`), LED Đỏ (`GPIO 23 / Pin 16`), chung `Pin 9 GND` (`gpiod`).
- **Mô hình AI (`ai_training/` & `rpi5_posture_system/models/`):**
  - **Mặc định — Đa góc 25 khớp (75 đặc trưng):** MediaPipe Pose Landmarker + `XGBoost` (`~6.76 ms` trên Pi 5, `35/35 = 100%` ở 7 góc xoay yaw), kèm `SVM`, `Random Forest`, `Vote`, hiệu chuẩn 75 tọa độ 1 chạm và hậu xử lý hình học lệch vai (`TLL`/`TLR`) & Mũi–Vai (`TLF`).
  - **Nhánh đối chứng 1:** `7-keypoint` bất biến góc xoay (`27` đặc trưng) — `KAN` & `MLP` kiểm chứng 13-Fold LOSO (`93.4%–95.2%`).
  - **Nhánh đối chứng 2:** `3-keypoint Side-View KAN` (góc ngang `90°`, bộ dữ liệu Roboflow).
  - **Lọc chống báo giả:** Máy trạng thái thời gian `PostureAlertFSM` (`GOOD - GRACE - WARNING - ALARM`, trễ 2 ngưỡng).
- **Web & Cloud:** Flask đa luồng (`100vw × 100vh` không cuộn: `/login`, `/`, `/live`, `/history` 24h 3D, `/profile`), SQLite `WAL` tách kết nối `WRITE` / `READ-ONLY`, và mô-đun **ThingsBoard Cloud** (`MQTTS 8883` + tự fallback `HTTPS 443`, điều khiển RPC từ xa).
- **Bảo mật IoT (đối chiếu OWASP IoT I1–I10):** Session Cookie `HttpOnly/SameSite`, băm mật khẩu `PBKDF2-HMAC-SHA256` (`260.000` vòng), ép đổi mật khẩu mặc định, khóa IP `429`, `CSRF 403`, tường lửa `UFW`, `HTTPS TLSv1.3` non-blocking, kiểm tra toàn vẹn `SHA-256` cho `12/12` tệp mô hình AI, ảnh báo động khung xương ẩn danh, cô lập quyền `systemd`.

---

## Cấu trúc mã nguồn

```text
IoT_PostureCare_2026/
├── rpi5_posture_system/          # Gói chạy thực tế trên Raspberry Pi 5
│   ├── app.py                    # Flask Web Server, Session Auth, Non-blocking HTTPS TLSv1.3 & APIs
│   ├── posture_engine.py         # Pipeline Camera -> MediaPipe 25-kpt -> AI -> Geometry -> FSM -> GPIO
│   ├── team_ml_classifier.py     # Trình nạp & suy luận 25-kpt Multi-View (XGBoost/SVM/RF/Vote) + SHA-256
│   ├── thingsboard_client.py     # Đồng bộ ThingsBoard Cloud (MQTTS 8883 / HTTPS 443 + RPC)
│   ├── database.py               # SQLite WAL (users, posture_events Read-Only, security_logs)
│   ├── temporal_alert_fsm.py     # Máy trạng thái thời gian chống báo động giả
│   ├── hardware_alarm.py         # Điều khiển Buzzer & LED Xanh/Đỏ qua gpiod (/dev/gpiochip4)
│   ├── kan_numpy.py              # Suy luận Pure-NumPy cho KAN/MLP + kiểm định SHA-256
│   ├── upper_body_features.py    # Chuẩn hóa góc xoay & góc sinh trắc ISO 11226
│   ├── templates/ & static/      # Giao diện Web 100vh tối giản & trình xem khung xương 3D Canvas
│   ├── models/                   # Trọng số mô hình & bảng băm model_hashes.json
│   ├── posture-ai.service        # Dịch vụ nền systemd tự khởi chạy khi bật Pi
│   └── test_system.py            # Bộ 15 kiểm thử tự động AI, Web, Cloud & Bảo mật
│
└── ai_training/                  # Mã nguồn huấn luyện, EDA và đối chuẩn mô hình AI
    ├── EDA_train_model_4class.ipynb  # Huấn luyện và đánh giá 4 lớp (XGBoost 98.15% Test)
    ├── project_paths.py          # Chuẩn hóa đường dẫn tự động bằng pathlib
    ├── DATA.md                   # Tổng hợp bộ dữ liệu (Zenodo MultiPosture, Roboflow, Kaggle)
    ├── RESEARCH_ROADMAP_IOT_SITTING_POSTURE.md
    ├── src_direction1/           # Huấn luyện & đánh giá 13-Fold LOSO (7-kpt KAN / MLP)
    ├── src_direction1_ml75/      # EDA + huấn luyện 25-kpt Multi-View (XGBoost / SVM / RF)
    └── src_direction2/           # Huấn luyện & xuất mô hình góc ngang 3-kpt Side-View KAN
```

---

## Hướng dẫn cài đặt & chạy nhanh trên Raspberry Pi 5

```bash
cd rpi5_posture_system
cp .env.example .env
chmod 600 .env

# Chạy kiểm thử toàn hệ thống (15/15 PASS)
/home/raspi5/IoT_Labs/.venv/bin/python test_system.py

# Khởi chạy trực tiếp (HTTP hoặc bật POSTURE_TLS=1 trong .env để chạy HTTPS TLSv1.3)
/home/raspi5/IoT_Labs/.venv/bin/python app.py --host 0.0.0.0 --port 8000 --fps 12
```

- Mở trình duyệt tới `http://<IP_RPI5>:8000` *(hoặc `https://<IP_RPI5>:8000` khi bật TLS)*.
- Đăng nhập lần đầu sẽ tự động chuyển hướng sang `/change-password` để đổi mật khẩu mạnh.
- Kết nối **ThingsBoard Cloud** trực tiếp trong mục **Bảo mật, tab ThingsBoard Cloud**.
