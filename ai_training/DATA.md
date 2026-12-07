# KIỂM TOÁN & CHUẨN HÓA DỮ LIỆU (`04_AI/datasets/`)

> **2 Bộ dữ liệu Public đã xuất bản trên Kaggle (`keyshiftf`):**
> - Hướng 1 (Multi-View Upper-Body 3D): `https://www.kaggle.com/datasets/keyshiftf/iot-sitting-posture-dir1-upperbody-3d`
> - Hướng 2 (Side-View 3-Keypoint): `https://www.kaggle.com/datasets/keyshiftf/iot-sitting-posture-dir2-sideview-3kpt`

---

## 1. Bộ dữ liệu Chính — MultiPosture (`Zenodo 14230872`)
- **Đường dẫn:** `04_AI/datasets/multiposture_zenodo_14230872/data.csv` (`9.11 MB`, giấy phép CC BY 4.0).
- **Quy mô:** `4.794` mẫu hợp lệ từ `13` đối tượng (`subject_id` chuẩn đánh giá **13-Fold LOSO**), trích từ MediaPipe Pose Heavy (3D World Landmarks, gốc tại trung điểm hông).
- **5 lớp thân trên chuẩn ISO 11226:** `TUP` (`1.615`), `TLF` (`1.897`), `TLB` (`442`), `TLL` (`420`), `TLR` (`420`).
- **Tăng cường đa góc (Multi-View Simulation):** Xoay 3D quanh trục đứng `yaw ∈ [-90°..+90°]` + `pitch/roll` tạo `49.842` mẫu huấn luyện cho bộ trọng số 25-keypoint (`weight_multiview/`) và đánh giá đa góc cho 7-keypoint `KAN/MLP`.

---

## 2. Kiểm toán 5 Bộ dữ liệu Roboflow Cục bộ (`3.388` ảnh — Góc ngang Side-View)

| # | Tệp nén (`04_AI/datasets/`) | Ảnh | Định dạng nhãn | Kết quả kiểm toán & Mức độ sử dụng |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `sitting posture.v3i.yolov8.zip` | **655** | YOLOv8-Pose (`3` keypoint: Đầu–Vai–Hông) | **Sạch `100%` — Dùng chính cho Hướng 2** (`Side-View KAN` Test `100%`) |
| 2 | `Sitting Posture Detection.v2i.yolov8.zip` | **918** | YOLOv8 BBox (4 lớp: `good`, `forward`, `backward`, `slouch`) | Sạch, đóng gói trong bộ Kaggle Hướng 2 |
| 3 | `Sitting Posture.v2i.multiclass.zip` | **1.595** | CSV 3 lớp + `Unlabeled` | **Phát hiện `40` ảnh đảo nhãn** (`forward` bị gán `backward`) + **`3` dòng `Unlabeled`** $\to$ loại nhiễu trước khi dùng |
| 4 | `sitting-posture.v1i.yolov8.zip` | **154** | YOLOv8 BBox (2 lớp `good`/`bad`) | Nhỏ, dùng kiểm thử chéo bổ trợ |
| 5 | `sitting-posture.v2i.yolov8.zip` | **66** | YOLOv8 BBox (2 lớp `good`/`bad`) | Rất nhỏ, dùng kiểm thử chéo bổ trợ |
