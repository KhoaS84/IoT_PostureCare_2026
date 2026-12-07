# HƯỚNG 1A (NGHIÊN CỨU): VIEW-INVARIANT UPPER-BODY KAN vs MLP

> **Thư mục mã nguồn:** `04_AI/src_direction1/` (`upper_body_features.py`, `kan_models.py`, `temporal_alert_fsm.py`, `run_direction1_benchmark.py`)  
> **Trọng số thuần NumPy đã xuất sang RPi 5:** `02_Phan_Mem/rpi5_posture_system/models/upper_body_kan_np.npz` (`19 KB`) & `upper_body_mlp_np.npz` (`31 KB`)

---

## 1. Cải tiến cốt lõi so với Carneros-Prado et al. (IEEE Access 2024)
- **Tập trung 100% Thân trên (7 khớp):** `Nose`, `L/R Ear`, `L/R Shoulder`, `L/R Hip` (không cần nhìn thấy chân dưới gầm bàn).
- **Chuẩn hóa bất biến góc nhìn (Body-Centric Canonicalization):** Dịch gốc về trung điểm hông $M_{\text{hip}}$, chia chiều dài thân $L_{\text{torso}}$, xoay hệ trục $(\vec{e}_{\text{left}}, \vec{e}_{\text{up}}, \vec{e}_{\text{fwd}})$ khử hoàn toàn góc xoay `Yaw ∈ [-90°, +90°]` + ghép 6 góc ISO 11226/CVA $\Rightarrow$ vector **27 chiều**.
- **Tăng cường MVS:** Xoay 3D ngẫu nhiên + nhiễu chiều sâu $\sigma_Z = 1.5\text{ cm}$ mô phỏng sai số camera đơn.

---

## 2. Kết quả Đối chuẩn 13-Fold LOSO trên MultiPosture (`4.794` mẫu × 9 góc camera)

| Mô hình | Đầu vào | Tham số | Frontal (`0°`) | **Multi-View (`-90°..+90°`)** | Binary Good/Bad | Bad Recall | Độ trễ CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw-3D MLP *(Baseline gốc)* | 21 | 6.686 | `96.48% ± 2.14%` | `37.59% ± 7.61%` | 96.97% | 98.52% | `0.10 ms` |
| Raw-3D KAN *(Không chuẩn hóa)* | 21 | 2.912 | `95.96% ± 2.77%` | `39.11% ± 9.30%` | 96.79% | 97.46% | `0.58 ms` |
| View-Inv KNN (`k=7`) | 27 | — | `91.48% ± 6.07%` | `90.51% ± 5.29%` | 92.23% | 91.55% | `1.03 ms` |
| View-Inv Random Forest | 27 | — | **`96.76% ± 2.89%`** | **`95.17% ± 2.98%`** | **97.04%** | 96.42% | `27.28 ms` |
| View-Inv SVM (RBF) | 27 | — | `94.84% ± 3.26%` | `93.66% ± 3.11%` | 95.08% | 95.69% | `0.19 ms` |
| **View-Inv Upper-Body MLP** | 27 | 6.992 | `95.05% ± 2.51%` | **`93.82% ± 2.58%`** *(+56.2%)* | 95.36% | **97.61%** | **`0.11 ms`** |
| **View-Inv Upper-Body KAN** | 27 | **3.584** | `94.31% ± 3.05%` | **`93.44% ± 2.77%`** *(+54.3%)* | 94.84% | 96.37% | **`0.58 ms`** |

## 3. Biểu đồ Minh chứng (`outputs/`, 300 DPI)
- `fig1_multiview_robustness.png`: Đường độ chính xác theo góc camera `-90°..+90°` (tăng vọt `+54%–56%` so với baseline thô).
- `fig2_loso_per_subject_multiview.png`: Độ ổn định trên từng đối tượng (13 người).
- `fig3_confusion_matrix_kan.png`: Ma trận nhầm lẫn 5 lớp (`TLL 96.0%`, `TLR 95.7%`, `TLF 95.6%`, `TLB 92.1%`, `TUP 91.5%`).
- `fig4_biomechanical_angles.png`: Phân bố góc `Torso Pitch` & `Torso Roll` theo chuẩn ISO 11226.
