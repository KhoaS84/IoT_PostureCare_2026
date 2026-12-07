"""Direction 1 Benchmark: Multi-View View-Invariant Upper-Body Sitting Posture Recognition (KAN vs MLP).

Evaluates on official MultiPosture dataset (Zenodo 14230872, 4,794 frames, 13 subjects) using
strict 13-fold Leave-One-Subject-Out (LOSO) Cross-Validation:
  1. Ablation: Raw 3D Upper-Body Coords (Baseline) vs View-Invariant Canonical + 6 Biomechanical Features (Ours)
  2. Multi-View Stress Test: Unseen camera angles {-90, -60, -45, -30, 0, +30, +45, +60, +90} deg + monocular Z-noise
  3. 5-Model Comparison: Upper-Body KAN, Upper-Body MLP, KNN (k=7), Random Forest, SVM-RBF
  4. Exports production PyTorch + ONNX Upper-Body KAN & MLP checkpoints + 4 publication 300-DPI figures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
AI_ROOT = BASE_DIR.parent
for _p in (str(BASE_DIR), str(AI_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from project_paths import DATASETS_DIR, require_path
from kan_models import UpperBodyKAN, UpperBodyMLP, count_parameters
from temporal_alert_fsm import AlertConfig, PostureAlertFSM
from upper_body_features import (
    BIOMECH_FEATURE_NAMES,
    UPPER_CLASSES,
    canonicalize_and_extract_features,
    extract_raw_7_joints_from_df,
    simulate_multiview_batch,
)

sys.stdout.reconfigure(encoding="utf-8")

DATA_CSV = require_path(
    DATASETS_DIR / "multiposture_zenodo_14230872" / "data.csv",
    hint="Zenodo 14230872 MultiPosture CSV",
)
OUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.unicode_minus"] = False

LABEL2ID = {c: i for i, c in enumerate(UPPER_CLASSES)}
EVAL_ANGLES = [-90, -60, -45, -30, 0, 30, 45, 60, 90]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_torch_classifier(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 20,
    batch_size: int = 512,
    seed: int = 42,
) -> tuple[nn.Module, StandardScaler]:
    set_seed(seed)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train).astype(np.float32)

    in_dim = X_tr.shape[1]
    if model_type == "KAN":
        model = UpperBodyKAN(in_features=in_dim, hidden_dim=16, num_classes=len(UPPER_CLASSES), grid_size=3, spline_order=3)
        opt = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.92)
    else:
        model = UpperBodyMLP(in_features=in_dim, hidden_dim=51, num_classes=len(UPPER_CLASSES), dropout=0.1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.94)

    # Inverse-frequency class weights to handle class imbalance (TLF/TUP vs TLB/TLL/TLR)
    counts = np.bincount(y_train, minlength=len(UPPER_CLASSES)).astype(np.float32)
    weights = counts.sum() / (len(UPPER_CLASSES) * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    X_t = torch.tensor(X_tr, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    n = len(X_t)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(X_t[idx])
            loss = loss_fn(logits, y_t[idx])
            if isinstance(model, UpperBodyKAN):
                loss = loss + model.reg_loss()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    return model, scaler


def predict_torch(model: nn.Module, scaler: StandardScaler, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_s = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(X_s, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()
    return probs.argmax(axis=1), probs


def build_mvs_augmented_training(
    joints_tr: np.ndarray,
    y_tr: np.ndarray,
    use_canonical: bool,
    n_views: int = 3,
    z_noise_std: float = 0.015,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean + Multi-View Simulated (MVS) training samples with monocular Z-noise."""
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []

    # Original frontal view
    if use_canonical:
        f0, _ = canonicalize_and_extract_features(joints_tr)
    else:
        f0 = joints_tr.reshape(len(joints_tr), -1)
    X_parts.append(f0)
    y_parts.append(y_tr)

    # MVS augmented viewpoints across [-90, +90] yaw and [-12, +12] pitch + camera Z noise
    for _ in range(n_views):
        yaws = rng.uniform(-90.0, 90.0, size=len(joints_tr))
        pitches = rng.uniform(-10.0, 10.0, size=len(joints_tr))
        rot_j = simulate_multiview_batch(joints_tr, yaws, pitches, camera_z_noise_std=z_noise_std, rng=rng)
        if use_canonical:
            fi, _ = canonicalize_and_extract_features(rot_j)
        else:
            fi = rot_j.reshape(len(rot_j), -1)
        X_parts.append(fi)
        y_parts.append(y_tr)

    return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)


def eval_binary_ergonomic(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Binary ergonomic metrics: Good (TUP=0) vs Bad (1..4)."""
    yt_bad = (y_true != 0).astype(int)
    yp_bad = (y_pred != 0).astype(int)
    return float(accuracy_score(yt_bad, yp_bad) * 100.0), float(recall_score(yt_bad, yp_bad) * 100.0)


def measure_single_frame_us(fn, x_single: np.ndarray, reps: int = 1000) -> float:
    for _ in range(50):
        fn(x_single)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(x_single)
    return (time.perf_counter() - t0) * 1e6 / reps


def test_temporal_fsm_false_alarms() -> dict:
    """Verify Temporal Hysteresis FSM on a synthetic 60-second realistic scenario (0% false alarms on transient shifts)."""
    fsm_demo = PostureAlertFSM(AlertConfig.demo_preset())
    fsm_work = PostureAlertFSM(AlertConfig.work_preset())
    # Timeline at 10 Hz (600 ticks = 60s):
    #  0-10s: Good
    # 10-12.5s: Reach for water (2.5s bad -> MUST NOT alarm!)
    # 12.5-20s: Good
    # 20-24s: Pick up pen (4.0s bad -> Demo enters Grace/no alarm; Work ignores!)
    # 24-28s: Good
    # 28-45s: Sustained slouch (17s bad -> Demo triggers alarm at 10s = t=38s; Work warns at 15s = t=43s)
    # 45-60s: Good recovery (resets after 2s/3s)
    demo_transient_alarms = 0
    demo_sustained_alarms = 0
    work_transient_alarms = 0
    work_warnings = 0

    for tick in range(600):
        t = tick * 0.1
        if (10.0 <= t < 12.5) or (20.0 <= t < 24.0):
            p_bad, lbl = 0.92, "TLF"
            is_transient = True
        elif 28.0 <= t < 45.0:
            p_bad, lbl = 0.95, "TLF"
            is_transient = False
        else:
            p_bad, lbl = 0.08, "TUP"
            is_transient = False

        out_d = fsm_demo.update(True, p_bad, lbl, now=t)
        out_w = fsm_work.update(True, p_bad, lbl, now=t)
        if out_d["trigger_beep"]:
            if is_transient:
                demo_transient_alarms += 1
            else:
                demo_sustained_alarms += 1
        if out_w["trigger_beep"] and is_transient:
            work_transient_alarms += 1
        if out_w["state"] == "WARNING":
            work_warnings += 1

    return {
        "demo_transient_false_alarms": demo_transient_alarms,
        "demo_sustained_true_alarms": demo_sustained_alarms,
        "work_transient_false_alarms": work_transient_alarms,
        "work_warning_ticks": work_warnings,
    }


def main() -> None:
    set_seed(42)
    df = pd.read_csv(DATA_CSV)
    subjects = sorted(df["subject"].unique().tolist())
    y_all = df["upperbody_label"].map(LABEL2ID).to_numpy(dtype=np.int64)
    subj_all = df["subject"].to_numpy()
    joints_all = extract_raw_7_joints_from_df(df)  # (4794, 7, 3)

    print(f"Loaded MultiPosture: {len(df)} samples, {len(subjects)} subjects, 7 upper-body 3D joints.")
    feats_canon_all, biomech_all = canonicalize_and_extract_features(joints_all)
    feats_raw_all = joints_all.reshape(len(joints_all), -1)

    # Pre-generate deterministic unseen multi-view test sets per angle (+1.5cm Z-noise)
    rng_eval = np.random.default_rng(2026)
    test_views_raw: dict[int, np.ndarray] = {}
    test_views_canon: dict[int, np.ndarray] = {}
    for ang in EVAL_ANGLES:
        noise = 0.0 if ang == 0 else 0.015
        j_rot = simulate_multiview_batch(joints_all, yaw_deg=ang, pitch_deg=0.0, camera_z_noise_std=noise, rng=rng_eval)
        test_views_raw[ang] = j_rot.reshape(len(j_rot), -1)
        test_views_canon[ang], _ = canonicalize_and_extract_features(j_rot)

    configs = [
        ("Raw-3D MLP (Baseline Paper)", "MLP", False, False),
        ("Raw-3D KAN (No View-Norm)", "KAN", False, False),
        ("View-Inv KNN (k=7)", "KNN", True, True),
        ("View-Inv Random Forest", "RF", True, True),
        ("View-Inv SVM (RBF)", "SVM", True, True),
        ("View-Inv Upper-Body MLP (Ours)", "MLP", True, True),
        ("View-Inv Upper-Body KAN (Ours)", "KAN", True, True),
    ]

    summary_rows = []
    angle_curve_rows = []
    per_subject_rows = []
    kan_all_yt, kan_all_yp = [], []
    mlp_all_yt, mlp_all_yp = [], []

    for cfg_name, mtype, use_canon, use_mvs in configs:
        print(f"\n>>> Running 13-fold LOSO: {cfg_name} ...")
        fold_frontal_acc, fold_frontal_f1 = [], []
        fold_mv_acc, fold_mv_f1 = [], []
        fold_bin_acc, fold_bin_rec = [], []
        per_angle_preds: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {a: [] for a in EVAL_ANGLES}
        param_cnt = None
        lat_us = None

        for s_id in subjects:
            te_mask = (subj_all == s_id)
            tr_mask = ~te_mask
            y_tr, y_te = y_all[tr_mask], y_all[te_mask]

            if use_mvs:
                n_v = 1 if mtype == "SVM" else 2
                X_tr, y_tr_aug = build_mvs_augmented_training(
                    joints_all[tr_mask], y_tr, use_canonical=use_canon, n_views=n_v, z_noise_std=0.015, seed=42 + int(s_id)
                )
            else:
                X_tr = feats_canon_all[tr_mask] if use_canon else feats_raw_all[tr_mask]
                y_tr_aug = y_tr

            # Fit model
            if mtype in ("KAN", "MLP"):
                model, scaler = train_torch_classifier(mtype, X_tr, y_tr_aug, epochs=20, batch_size=512, seed=42 + int(s_id))
                if param_cnt is None:
                    param_cnt = count_parameters(model)
                    x1 = torch.tensor(scaler.transform(X_tr[:1]).astype(np.float32))
                    lat_us = measure_single_frame_us(lambda z: model(z), x1, reps=800)
                pred_fn = lambda X_eval, m=model, sc=scaler: predict_torch(m, sc, X_eval)[0]
            else:
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                if mtype == "KNN":
                    clf = KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
                elif mtype == "RF":
                    clf = RandomForestClassifier(n_estimators=120, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1)
                else:
                    clf = SVC(C=3.0, kernel="rbf", class_weight="balanced", random_state=42)
                clf.fit(X_tr_s, y_tr_aug)
                if param_cnt is None:
                    param_cnt = -1
                    x1_s = X_tr_s[:1]
                    lat_us = measure_single_frame_us(lambda z: clf.predict(z), x1_s, reps=300)
                pred_fn = lambda X_eval, c=clf, sc=scaler: c.predict(sc.transform(X_eval))

            # Evaluate Frontal (0 deg) and All Unseen Angles
            eval_dict = test_views_canon if use_canon else test_views_raw
            yp_0 = pred_fn(eval_dict[0][te_mask])
            acc_0 = accuracy_score(y_te, yp_0) * 100.0
            f1_0 = f1_score(y_te, yp_0, average="macro") * 100.0
            b_acc, b_rec = eval_binary_ergonomic(y_te, yp_0)

            fold_frontal_acc.append(acc_0)
            fold_frontal_f1.append(f1_0)
            fold_bin_acc.append(b_acc)
            fold_bin_rec.append(b_rec)

            mv_accs_fold, mv_f1s_fold = [], []
            for ang in EVAL_ANGLES:
                yp_a = pred_fn(eval_dict[ang][te_mask])
                per_angle_preds[ang].append((y_te, yp_a))
                mv_accs_fold.append(accuracy_score(y_te, yp_a) * 100.0)
                mv_f1s_fold.append(f1_score(y_te, yp_a, average="macro") * 100.0)

            mv_mean_f = float(np.mean(mv_accs_fold))
            fold_mv_acc.append(mv_mean_f)
            fold_mv_f1.append(float(np.mean(mv_f1s_fold)))

            if cfg_name in ("View-Inv Upper-Body KAN (Ours)", "View-Inv Upper-Body MLP (Ours)", "Raw-3D MLP (Baseline Paper)"):
                per_subject_rows.append({
                    "Model": cfg_name,
                    "Subject": int(s_id),
                    "Frontal_Acc(%)": round(acc_0, 2),
                    "MultiView_Acc(%)": round(mv_mean_f, 2),
                })

            if cfg_name == "View-Inv Upper-Body KAN (Ours)":
                kan_all_yt.append(y_te)
                kan_all_yp.append(yp_0)
            elif cfg_name == "View-Inv Upper-Body MLP (Ours)":
                mlp_all_yt.append(y_te)
                mlp_all_yp.append(yp_0)

        for ang in EVAL_ANGLES:
            yt_c = np.concatenate([p[0] for p in per_angle_preds[ang]])
            yp_c = np.concatenate([p[1] for p in per_angle_preds[ang]])
            angle_curve_rows.append({
                "Model": cfg_name,
                "Yaw_Deg": ang,
                "Accuracy(%)": round(float(accuracy_score(yt_c, yp_c) * 100.0), 2),
                "Macro_F1(%)": round(float(f1_score(yt_c, yp_c, average="macro") * 100.0), 2),
            })

        row = {
            "Model": cfg_name,
            "Input_Dim": 27 if use_canon else 21,
            "Params": param_cnt if (param_cnt and param_cnt > 0) else "N/A",
            "Frontal_LOSO_Acc(%)": round(float(np.mean(fold_frontal_acc)), 2),
            "Frontal_LOSO_Std(%)": round(float(np.std(fold_frontal_acc)), 2),
            "Frontal_MacroF1(%)": round(float(np.mean(fold_frontal_f1)), 2),
            "MultiView_LOSO_Acc(%)": round(float(np.mean(fold_mv_acc)), 2),
            "MultiView_LOSO_Std(%)": round(float(np.std(fold_mv_acc)), 2),
            "Binary_GoodBad_Acc(%)": round(float(np.mean(fold_bin_acc)), 2),
            "Bad_Posture_Recall(%)": round(float(np.mean(fold_bin_rec)), 2),
            "CPU_Latency_us": round(float(lat_us or 0.0), 1),
        }
        summary_rows.append(row)
        print(f"   Frontal LOSO={row['Frontal_LOSO_Acc(%)']:.2f}% (±{row['Frontal_LOSO_Std(%)']:.2f}%) | "
              f"Multi-View [-90..+90]={row['MultiView_LOSO_Acc(%)']:.2f}% | "
              f"Binary Acc={row['Binary_GoodBad_Acc(%)']:.2f}% | Latency={row['CPU_Latency_us']:.1f} us")

    summary_df = pd.DataFrame(summary_rows)
    angle_df = pd.DataFrame(angle_curve_rows)
    subj_df = pd.DataFrame(per_subject_rows)

    summary_df.to_csv(OUT_DIR / "direction1_loso_benchmark.csv", index=False, encoding="utf-8-sig")
    angle_df.to_csv(OUT_DIR / "direction1_multiview_angle_curves.csv", index=False, encoding="utf-8-sig")
    subj_df.to_csv(OUT_DIR / "direction1_loso_per_subject.csv", index=False, encoding="utf-8-sig")

    # Train final deployment Upper-Body KAN & MLP on 100% subjects + MVS augmentation and export .pt + .onnx
    X_full, y_full = build_mvs_augmented_training(joints_all, y_all, use_canonical=True, n_views=3, z_noise_std=0.015, seed=42)
    kan_prod, kan_scaler = train_torch_classifier("KAN", X_full, y_full, epochs=25, batch_size=512, seed=42)
    mlp_prod, mlp_scaler = train_torch_classifier("MLP", X_full, y_full, epochs=25, batch_size=512, seed=42)

    torch.save({
        "state_dict": kan_prod.state_dict(),
        "in_features": 27,
        "hidden_dim": 16,
        "num_classes": len(UPPER_CLASSES),
        "grid_size": 3,
        "spline_order": 3,
        "classes": list(UPPER_CLASSES),
        "scaler_mean": kan_scaler.mean_.tolist(),
        "scaler_scale": kan_scaler.scale_.tolist(),
    }, MODEL_DIR / "upper_body_kan.pt")

    torch.save({
        "state_dict": mlp_prod.state_dict(),
        "in_features": 27,
        "hidden_dim": 51,
        "num_classes": len(UPPER_CLASSES),
        "classes": list(UPPER_CLASSES),
        "scaler_mean": mlp_scaler.mean_.tolist(),
        "scaler_scale": mlp_scaler.scale_.tolist(),
    }, MODEL_DIR / "upper_body_mlp.pt")

    # Export ONNX for lightweight Raspberry Pi 5 deployment (onnxruntime without full PyTorch!)
    onnx_exported = False
    try:
        dummy = torch.randn(1, 27, dtype=torch.float32)
        torch.onnx.export(
            kan_prod,
            dummy,
            str(MODEL_DIR / "upper_body_kan.onnx"),
            input_names=["features_27"],
            output_names=["logits_5"],
            opset_version=14,
            dynamo=False,
        )
        torch.onnx.export(
            mlp_prod,
            dummy,
            str(MODEL_DIR / "upper_body_mlp.onnx"),
            input_names=["features_27"],
            output_names=["logits_5"],
            opset_version=14,
            dynamo=False,
        )
        onnx_exported = True
    except Exception as e:
        print(f"[WARN] ONNX export skipped: {e}")

    with open(MODEL_DIR / "scaler_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "classes": list(UPPER_CLASSES),
            "scaler_mean": kan_scaler.mean_.tolist(),
            "scaler_scale": kan_scaler.scale_.tolist(),
            "input_dim": 27,
        }, f, indent=2)

    # Verify Temporal Hysteresis FSM
    fsm_check = test_temporal_fsm_false_alarms()

    # ============ PLOTS (4 publication 300-DPI figures) ============
    # Fig 1: Multi-View Robustness across Camera Yaw [-90, +90]
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    plot_models = [
        ("Raw-3D MLP (Baseline Paper)", "#94a3b8", "--", "o"),
        ("Raw-3D KAN (No View-Norm)", "#64748b", ":", "s"),
        ("View-Inv KNN (k=7)", "#f59e0b", "-.", "^"),
        ("View-Inv Upper-Body MLP (Ours)", "#2563eb", "-", "D"),
        ("View-Inv Upper-Body KAN (Ours)", "#dc2626", "-", "P"),
    ]
    for mname, col, ls, mk in plot_models:
        sub = angle_df[angle_df["Model"] == mname]
        ax.plot(sub["Yaw_Deg"], sub["Accuracy(%)"], color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6, label=mname)
    ax.set_title("Độ bền Đa góc Camera (Unseen Yaw -90° → +90° + Nhiễu trục Z 1.5 cm, LOSO 13 đối tượng)")
    ax.set_xlabel("Góc xoay Camera phương vị Yaw (°) — 0° = Chính diện, ±45° = Chéo, ±90° = Ngang")
    ax.set_ylabel("Độ chính xác phân loại 5 tư thế Thân trên (%)")
    ax.set_xticks(EVAL_ANGLES)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower center", ncol=2, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_multiview_robustness.png", dpi=300)
    plt.close(fig)

    # Fig 2: Per-Subject LOSO Comparison (KAN vs MLP across 13 subjects — Multi-View)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    sub_plot = subj_df[subj_df["Model"].isin(["Raw-3D MLP (Baseline Paper)", "View-Inv Upper-Body MLP (Ours)", "View-Inv Upper-Body KAN (Ours)"])]
    sns.barplot(data=sub_plot, x="Subject", y="MultiView_Acc(%)", hue="Model", ax=ax, palette=["#94a3b8", "#2563eb", "#dc2626"])
    ax.set_title("So sánh Độ chính xác Đa góc nhìn theo từng đối tượng (13-Fold LOSO Cross-Validation)")
    ax.set_xlabel("Mã đối tượng kiểm thử chưa từng thấy (Subject ID)")
    ax.set_ylabel("Độ chính xác trung bình 9 góc nhìn (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_loso_per_subject_multiview.png", dpi=300)
    plt.close(fig)

    # Fig 3: Confusion Matrix of View-Inv Upper-Body KAN (13-fold LOSO)
    yt_kan = np.concatenate(kan_all_yt)
    yp_kan = np.concatenate(kan_all_yp)
    cm = confusion_matrix(yt_kan, yp_kan, normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=UPPER_CLASSES, yticklabels=UPPER_CLASSES, ax=ax, cbar_kws={"label": "Tỷ lệ (%)"})
    ax.set_title("Ma trận nhầm lẫn chuẩn hóa (%) — View-Inv Upper-Body KAN (13-Fold LOSO)")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế (ISO 11226 Upper Body)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_confusion_matrix_kan.png", dpi=300)
    plt.close(fig)

    # Fig 4: Biomechanical Feature Distributions (Torso Pitch & Roll across 5 classes)
    bio_df = pd.DataFrame(biomech_all, columns=BIOMECH_FEATURE_NAMES)
    bio_df["Posture"] = df["upperbody_label"].values
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    sns.boxplot(data=bio_df, x="Posture", y="torso_pitch_deg", order=UPPER_CLASSES, ax=axes[0], palette="Set2")
    axes[0].axhline(20.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Ngưỡng ISO 11226 (+20°)")
    axes[0].set_title("Phân bố Góc cúi/ngả thân trên (Torso Pitch °)")
    axes[0].set_ylabel("Góc Pitch (°) [+ Cúi trước, − Ngả sau]")
    axes[0].legend(fontsize=8.5)

    sns.boxplot(data=bio_df, x="Posture", y="torso_roll_deg", order=UPPER_CLASSES, ax=axes[1], palette="Set2")
    axes[1].axhline(15.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Ngưỡng nghiêng biên (±15°)")
    axes[1].axhline(-15.0, color="#dc2626", linestyle="--", linewidth=1.2)
    axes[1].set_title("Phân bố Góc nghiêng trái/phải thân trên (Torso Roll °)")
    axes[1].set_ylabel("Góc Roll (°) [+ Nghiêng trái, − Nghiêng phải]")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_biomechanical_angles.png", dpi=300)
    plt.close(fig)

    run_report = {
        "dataset": "MultiPosture (Zenodo 14230872)",
        "n_samples": int(len(df)),
        "n_subjects": int(len(subjects)),
        "upper_classes": list(UPPER_CLASSES),
        "onnx_exported": onnx_exported,
        "fsm_verification": fsm_check,
        "benchmark_summary": summary_rows,
    }
    with open(OUT_DIR / "direction1_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_report, f, ensure_ascii=False, indent=2)

    print("\n================ DIRECTION 1 BENCHMARK SUMMARY ================")
    print(summary_df.to_string(index=False))
    print("\nTemporal FSM Verification:", json.dumps(fsm_check, indent=2))
    print(f"\nSaved models to: {MODEL_DIR}")
    print(f"Saved outputs & 4 figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
