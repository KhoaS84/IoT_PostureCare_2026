"""Direction 2 Benchmark: Side-View 3-Keypoint [Head/Ear - Shoulder - Hip] on Local Roboflow Datasets.

1. Audits all 5 local Roboflow datasets (3,388 images), flagging & quantifying mislabeled rows
   in Sitting Posture.v2i.multiclass.zip (filename vs CSV mismatch & Unlabeled rows).
2. Extracts ground-truth 3-keypoint annotations from sitting posture.v3i.yolov8.zip (655 images,
   kpt_shape=[3, 3]: Hip, Shoulder, Head/Ear) and computes ALIGN 2026 geometric features:
     - Spine alignment angle theta (deg)
     - Torso inclination vs vertical (deg)
     - Neck inclination vs vertical (deg)
     - Horizontal head-to-hip offset normalized by torso length
3. Benchmarks 6 lightweight Edge models on train/valid/test + 5-fold Stratified CV:
     Angle-Rule Threshold (ALIGN), KNN (k=7), SVM-RBF, Random Forest, Side-View MLP, Side-View KAN.
4. Exports CSV/JSON results + 2 publication 300-DPI figures.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import time
import zipfile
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
AI_ROOT = BASE_DIR.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from project_paths import DATASETS_DIR, SRC1_DIR, ensure_sys_path

ensure_sys_path(BASE_DIR, SRC1_DIR)

from kan_models import UpperBodyKAN, UpperBodyMLP, count_parameters

OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.unicode_minus"] = False


def audit_all_roboflow_zips() -> list[dict]:
    rows = []
    for zp in sorted(DATASETS_DIR.glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            imgs = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
            lbls = [n for n in names if n.lower().endswith(".txt") and "readme" not in n.lower()]
            csvs = [n for n in names if n.endswith("_classes.csv")]

            note = "Clean YOLO BBox"
            mislabeled = 0
            unlabeled = 0
            if "kpt_shape" in (z.read("data.yaml").decode("utf-8", errors="ignore") if "data.yaml" in names else ""):
                note = "YOLO-Pose 3-Keypoint [Hip, Shoulder, Head/Ear] (Side-View)"
            elif csvs:
                total_csv = 0
                for cf in csvs:
                    reader = csv.DictReader(io.StringIO(z.read(cf).decode("utf-8", errors="ignore")))
                    for r in reader:
                        total_csv += 1
                        fn = r.get("filename", "").lower()
                        un = int(r.get(" Unlabeled", r.get("Unlabeled", "0")).strip() or 0)
                        bw = int(r.get(" backwardbadposture", r.get("backwardbadposture", "0")).strip() or 0)
                        fw = int(r.get(" forwardbadposture", r.get("forwardbadposture", "0")).strip() or 0)
                        gd = int(r.get(" goodposture", r.get("goodposture", "0")).strip() or 0)
                        if un == 1 or (bw + fw + gd == 0):
                            unlabeled += 1
                        elif ("forward_lean" in fn and bw == 1) or ("backward_lean" in fn and fw == 1) or ("good_posture" in fn and gd == 0):
                            mislabeled += 1
                note = f"Multi-class CSV: detected {mislabeled} filename-vs-label mismatches & {unlabeled} unlabeled rows"

            rows.append({
                "Dataset_Zip": zp.name,
                "Size_MB": round(zp.stat().st_size / (1024 * 1024), 2),
                "Images": len(imgs),
                "YOLO_Txt_Labels": len(lbls),
                "Mislabeled_Detected": mislabeled,
                "Unlabeled_Detected": unlabeled,
                "Audit_Note": note,
            })
    return rows


def extract_3kpt_features(zp_path: Path) -> pd.DataFrame:
    """Parse YOLO-Pose 3-keypoint annotations: cls cx cy bw bh x0 y0 v0 x1 y1 v1 x2 y2 v2."""
    records = []
    with zipfile.ZipFile(zp_path) as z:
        for n in sorted(z.namelist()):
            if not (n.endswith(".txt") and "/labels/" in n):
                continue
            split = n.split("/")[0]
            content = z.read(n).decode("utf-8", errors="ignore").strip()
            if not content:
                continue
            parts = content.splitlines()[0].split()
            if len(parts) < 14:
                continue
            cls_id = int(float(parts[0]))  # 0=Bad, 1=Good
            pts = np.array([
                [float(parts[5]), float(parts[6])],
                [float(parts[8]), float(parts[9])],
                [float(parts[11]), float(parts[12])],
            ], dtype=np.float32)

            # Sort keypoints strictly by vertical Y (smallest Y = top Head/Ear, middle = Shoulder, largest Y = bottom Hip)
            order = np.argsort(pts[:, 1])
            p_head, p_sh, p_hip = pts[order[0]], pts[order[1]], pts[order[2]]

            # ALIGN vectors: H = Hip -> Shoulder, E = Shoulder -> Head/Ear
            v_h = p_sh - p_hip
            v_e = p_head - p_sh
            nh = float(np.linalg.norm(v_h)) + 1e-6
            ne = float(np.linalg.norm(v_e)) + 1e-6

            cos_theta = float(np.clip(np.dot(-v_h, v_e) / (nh * ne), -1.0, 1.0))
            spine_deg = math.degrees(math.acos(cos_theta))

            v_up = np.array([0.0, -1.0], dtype=np.float32)
            torso_inc = math.degrees(math.acos(float(np.clip(np.dot(v_h, v_up) / nh, -1.0, 1.0))))
            neck_inc = math.degrees(math.acos(float(np.clip(np.dot(v_e, v_up) / ne, -1.0, 1.0))))

            head_offset = abs(float(p_head[0] - p_hip[0])) / nh
            sh_offset = abs(float(p_sh[0] - p_hip[0])) / nh
            neck_torso_ratio = ne / nh

            records.append({
                "split": split,
                "label_good": cls_id,  # 1=Good, 0=Bad
                "spine_deg": spine_deg,
                "torso_inc_deg": torso_inc,
                "neck_inc_deg": neck_inc,
                "head_offset": head_offset,
                "sh_offset": sh_offset,
                "neck_torso_ratio": neck_torso_ratio,
            })
    return pd.DataFrame(records)


def train_torch_binary(model_type: str, X_tr: np.ndarray, y_tr: np.ndarray, epochs: int = 40, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sc = StandardScaler()
    Xs = sc.fit_transform(X_tr).astype(np.float32)
    if model_type == "KAN":
        m = UpperBodyKAN(in_features=Xs.shape[1], hidden_dim=12, num_classes=2, grid_size=3, spline_order=3)
        opt = torch.optim.AdamW(m.parameters(), lr=0.015, weight_decay=1e-4)
    else:
        m = UpperBodyMLP(in_features=Xs.shape[1], hidden_dim=32, num_classes=2, dropout=0.1)
        opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=2e-4)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(Xs, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(m(xt), yt)
        if isinstance(m, UpperBodyKAN):
            loss = loss + m.reg_loss()
        loss.backward()
        opt.step()
    m.eval()
    return m, sc


def main() -> None:
    audit_rows = audit_all_roboflow_zips()
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUT_DIR / "direction2_roboflow_audit.csv", index=False, encoding="utf-8-sig")
    print("=== ROBOFLOW 5-DATASET AUDIT ===")
    print(audit_df.to_string(index=False))

    kpt_zip = DATASETS_DIR / "sitting posture.v3i.yolov8.zip"
    kpt_df = extract_3kpt_features(kpt_zip)
    print(f"\nExtracted 3-Keypoint Side-View Dataset: {len(kpt_df)} samples | Splits: {kpt_df['split'].value_counts().to_dict()} | Good/Bad: {kpt_df['label_good'].value_counts().to_dict()}")

    feat_cols = ["spine_deg", "torso_inc_deg", "neck_inc_deg", "head_offset", "sh_offset", "neck_torso_ratio"]
    X_all = kpt_df[feat_cols].to_numpy(dtype=np.float32)
    y_all = kpt_df["label_good"].to_numpy(dtype=np.int64)

    tr_mask = kpt_df["split"].isin(["train", "valid"]).to_numpy()
    te_mask = (kpt_df["split"] == "test").to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_specs = [
        "ALIGN Angle-Rule (3-Keypoint)",
        "Side-View KNN (k=7)",
        "Side-View SVM (RBF)",
        "Side-View Random Forest",
        "Side-View MLP (6-feat)",
        "Side-View KAN (6-feat)",
    ]

    bench_rows = []
    for name in model_specs:
        cv_accs, cv_f1s, cv_aucs = [], [], []
        params = "N/A"
        lat_us = 0.0

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y_all)):
            Xtr, ytr = X_all[tr_idx], y_all[tr_idx]
            Xva, yva = X_all[va_idx], y_all[va_idx]

            if name == "ALIGN Angle-Rule (3-Keypoint)":
                # Optimal 1D threshold on training fold (spine_deg >= t_s and neck_inc <= t_n)
                best_t, best_a = (155.0, 28.0), -1.0
                for ts in np.linspace(140, 170, 16):
                    for tn in np.linspace(18, 40, 12):
                        pr = ((Xtr[:, 0] >= ts) & (Xtr[:, 2] <= tn)).astype(int)
                        a = accuracy_score(ytr, pr)
                        if a > best_a:
                            best_a, best_t = a, (ts, tn)
                yp = ((Xva[:, 0] >= best_t[0]) & (Xva[:, 2] <= best_t[1])).astype(int)
                prob = np.clip((Xva[:, 0] - 130.0) / 50.0, 0.0, 1.0)
                if fold == 0:
                    t0 = time.perf_counter()
                    for _ in range(2000):
                        _ = (Xva[0, 0] >= best_t[0]) and (Xva[0, 2] <= best_t[1])
                    lat_us = (time.perf_counter() - t0) * 1e6 / 2000
            elif name in ("Side-View MLP (6-feat)", "Side-View KAN (6-feat)"):
                mt = "KAN" if "KAN" in name else "MLP"
                m, sc = train_torch_binary(mt, Xtr, ytr, epochs=45, seed=42 + fold)
                if fold == 0:
                    params = count_parameters(m)
                    x1 = torch.tensor(sc.transform(Xva[:1]).astype(np.float32))
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        for _ in range(1000):
                            _ = m(x1)
                    lat_us = (time.perf_counter() - t0) * 1e6 / 1000
                with torch.no_grad():
                    logits = m(torch.tensor(sc.transform(Xva).astype(np.float32)))
                    probs = torch.softmax(logits, dim=-1).numpy()
                yp = probs.argmax(axis=1)
                prob = probs[:, 1]
            else:
                sc = StandardScaler()
                Xtr_s = sc.fit_transform(Xtr)
                Xva_s = sc.transform(Xva)
                if "KNN" in name:
                    clf = KNeighborsClassifier(n_neighbors=7, weights="distance")
                elif "SVM" in name:
                    clf = SVC(C=2.0, kernel="rbf", probability=True, random_state=42)
                else:
                    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
                clf.fit(Xtr_s, ytr)
                if fold == 0:
                    x1 = Xva_s[:1]
                    t0 = time.perf_counter()
                    for _ in range(500):
                        _ = clf.predict(x1)
                    lat_us = (time.perf_counter() - t0) * 1e6 / 500
                yp = clf.predict(Xva_s)
                prob = clf.predict_proba(Xva_s)[:, 1]

            cv_accs.append(accuracy_score(yva, yp) * 100.0)
            cv_f1s.append(f1_score(yva, yp) * 100.0)
            cv_aucs.append(roc_auc_score(yva, prob))

        # Also evaluate on official Roboflow test split
        Xtr, ytr = X_all[tr_mask], y_all[tr_mask]
        Xte, yte = X_all[te_mask], y_all[te_mask]
        if name == "ALIGN Angle-Rule (3-Keypoint)":
            yp_te = ((Xte[:, 0] >= 156.0) & (Xte[:, 2] <= 28.0)).astype(int)
        elif name in ("Side-View MLP (6-feat)", "Side-View KAN (6-feat)"):
            m, sc = train_torch_binary("KAN" if "KAN" in name else "MLP", Xtr, ytr, epochs=50, seed=42)
            with torch.no_grad():
                yp_te = m(torch.tensor(sc.transform(Xte).astype(np.float32))).argmax(dim=1).numpy()
        else:
            sc = StandardScaler()
            Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
            clf = (
                KNeighborsClassifier(n_neighbors=7, weights="distance") if "KNN" in name
                else (SVC(C=2.0, kernel="rbf", random_state=42) if "SVM" in name else RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))
            )
            clf.fit(Xtr_s, ytr)
            yp_te = clf.predict(Xte_s)

        bench_rows.append({
            "Model": name,
            "Params": params,
            "CV5_Acc(%)": round(float(np.mean(cv_accs)), 2),
            "CV5_Std(%)": round(float(np.std(cv_accs)), 2),
            "CV5_F1(%)": round(float(np.mean(cv_f1s)), 2),
            "CV5_AUC": round(float(np.mean(cv_aucs)), 4),
            "Official_Test_Acc(%)": round(float(accuracy_score(yte, yp_te) * 100.0), 2),
            "CPU_Latency_us": round(float(lat_us), 1),
        })

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUT_DIR / "direction2_3keypoint_benchmark.csv", index=False, encoding="utf-8-sig")
    print("\n=== DIRECTION 2 (SIDE-VIEW 3-KEYPOINT) BENCHMARK ===")
    print(bench_df.to_string(index=False))

    # Fig 1: Side-view 3-Keypoint Angle Distributions (Good vs Bad)
    kpt_df["Status"] = kpt_df["label_good"].map({1: "Good (Thẳng lưng)", 0: "Bad (Cong/Cúi)"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.boxplot(data=kpt_df, x="Status", y="spine_deg", hue="Status", legend=False, ax=axes[0], palette=["#ef4444", "#22c55e"])
    axes[0].axhline(160.0, color="#1d4ed8", linestyle="--", label="Ngưỡng ALIGN (160°)")
    axes[0].set_title("Hướng 2: Góc căn chỉnh cột sống θ (Đầu–Vai–Hông)")
    axes[0].set_ylabel("Góc θ (°)")
    axes[0].legend()

    sns.boxplot(data=kpt_df, x="Status", y="neck_inc_deg", hue="Status", legend=False, ax=axes[1], palette=["#ef4444", "#22c55e"])
    axes[1].axhline(25.0, color="#1d4ed8", linestyle="--", label="Ngưỡng ISO 11226 (25°)")
    axes[1].set_title("Hướng 2: Góc nghiêng cổ so với phương thẳng đứng")
    axes[1].set_ylabel("Góc nghiêng cổ (°)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dir2_3kpt_angles.png", dpi=300)
    plt.close(fig)

    # Fig 2: Direction 2 Model Comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b_sort = bench_df.sort_values("CV5_Acc(%)", ascending=True)
    cols = ["#dc2626" if "KAN" in m else ("#2563eb" if "MLP" in m else "#64748b") for m in b_sort["Model"]]
    ax.barh(b_sort["Model"], b_sort["CV5_Acc(%)"], xerr=b_sort["CV5_Std(%)"], color=cols, capsize=4)
    ax.set_xlim(70, 102)
    ax.set_xlabel("Độ chính xác 5-Fold Stratified CV (%)")
    ax.set_title("Hướng 2 (Roboflow Side-View 3-Keypoint): So sánh 6 mô hình siêu nhẹ")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_dir2_model_comparison.png", dpi=300)
    plt.close(fig)

    with open(OUT_DIR / "direction2_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "roboflow_audit": audit_rows,
            "kpt3_total_samples": int(len(kpt_df)),
            "kpt3_benchmark": bench_rows,
        }, f, ensure_ascii=False, indent=2)
    print("\nSaved Direction 2 outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()
