from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
AI_ROOT = BASE_DIR.parent
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from project_paths import DATASETS_DIR, RPI_SYSTEM_DIR, ensure_sys_path, require_path

RPI_DIR = RPI_SYSTEM_DIR
ensure_sys_path(BASE_DIR, RPI_DIR)

from kan_numpy import PureNumpyPostureClassifier
from run_direction2_roboflow import extract_3kpt_features, train_torch_binary

FEAT_COLS = ["spine_deg", "torso_inc_deg", "neck_inc_deg", "head_offset", "sh_offset", "neck_torso_ratio"]


def main() -> None:
    kpt_zip = require_path(DATASETS_DIR / "sitting posture.v3i.yolov8.zip", hint="Roboflow 3-keypoint dataset")
    df = extract_3kpt_features(kpt_zip)
    X = df[FEAT_COLS].to_numpy(dtype=np.float32)
    y = df["label_good"].to_numpy(dtype=np.int64)

    tr_mask = df["split"].isin(["train", "valid"]).to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    model, scaler = train_torch_binary("KAN", X[tr_mask], y[tr_mask], epochs=60, seed=42)
    with torch.no_grad():
        te_logits = model(torch.tensor(scaler.transform(X[te_mask]).astype(np.float32)))
        te_acc = float((te_logits.argmax(dim=1).numpy() == y[te_mask]).mean() * 100.0)

    # Retrain on full 655 Roboflow samples for production RPi 5 deployment
    full_model, full_scaler = train_torch_binary("KAN", X, y, epochs=60, seed=42)

    out_path = RPI_DIR / "models" / "sideview_kan_np.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    l1, l2 = full_model.layer1, full_model.layer2
    np.savez_compressed(
        out_path,
        model_type=np.array("KAN"),
        classes=np.array(["BAD", "GOOD"]),
        scaler_mean=full_scaler.mean_.astype(np.float32),
        scaler_scale=full_scaler.scale_.astype(np.float32),
        spline_order=np.array(l1.spline_order, dtype=np.int32),
        l1_grid=l1.grid.detach().cpu().numpy().astype(np.float32),
        l1_base=l1.base_weight.detach().cpu().numpy().astype(np.float32),
        l1_spline=l1.spline_weight.detach().cpu().numpy().astype(np.float32),
        l2_grid=l2.grid.detach().cpu().numpy().astype(np.float32),
        l2_base=l2.base_weight.detach().cpu().numpy().astype(np.float32),
        l2_spline=l2.spline_weight.detach().cpu().numpy().astype(np.float32),
    )

    clf = PureNumpyPostureClassifier(out_path)
    with torch.no_grad():
        pt_probs = torch.softmax(full_model(torch.tensor(full_scaler.transform(X[:20]).astype(np.float32))), dim=-1).numpy()
    np_probs = np.array([clf.predict(x)[2] for x in X[:20]])
    max_diff = float(np.max(np.abs(pt_probs - np_probs)))
    print(f"Exported {out_path.name} ({out_path.stat().st_size} bytes) | Official Test Acc: {te_acc:.2f}% | Max PyTorch-NumPy diff: {max_diff:.2e}")
    assert max_diff < 1e-5


if __name__ == "__main__":
    main()
