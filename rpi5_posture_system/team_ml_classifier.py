"""25-Landmark (75-feature) Multi-View ML Posture Classifier wrapper for Raspberry Pi 5.

Integrates the team's trained weights from ``models/weight_multiview/`` (and ``models/weight/``):
  - 25 MediaPipe Pose World Landmarks (indices 0..24: head, eyes, ears, mouth, shoulders,
    elbows, wrists, hands, hips) -> 75 coordinates (x, y, z) in meters, hip-midpoint origin.
  - Supports ``xgboost``, ``svm``, ``random_forest``, and ``vote`` (3-model ensemble).
  - Applies SHA-256 integrity verification (I9) before loading any .joblib weight.
  - Includes cross-version scikit-learn SimpleImputer compatibility shim (1.6.x <-> 1.7-1.9+).
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from kan_numpy import verify_model_sha256

LANDMARK_NAMES_25 = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
]
N_LANDMARKS_25 = len(LANDMARK_NAMES_25)  # 25 -> 75 features
KEY_UPPER_25 = (0, 7, 8, 11, 12)
HIPS_25 = (23, 24)

# 11 visible upper-body + arm joints & bone connections (matches team main.py)
DRAW_IDS_11 = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
BONES_11 = [
    (0, 7),
    (0, 8),
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def _opt_float(v, default: float) -> float:
    return default if v is None else float(v)


def extract_25_landmarks(world_landmarks, image_landmarks=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 25 upper-body world landmarks (25, 3), flattened (75,), and visibility (25,)."""
    pts = list(world_landmarks)[:N_LANDMARKS_25]
    pts25 = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
    x75 = pts25.reshape(-1).astype(np.float64)
    src = list(image_landmarks)[:N_LANDMARKS_25] if image_landmarks is not None else pts
    vis = np.array(
        [
            min(_opt_float(getattr(p, "visibility", None), 1.0), _opt_float(getattr(p, "presence", None), 1.0))
            for p in src
        ],
        dtype=np.float32,
    )
    return pts25, x75, vis


def _patch_sklearn_compat(pipe) -> None:
    """Ensure scikit-learn 1.6.x pipelines run cleanly on 1.7-1.9+ and single-thread on RPi 5."""
    steps = getattr(pipe, "named_steps", {}) or {}
    for step in steps.values():
        if hasattr(step, "_fit_dtype") and not hasattr(step, "_fill_dtype"):
            step._fill_dtype = step._fit_dtype
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1


def _softmax_1d(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    s = s - np.max(s)
    e = np.exp(s)
    return (e / (np.sum(e) + 1e-12)).astype(np.float32)


class TeamML75Classifier:
    """Lazy-loading manager for the team's 75-feature (25-landmark) multi-view weights."""

    MODEL_FILES = {
        "xgboost": "xgboost.joblib",
        "svm": "svm.joblib",
        "random_forest": "random_forest.joblib",
    }

    def __init__(self, models_dir: str | Path, prefer_multiview: bool = True) -> None:
        self.models_dir = Path(models_dir).resolve()
        self.manifest_path = self.models_dir / "model_hashes.json"
        mv_dir = self.models_dir / "weight_multiview"
        fr_dir = self.models_dir / "weight"
        self.weight_dir = mv_dir if (prefer_multiview and (mv_dir / "metadata.json").exists()) else fr_dir
        self.available = (self.weight_dir / "metadata.json").exists()
        self.meta: dict = {}
        self.feature_names: list[str] = []
        self.classes: list[str] = ["TLB", "TLF", "TLL", "TLR", "TUP"]
        self._bundles: dict[str, dict] = {}
        self._errors: dict[str, str] = {}

        if self.available:
            self.meta = json.loads((self.weight_dir / "metadata.json").read_text(encoding="utf-8"))
            self.feature_names = list(self.meta.get("feature_names", []))
            self.classes = list(self.meta.get("classes", self.classes))

    def _load_one(self, name: str) -> dict | None:
        if name in self._bundles:
            return self._bundles[name]
        if not self.available or name not in self.MODEL_FILES:
            return None
        path = self.weight_dir / self.MODEL_FILES[name]
        if not path.exists():
            self._errors[name] = f"Missing {path.name}"
            return None
        try:
            verify_model_sha256(path, self.manifest_path)
            import joblib

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bundle = joblib.load(path)
            if list(bundle.get("feature_names", [])) != self.feature_names:
                raise RuntimeError(f"{path.name}: feature_names mismatch metadata.json")
            _patch_sklearn_compat(bundle["pipeline"])
            self._bundles[name] = bundle
            self._errors.pop(name, None)
            return bundle
        except Exception as exc:
            self._errors[name] = f"{type(exc).__name__}: {str(exc)[:180]}"
            return None

    def available_models(self) -> list[str]:
        if not self.available:
            return []
        out = []
        for k, fn in self.MODEL_FILES.items():
            if (self.weight_dir / fn).exists():
                out.append(k)
        return out

    def load_errors(self) -> dict[str, str]:
        return dict(self._errors)

    def _predict_single(self, name: str, X_df) -> tuple[str, np.ndarray] | None:
        bundle = self._load_one(name)
        if bundle is None:
            return None
        pipe = bundle["pipeline"]
        enc = bundle["label_encoder"]
        cls_list = [str(c) for c in enc.classes_]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_idx = int(pipe.predict(X_df)[0])
            label = str(enc.inverse_transform([pred_idx])[0])
            probs: np.ndarray | None = None
            if hasattr(pipe, "predict_proba"):
                try:
                    probs = np.asarray(pipe.predict_proba(X_df)[0], dtype=np.float32)
                except Exception:
                    probs = None
            if probs is None and hasattr(pipe, "decision_function"):
                try:
                    dec = np.asarray(pipe.decision_function(X_df)[0], dtype=np.float64)
                    if dec.size == len(cls_list):
                        probs = _softmax_1d(dec)
                except Exception:
                    probs = None
        if probs is None:
            probs = np.full(len(cls_list), 0.05 / max(1, len(cls_list) - 1), dtype=np.float32)
            probs[pred_idx] = 0.95
        return label, probs

    def predict(self, x75: np.ndarray, mode: str = "xgboost") -> tuple[str, float, np.ndarray, list[str], str]:
        """Predict posture label & probability vector from 75-feature vector.

        Returns ``(label, p_bad, probs_vec, classes, active_model_name)``.
        Falls back gracefully across ``xgboost -> svm -> random_forest`` if one library is missing.
        """
        import pandas as pd

        X_df = pd.DataFrame(np.asarray(x75, dtype=np.float64).reshape(1, -1), columns=self.feature_names)
        cls_list = list(self.classes)

        if mode == "vote":
            preds = []
            prob_sum = np.zeros(len(cls_list), dtype=np.float32)
            used = []
            for m in ("xgboost", "svm", "random_forest"):
                res = self._predict_single(m, X_df)
                if res is not None:
                    preds.append(res[0])
                    if res[1].size == len(cls_list):
                        prob_sum += res[1]
                    used.append(m)
            if not preds:
                raise RuntimeError(f"No 75-feature ML model available: {self._errors}")
            probs = (prob_sum / len(used)).astype(np.float32)
            counts = Counter(preds)
            top_label, top_cnt = counts.most_common(1)[0]
            label = top_label if top_cnt >= 2 or len(used) == 1 else preds[0]
            active_name = "+".join(used)
        else:
            order = [mode] + [m for m in ("xgboost", "svm", "random_forest") if m != mode]
            res = None
            active_name = mode
            for m in order:
                res = self._predict_single(m, X_df)
                if res is not None:
                    active_name = m
                    break
            if res is None:
                raise RuntimeError(f"No 75-feature ML model available: {self._errors}")
            label, probs = res

        tup_idx = cls_list.index("TUP") if "TUP" in cls_list else -1
        p_bad = float(1.0 - probs[tup_idx]) if tup_idx >= 0 else (0.05 if label == "TUP" else 0.90)
        return label, float(np.clip(p_bad, 0.0, 1.0)), probs, cls_list, active_name
