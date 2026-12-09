"""
posture_core.py - Phân loại tư thế thân trên (5 lớp, mô hình huấn luyện trên MultiPosture)
                  + bộ quản lý cảnh báo dạng state machine.

Đầu vào mô hình: 25 landmark đầu tiên (chỉ số 0..24) của POSE WORLD LANDMARKS,
mỗi điểm (x, y, z) theo mét, gốc ở giữa hông -> 75 đặc trưng, đúng thứ tự trong weight/metadata.json.
KHÔNG lật gương ảnh trước khi đưa vào MediaPipe (dữ liệu huấn luyện: left_x > 0).
"""
from __future__ import annotations

import json
import warnings
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
WEIGHT_DIR = BASE_DIR / "weight"

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear",
    "mouth_left", "mouth_right", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip",
]
N_LANDMARKS = len(LANDMARK_NAMES)
KEY_UPPER = (0, 7, 8, 11, 12)
HIPS = (23, 24)
GOOD_LABEL = "TUP"

LABEL_VI = {
    "TUP": "Ngoi thang",
    "TLB": "Ngua ra sau",
    "TLF": "Nghieng ve truoc",
    "TLR": "Nghieng sang phai",
    "TLL": "Nghieng sang trai",
}
ADVICE_VI = {
    "TLF": "Ban dang nghieng nguoi ve phia truoc. Hay ngoi thang lung.",
    "TLB": "Ban dang ngua nguoi ra sau qua nhieu. Hay ngoi thang lung.",
    "TLL": "Ban dang nghieng nguoi sang trai. Hay ngoi thang nguoi.",
    "TLR": "Ban dang nghieng nguoi sang phai. Hay ngoi thang nguoi.",
}

def _opt(v, default):
    return default if v is None else float(v)

def landmarks_to_features(world_landmarks, image_landmarks=None):
    """
    world_landmarks: result.pose_world_landmarks[0] (33 điểm, mét, gốc giữa hông)
    image_landmarks: result.pose_landmarks[0] (dùng lấy visibility; không có thì lấy từ world)
    Trả về (x: (75,), vis: (25,))
    """
    pts = list(world_landmarks)[:N_LANDMARKS]
    x = np.array([[p.x, p.y, p.z] for p in pts], dtype=float).reshape(-1)
    src = list(image_landmarks)[:N_LANDMARKS] if image_landmarks is not None else pts
    vis = np.array([min(_opt(getattr(p, "visibility", None), 1.0),
                        _opt(getattr(p, "presence", None), 1.0)) for p in src])
    return x, vis

def frame_quality(vis):
    """(độ tin cậy trung bình đầu+vai, độ tin cậy trung bình hông)."""
    return float(np.mean(vis[list(KEY_UPPER)])), float(np.mean(vis[list(HIPS)]))

class _NativeXGB:
    """Bọc mô hình XGBoost lưu bằng save_model() (xgboost_model.json) - ít phụ thuộc phiên bản hơn pickle."""
    named_steps = {}

    def __init__(self, path):
        from xgboost import XGBClassifier
        self.m = XGBClassifier()
        self.m.load_model(str(path))

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

class PostureClassifier:
    FILES = {"xgboost": "xgboost.joblib", "random_forest": "random_forest.joblib", "svm": "svm.joblib"}
    MODES = ("xgboost", "random_forest", "svm", "vote")
    NATIVE_XGB = "xgboost_model.json"

    def __init__(self, mode="xgboost", weight_dir=WEIGHT_DIR):
        if mode not in self.MODES:
            raise ValueError(f"mode phải thuộc {self.MODES}")
        self.weight_dir = Path(weight_dir)
        with open(self.weight_dir / "metadata.json", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.feature_names = self.meta["feature_names"]
        expected = [f"{n}_{a}" for n in LANDMARK_NAMES for a in "xyz"]
        if self.feature_names != expected:
            raise RuntimeError("Thứ tự đặc trưng trong metadata.json khác với 25 landmark đầu của MediaPipe.")
        self._warn_versions()

        wanted = ["xgboost", "random_forest", "svm"] if mode == "vote" else [mode]
        self.bundles, self.load_errors = {}, {}
        for n in wanted:
            self._try_load(n)
        if not self.bundles:
            for n in ("random_forest", "svm", "xgboost"):
                if n not in wanted and self._try_load(n):
                    break
        if not self.bundles:
            raise RuntimeError("Không nạp được mô hình nào:\n" +
                               "\n".join(f"  - {k}: {v}" for k, v in self.load_errors.items()))
        for n, err in self.load_errors.items():
            print(f"[CANH BAO] Khong nap duoc '{n}': {err}")
        if mode == "vote":
            self.mode = "vote" if len(self.bundles) >= 2 else next(iter(self.bundles))
        else:
            self.mode = mode if mode in self.bundles else next(iter(self.bundles))
        if self.mode != mode:
            print(f"[CANH BAO] Dang dung '{self.mode}' thay cho '{mode}'.")

    def _try_load(self, name):
        try:
            self.bundles[name] = self._load(name)
            return True
        except Exception as e:
            self.load_errors[name] = f"{type(e).__name__}: {str(e)[:200]}"
            return False

    def _warn_versions(self):
        try:
            import sklearn
            trained = self.meta.get("libraries", {}).get("scikit_learn")
            if trained and sklearn.__version__ != trained:
                warnings.warn(f"scikit-learn đang là {sklearn.__version__}, mô hình huấn luyện bằng {trained}. "
                              f"Hãy: pip install scikit-learn=={trained}")
        except ImportError:
            pass

    def _load(self, name):
        import joblib
        if name == "xgboost" and (self.weight_dir / self.NATIVE_XGB).exists():
            from sklearn.preprocessing import LabelEncoder
            enc = LabelEncoder().fit(self.meta["classes"])
            return {"pipeline": _NativeXGB(self.weight_dir / self.NATIVE_XGB), "label_encoder": enc}
        path = self.weight_dir / self.FILES[name]
        bundle = joblib.load(path)
        if list(bundle["feature_names"]) != self.feature_names:
            raise RuntimeError(f"{path.name}: feature_names không khớp metadata.json")
        for step in bundle["pipeline"].named_steps.values():
            if hasattr(step, "n_jobs"):
                step.n_jobs = 1
        return bundle

    def _predict_one(self, name, X):
        b = self.bundles[name]
        pipe = b["pipeline"]
        label = str(b["label_encoder"].inverse_transform([int(pipe.predict(X)[0])])[0])
        conf = None
        if name != "svm":
            try:
                conf = float(np.max(pipe.predict_proba(X)))
            except Exception:
                pass
        return label, conf

    def predict(self, x75):
        import pandas as pd
        X = pd.DataFrame(np.asarray(x75, dtype=float).reshape(1, -1), columns=self.feature_names)
        if self.mode != "vote":
            label, conf = self._predict_one(self.mode, X)
            return {"label": label, "conf": conf, "votes": {self.mode: label}}
        votes = {n: self._predict_one(n, X)[0] for n in self.bundles}
        top, cnt = Counter(votes.values()).most_common(1)[0]
        if cnt < 2:
            top, cnt = votes.get("xgboost", next(iter(votes.values()))), 1
        return {"label": top, "conf": cnt / len(votes), "votes": votes}

def scale_metrics(x75):
    """Các kích thước cơ thể (mét) từ world landmarks; trung vị theo các frame nếu x75 có nhiều hàng."""
    P = np.atleast_2d(np.asarray(x75, dtype=float)).reshape(-1, N_LANDMARKS, 3)
    d = lambda a, b: np.linalg.norm(a - b, axis=-1)
    sh_mid, hip_mid = (P[:, 11] + P[:, 12]) / 2, (P[:, 23] + P[:, 24]) / 2
    ear_mid = (P[:, 7] + P[:, 8]) / 2
    out = {"shoulder_width": d(P[:, 11], P[:, 12]), "hip_width": d(P[:, 23], P[:, 24]),
           "torso_length": d(sh_mid, hip_mid), "neck_length": d(ear_mid, sh_mid)}
    return {k: float(np.median(v)) for k, v in out.items()}

class State(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ALERT = "ALERT"

@dataclass
class AlertConfig:
    """Các mốc chỉ là tham số khởi đầu để thử nghiệm, KHÔNG phải ngưỡng y khoa."""
    window_s: float = 3.0
    bad_ratio: float = 0.8
    good_ratio: float = 0.8
    min_valid_frac: float = 0.5
    mild_after_s: float = 10.0
    strong_after_s: float = 20.0
    reset_good_s: float = 3.0
    recover_s: float = 5.0
    lost_s: float = 5.0
    sound_repeat_s: float = 30.0
    max_dt: float = 0.5

class AlertStateMachine:
    """
    Mỗi frame gọi update(t, label); label = nhãn dự đoán hoặc None (không thấy người/độ tin cậy thấp).
    Tư thế "sai" = mọi nhãn khác GOOD_LABEL (TUP). Thời gian KHÔNG cộng dồn qua các lần nghiêng
    nếu giữa chúng đã có đoạn TUP ổn định (reset_good_s hoặc recover_s).
    """

    def __init__(self, cfg: AlertConfig | None = None, good_label=GOOD_LABEL):
        self.cfg, self.good = cfg or AlertConfig(), good_label
        self.keep_s = max(self.cfg.window_s, self.cfg.reset_good_s, self.cfg.recover_s) + 1.0
        self.buf = deque()
        self.state, self.episode_start = State.NORMAL, None
        self.episode_counts, self.last_sound, self.last_valid_t = Counter(), None, None
        self.level = 0

    def _stats(self, t, span):
        good = bad = 0.0
        counts = Counter()
        for ti, wi, lab in self.buf:
            if t - ti > span or lab is None:
                continue
            if lab == self.good:
                good += wi
            else:
                bad += wi
                counts[lab] += wi
        return good, bad, counts

    def _reset(self):
        self.state, self.episode_start, self.last_sound = State.NORMAL, None, None
        self.episode_counts, self.level = Counter(), 0

    def update(self, t, label):
        c = self.cfg
        w = 0.0 if not self.buf else min(t - self.buf[-1][0], c.max_dt)
        self.buf.append((t, w, label))
        while self.buf and t - self.buf[0][0] > self.keep_s:
            self.buf.popleft()
        if self.last_valid_t is None or label is not None:
            self.last_valid_t = t
        lost = (t - self.last_valid_t) > c.lost_s

        g, b, _ = self._stats(t, c.window_s)
        valid = g + b
        bad_ratio = b / valid if valid > 0 else 0.0
        enough = valid >= c.min_valid_frac * c.window_s

        if lost:
            self._reset()
        elif self.state is State.NORMAL:
            if enough and bad_ratio >= c.bad_ratio:
                self.state, self.episode_start = State.WARNING, t - c.window_s
        else:
            if label is not None and label != self.good:
                self.episode_counts[label] += w
            span = c.reset_good_s if self.state is State.WARNING else c.recover_s
            g2, b2, _ = self._stats(t, span)
            v2 = g2 + b2
            if v2 >= c.min_valid_frac * span and g2 / v2 >= c.good_ratio:
                self._reset()
            else:
                still_bad = enough and bad_ratio >= c.bad_ratio
                elapsed_now = t - self.episode_start
                if self.state is State.WARNING and still_bad and elapsed_now >= c.mild_after_s:
                    self.state, self.level = State.ALERT, 1
                if self.state is State.ALERT and self.level == 1 and still_bad and elapsed_now >= c.strong_after_s:
                    self.level = 2

        elapsed = 0.0 if self.episode_start is None else t - self.episode_start
        level = self.level if self.state is State.ALERT else 0
        play_sound = False
        if level == 2 and (self.last_sound is None or t - self.last_sound >= c.sound_repeat_s):
            play_sound, self.last_sound = True, t

        dominant = self.episode_counts.most_common(1)[0][0] if self.episode_counts else None
        title = message = ""
        if level >= 1:
            advice = ADVICE_VI.get(dominant, "Hay ngoi thang lung.")
            title = (f"CANH BAO: SAI TU THE HON {int(c.strong_after_s)} GIAY!" if level == 2
                     else "NHAC NHO: BAN DANG NGOI SAI TU THE")
            message = advice
        return {"state": self.state, "level": level, "episode_s": elapsed, "bad_ratio": bad_ratio,
                "dominant": dominant, "title": title, "message": message,
                "play_sound": play_sound, "lost": lost}