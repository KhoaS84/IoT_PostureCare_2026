"""Kiểm thử: (1) thứ tự đặc trưng, (2) state machine với chuỗi nhãn giả lập, (3) mô hình thật nếu nạp được."""
import json
import random
import warnings
from pathlib import Path

import numpy as np

from posture_core import (scale_metrics, BASE_DIR, AlertConfig, AlertStateMachine, PostureClassifier, State,
                          landmarks_to_features, frame_quality, LANDMARK_NAMES)

FPS = 15


# ---------------------------------------------------------------- 1. đặc trưng
class LM:
    def __init__(self, x, y, z, v=1.0):
        self.x, self.y, self.z, self.visibility, self.presence = x, y, z, v, v


def test_feature_order():
    world = [LM(i + 0.1, i + 0.2, i + 0.3) for i in range(33)]      # 33 điểm như MediaPipe
    x, vis = landmarks_to_features(world)
    assert x.shape == (75,) and vis.shape == (25,)
    assert list(x[:6]) == [0.1, 0.2, 0.3, 1.1, 1.2, 1.3]            # nose_xyz, left_eye_inner_xyz
    assert np.isclose(x[3 * LANDMARK_NAMES.index("right_hip") + 2], 24.3)
    print("[OK] thứ tự 75 đặc trưng (25 landmark đầu, x-y-z)")


# ---------------------------------------------------------------- 2. state machine
def simulate(segments, cfg=None, seed=0):
    """segments: [(giây, nhãn | None, tỉ lệ nhiễu)] -> list sự kiện (t, state, level)."""
    rnd, m, t, events, prev = random.Random(seed), AlertStateMachine(cfg or AlertConfig()), 0.0, [], None
    for dur, lab, noise in segments:
        for _ in range(int(dur * FPS)):
            cur = lab
            if lab is not None and rnd.random() < noise:
                cur = "TUP" if lab != "TUP" else "TLF"
            info = m.update(t, cur)
            key = (info["state"].value, info["level"])
            if key != prev:
                events.append((round(t, 1), *key))
                prev = key
            t += 1 / FPS
    return events


def first(events, state, level=None, after=0.0):
    for t, s, l in events:
        if s == state and (level is None or l == level) and t >= after:
            return t
    return None


def test_scenarios():
    # A: 20 s ngồi thẳng, 30 s nghiêng trước (5% nhiễu), 15 s ngồi thẳng
    ev = simulate([(20, "TUP", .05), (30, "TLF", .05), (15, "TUP", .05)])
    t_w, t_a1, t_a2, t_n = (first(ev, "WARNING"), first(ev, "ALERT", 1), first(ev, "ALERT", 2),
                            first(ev, "NORMAL", after=21))
    print("A:", ev)
    assert 20 <= t_w <= 24.5, t_w
    assert 29.5 <= t_a1 <= 34, t_a1             # ~10 s sau khi bắt đầu nghiêng (t=20)
    assert 39.5 <= t_a2 <= 44, t_a2             # ~20 s
    assert 50 < t_n <= 56.5, t_n                # hồi phục sau khi TUP ổn định ~4-5 s (nghiêng kết thúc t=50)
    print(f"[OK] A: theo dõi {t_w}s, nhắc nhở {t_a1}s, cảnh báo mạnh {t_a2}s, hồi phục {t_n}s")

    # B: nghiêng 8 s -> TUP 4 s -> nghiêng 8 s: KHÔNG cộng dồn -> không có ALERT
    ev = simulate([(10, "TUP", .05), (8, "TLF", .05), (4, "TUP", .05), (8, "TLL", .05), (10, "TUP", .05)])
    assert first(ev, "ALERT") is None, ev
    print("[OK] B: hai lần nghiêng ngắn, giữa có TUP 4 s -> không cảnh báo", ev)

    # C: nghiêng 8 s -> TUP chỉ 1 s -> nghiêng 8 s: coi là một đợt liên tục -> có ALERT
    ev = simulate([(10, "TUP", .05), (8, "TLF", .05), (1, "TUP", 0), (8, "TLF", .05), (10, "TUP", .05)])
    assert first(ev, "ALERT", 1) is not None, ev
    print("[OK] C: gián đoạn 1 s không reset đếm giờ", ev)

    # D: đang cảnh báo mà người rời đi 6 s -> về NORMAL
    ev = simulate([(5, "TUP", 0), (25, "TLB", .05), (7, None, 0)])
    assert ev[-1][1] == "NORMAL", ev
    print("[OK] D: mất người > 5 s -> NORMAL", ev[-1])

    # E: toàn frame không hợp lệ; F: đa số TUP, 15% nhãn sai rải rác -> luôn NORMAL
    assert all(s == "NORMAL" for _, s, _ in simulate([(30, None, 0)]))
    assert all(s == "NORMAL" for _, s, _ in simulate([(60, "TUP", .15)]))
    print("[OK] E/F: không có dữ liệu / nhiễu thưa -> không báo sai")

    # G: nhãn xen kẽ TLF/TLL (đều là sai) vẫn tính là một đợt sai liên tục
    rnd, m, t, got = random.Random(3), AlertStateMachine(), 0.0, 0
    for _ in range(25 * FPS):
        info = m.update(t, rnd.choice(["TLF", "TLL"]))
        got = max(got, info["level"])
        t += 1 / FPS
    assert got >= 1
    print("[OK] G: nhãn sai thay đổi giữa TLF/TLL vẫn được tính liên tục")


# ---------------------------------------------------------------- 3. mô hình thật
def test_real_models():
    path = BASE_DIR / "class_means.json"
    if not (BASE_DIR / "weight" / "metadata.json").exists() or not path.exists():
        print("[SKIP] không có thư mục weight/ hoặc class_means.json")
        return
    means = json.load(open(path))
    for mode in ("xgboost", "random_forest", "svm", "vote"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = PostureClassifier(mode)
                res = {k: clf.predict(np.array(v).reshape(-1))["label"] for k, v in means.items()}
        except Exception as e:                      # thiếu xgboost / sai phiên bản sklearn...
            print(f"[SKIP] {mode}: {type(e).__name__}: {str(e)[:110]}")
            continue
        ok = all(k == v for k, v in res.items())
        print(f"[{'OK' if ok else 'FAIL'}] {mode}: skeleton trung bình từng lớp -> {res}")


def test_scale_and_fallback():
    means = json.load(open(BASE_DIR / "class_means.json"))
    m = scale_metrics(np.array(means["TUP"]).reshape(-1))
    assert 0.30 < m["shoulder_width"] < 0.36 and 0.18 < m["hip_width"] < 0.24 and 0.38 < m["torso_length"] < 0.46, m
    big = scale_metrics(np.array(means["TUP"]).reshape(-1) * 1.2)
    assert abs(big["shoulder_width"] / m["shoulder_width"] - 1.2) < 1e-6
    print("[OK] scale_metrics:", {k: round(v, 3) for k, v in m.items()})
    # mô hình XGBoost nạp lỗi (ví dụ thiếu/sai phiên bản xgboost) -> tự dùng mô hình khác, không sập
    if (BASE_DIR / "weight" / "metadata.json").exists():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = PostureClassifier("xgboost")
        print(f"[OK] PostureClassifier('xgboost') dang dung '{clf.mode}'", clf.load_errors)


if __name__ == "__main__":
    test_scale_and_fallback()
    test_feature_order()
    test_scenarios()
    test_real_models()