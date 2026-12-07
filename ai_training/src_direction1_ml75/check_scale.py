"""
check_scale.py - So thang đo/phân bố của webcam với dữ liệu huấn luyện (MultiPosture).
Ngồi THẲNG, nhìn màn hình, giữ yên khoảng 15 giây khi chạy:  python check_scale.py
Tham chiếu: skeleton trung bình lớp TUP (class_means.json, lấy từ notebook) và thống kê StandardScaler
trong svm.joblib (trung bình/độ lệch chuẩn của 75 đặc trưng trên tập train).
"""
import json
import time
import warnings

import cv2
import mediapipe as mp
import numpy as np

from posture_core import BASE_DIR, LANDMARK_NAMES, frame_quality, landmarks_to_features, scale_metrics

SECONDS = 15


def collect():
    cap = cv2.VideoCapture(0)
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(BASE_DIR / "models" / "pose_landmarker_heavy.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    X, hips, t0, last = [], [], time.monotonic(), -1
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
        while time.monotonic() - t0 < SECONDS:
            ok, frame = cap.read()
            if not ok:
                break
            ts = max(int(time.monotonic() * 1000), last + 1)
            last = ts
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
            if res.pose_world_landmarks:
                x, vis = landmarks_to_features(res.pose_world_landmarks[0], res.pose_landmarks[0])
                up, hp = frame_quality(vis)
                if up >= 0.5:
                    X.append(x)
                    hips.append(hp)
            cv2.putText(frame, f"Ngoi thang, giu yen... {SECONDS - (time.monotonic() - t0):.0f}s", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("check_scale", frame)
            cv2.waitKey(1)
    cap.release()
    cv2.destroyAllWindows()
    return np.array(X), float(np.median(hips)) if hips else 0.0


def report(X, ref_tup, mean=None, std=None, hip_vis=None):
    live, ref = scale_metrics(X), scale_metrics(ref_tup.reshape(-1))
    print("\n== Kich thuoc co the (met): live / train-TUP / ti le ==")
    for k in live:
        r = live[k] / ref[k]
        print(f"  {k:15s} {live[k]:.3f} / {ref[k]:.3f} / {r:.2f}  {'OK' if 0.85 <= r <= 1.15 else '<-- LECH THANG DO'}")
    if mean is not None:
        z = (np.median(X, axis=0) - mean) / std
        names = [f"{n}_{a}" for n in LANDMARK_NAMES for a in "xyz"]
        print(f"\n== Lech phan bo (z-score so voi tap train; |z|>3 la bat thuong) ==\n  trung binh |z| = {np.mean(np.abs(z)):.2f}")
        for i in np.argsort(-np.abs(z))[:8]:
            print(f"  {names[i]:22s} z = {z[i]:+.2f}")
    if hip_vis is not None:
        print(f"\nDo tin cay trung vi cua hong: {hip_vis:.2f}  (thap = hong bi dem/ban che, la phong doan)")


if __name__ == "__main__":
    ref = np.array(json.load(open(BASE_DIR / "class_means.json"))["TUP"])
    mean = std = None
    try:
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc = joblib.load(BASE_DIR / "weight" / "svm.joblib")["pipeline"].named_steps["scaler"]
        mean, std = sc.mean_, sc.scale_
    except Exception as e:
        print("Khong doc duoc StandardScaler:", e)
    X, hv = collect()
    if len(X) < 30:
        raise SystemExit("Qua it frame hop le (can thay ro dau va vai).")
    report(X, ref, mean, std, hv)
