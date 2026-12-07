"""
main.py - Nhận diện tư thế ngồi realtime (MediaPipe Pose Heavy -> 75 đặc trưng -> mô hình đã huấn luyện
          -> state machine cảnh báo).

Chạy:   python main.py                    (mặc định XGBoost)
        python main.py --model vote       (bỏ phiếu 3 mô hình)
        python main.py --camera 1 --no-sound
Phím:   Q = thoát
Cấu trúc thư mục:  main.py, posture_core.py, models/pose_landmarker_heavy.task, weight/*.joblib
"""
#https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

import argparse
import sys
import threading
import time

import cv2
import mediapipe as mp

from posture_core import (BASE_DIR, LABEL_VI, AlertConfig, AlertStateMachine, PostureClassifier,
                          State, frame_quality, landmarks_to_features)

MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_heavy.task"
MIN_UPPER_VIS = 0.5     # độ tin cậy trung bình của mũi, 2 tai, 2 vai; thấp hơn -> bỏ frame
MIN_CONF = 0.0          # đặt ~0.5 để bỏ frame mà XGBoost/RF không chắc chắn (SVM không có độ tin cậy)
REQUIRE_HIPS = False    # True: bỏ frame khi không thấy hông (xem ghi chú trong câu trả lời)
MIN_HIP_VIS = 0.3
DRAW_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
BONES = [(7, 11), (8, 12), (11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16)]


def beep():
    def _run():
        try:
            import winsound
            winsound.Beep(1000, 350)
            winsound.Beep(1400, 350)
        except Exception:
            sys.stdout.write("\a")
            sys.stdout.flush()
    threading.Thread(target=_run, daemon=True).start()


def put(img, text, y, color=(255, 255, 255), scale=0.65, thick=2):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgboost", choices=PostureClassifier.MODES)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-sound", action="store_true")
    args = ap.parse_args()

    clf = PostureClassifier(mode=args.model)
    machine = AlertStateMachine(AlertConfig())

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc webcam.")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    last_ts, last_level = -1, 0

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            h, w = frame.shape[:2]
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts

            # Suy luận trên ảnh GỐC (không lật gương) để khớp trái/phải của dữ liệu huấn luyện
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            label, conf, upper_v, hip_v, note = None, None, 0.0, 0.0, ""
            if res.pose_world_landmarks:
                x, vis = landmarks_to_features(res.pose_world_landmarks[0], res.pose_landmarks[0])
                upper_v, hip_v = frame_quality(vis)
                if upper_v < MIN_UPPER_VIS:
                    note = "Khong thay ro dau/vai"
                elif REQUIRE_HIPS and hip_v < MIN_HIP_VIS:
                    note = "Khong thay hong"
                else:
                    pred = clf.predict(x)
                    conf = pred["conf"]
                    if MIN_CONF > 0 and conf is not None and conf < MIN_CONF:
                        note = "Do tin cay thap"
                    else:
                        label = pred["label"]
            else:
                note = "Khong thay nguoi"

            info = machine.update(now, label)
            if info["play_sound"] and not args.no_sound:
                beep()
            if info["level"] != last_level:
                if info["level"]:
                    print(f"[{info['title']}] {info['message']}")
                last_level = info["level"]

            # ---- hiển thị (lật gương cho tự nhiên; chữ không dấu) ----
            disp = cv2.flip(frame, 1)
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                pt = {i: (int((1 - lm[i].x) * w), int(lm[i].y * h)) for i in DRAW_IDS}
                for a, b in BONES:
                    cv2.line(disp, pt[a], pt[b], (0, 255, 0), 2)
                for p in pt.values():
                    cv2.circle(disp, p, 4, (0, 200, 255), -1)

            if info["level"] >= 1:
                color = (0, 0, 255) if info["level"] == 2 else (0, 165, 255)
                cv2.rectangle(disp, (0, 0), (w, 95), color, -1)
                put(disp, info["title"], 32, (255, 255, 255), 0.8, 2)
                put(disp, info["message"], 68, (255, 255, 255), 0.65, 2)
                y0 = 125
            else:
                y0 = 30
            cur = f"{LABEL_VI.get(label, label)} ({conf:.0%})" if label and conf is not None else (
                LABEL_VI.get(label, "-") if label else f"- ({note})")
            put(disp, f"Tu the hien tai: {cur}", y0)
            put(disp, f"Trang thai: {info['state'].value}  |  sai lien tuc: {info['episode_s']:.0f}s  |  "
                      f"ti le sai: {info['bad_ratio']:.0%}", y0 + 28, (200, 255, 200))
            put(disp, f"Model: {clf.mode}  vis dau/vai {upper_v:.2f}  hong {hip_v:.2f}", y0 + 56,
                (200, 200, 200), 0.5, 1)
            if info["lost"]:
                put(disp, "Khong thay nguoi - da dat lai bo dem", y0 + 84, (0, 200, 255))

            cv2.imshow("Tu the ngoi", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()