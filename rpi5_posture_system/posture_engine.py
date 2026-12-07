from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import cv2
import numpy as np

from database import PostureDatabase
from hardware_alarm import HardwareAlarmManager
from kan_numpy import PureNumpyPostureClassifier, refresh_model_manifest, verify_model_sha256
from team_ml_classifier import BONES_11, DRAW_IDS_11, TeamML75Classifier, extract_25_landmarks
from temporal_alert_fsm import AlertConfig, PostureAlertFSM

VALID_DIRECTIONS = (
    "mv_xgboost",
    "mv_svm",
    "mv_rf",
    "mv_vote",
    "dir1_kan",
    "dir1_mlp",
    "dir2_align",
)
from upper_body_features import (
    MEDIAPIPE_UPPER_INDICES,
    UPPER_CLASS_NAMES_VI,
    biomech_dict,
    canonicalize_and_extract_features,
    compute_yaw_estimate_deg,
)

MODELS_DIR = Path(os.environ.get("POSTURE_MODELS_DIR", BASE_DIR / "models")).expanduser().resolve()


class LandmarkSmoother:
    def __init__(self, alpha: float = 0.45, min_alpha: float = 0.14, deadzone: float = 1.8) -> None:
        self.alpha = alpha
        self.min_alpha = min(min_alpha, alpha)
        self.deadzone = deadzone
        self._state: np.ndarray | None = None

    def update(self, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if self._state is None or self._state.shape != a.shape or self.alpha >= 0.999:
            self._state = a.copy()
        else:
            delta = float(np.mean(np.linalg.norm(a - self._state, axis=-1)))
            if delta < self.deadzone:
                eff = self.min_alpha
            else:
                t = min(1.0, (delta - self.deadzone) / 18.0)
                eff = self.min_alpha + t * (self.alpha - self.min_alpha)
            self._state = eff * a + (1.0 - eff) * self._state
        return self._state.copy()

    def reset(self) -> None:
        self._state = None


class FrameBuffer:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None

    def set(self, jpeg: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._cond.notify_all()

    def wait(self, timeout: float = 2.0) -> bytes | None:
        with self._cond:
            if self._jpeg is None:
                self._cond.wait(timeout)
            return self._jpeg

    def wait_next(self, timeout: float = 2.0) -> bytes | None:
        with self._cond:
            self._cond.wait(timeout)
            return self._jpeg


class DualPostureEngine:
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        direction: str = "mv_xgboost",
        pose_variant: str = "full",
        privacy_mode: bool = False,
        flip_h: bool = True,
        buzzer_pin: int = 17,
        target_fps: float = 12.0,
    ) -> None:
        self.width = width
        self.height = height
        self.direction = direction
        self.pose_variant = pose_variant
        self.privacy_mode = privacy_mode
        self.flip_h = flip_h
        self.allow_data_collection = True
        self.monitoring_active = True
        self.save_alarm_snapshots = True
        self.snapshot_skeleton_only = True
        self.started_epoch = time.time()
        self.last_heartbeat_epoch = self.started_epoch
        self.target_fps = max(2.0, min(30.0, float(target_fps)))

        self.frame_buffer = FrameBuffer()
        self._raw_lock = threading.Lock()
        self._latest_bgr: np.ndarray | None = None
        self._state_lock = threading.Lock()
        self._running = False
        self._reload_pose_flag = False
        self._paused_frame_sent = False
        self._last_logged_state: str = ""

        if not (MODELS_DIR / "model_hashes.json").exists():
            refresh_model_manifest(MODELS_DIR)
        self.kan_clf = PureNumpyPostureClassifier(MODELS_DIR / "upper_body_kan_np.npz")
        self.mlp_clf = PureNumpyPostureClassifier(MODELS_DIR / "upper_body_mlp_np.npz")
        sv_path = MODELS_DIR / "sideview_kan_np.npz"
        self.sideview_kan = PureNumpyPostureClassifier(sv_path) if sv_path.exists() else None
        self.ml75_clf = TeamML75Classifier(MODELS_DIR, prefer_multiview=True)
        self.active_ml_backend: str = self.direction
        self.smoother_2d = LandmarkSmoother(alpha=0.55, min_alpha=0.14, deadzone=2.2)
        self.smoother_25_2d = LandmarkSmoother(alpha=0.55, min_alpha=0.16, deadzone=2.2)
        self.smoother_3d = LandmarkSmoother(alpha=0.45, min_alpha=0.16, deadzone=0.012)
        self.smoother_25_3d = LandmarkSmoother(alpha=0.50, min_alpha=0.18, deadzone=0.010)
        self._dir2_side: str = "L"
        self._latest_pts25_3d: np.ndarray | None = None
        self._latest_yaw_deg: float = 0.0
        self._tup_ref_25 = self._load_tup_reference_25()

        self.fsm = PostureAlertFSM(AlertConfig.demo_preset())
        self.hardware = HardwareAlarmManager(buzzer_pin=buzzer_pin)
        self.snapshots_dir = BASE_DIR / "data" / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.db = PostureDatabase(BASE_DIR / "data" / "posture_logs.db")
        self.db.cleanup_old_data(retain_days=30, snapshots_root=self.snapshots_dir)
        self._cal_path = BASE_DIR / "data" / "calibration.json"
        self.calibration = self._load_calibration()
        self._latest_raw_angles: dict[str, float] | None = None

        self.dir2_min_spine_deg = 160.0
        self.dir2_max_torso_deg = 20.0
        self.dir2_max_neck_deg = 25.0

        self.camera_backend = "initializing"
        self.telemetry: dict = {
            "monitoring_active": self.monitoring_active,
            "direction": self.direction,
            "pose_variant": self.pose_variant,
            "privacy_mode": self.privacy_mode,
            "flip_h": self.flip_h,
            "allow_data_collection": self.allow_data_collection,
            "save_alarm_snapshots": self.save_alarm_snapshots,
            "snapshot_skeleton_only": self.snapshot_skeleton_only,
            "calibrated": self.calibration["calibrated"],
            "cal_offsets": {k: v for k, v in self.calibration.items() if k != "delta_75"},
            "camera_backend": self.camera_backend,
            "fps": 0.0,
            "pose_ms": 0.0,
            "clf_us": 0.0,
            "yaw_deg": 0.0,
            "hip_status": "AWAY",
            "angles": {
                "torso_pitch_deg": 0.0,
                "torso_roll_deg": 0.0,
                "neck_pitch_deg": 0.0,
                "neck_roll_deg": 0.0,
                "shoulder_slope_deg": 0.0,
                "approx_cva_deg": 90.0,
                "dir2_spine_deg": 180.0,
            },
            "probs": {},
            "label_vi": "Đang khởi động...",
            "fsm": self.fsm._snapshot(time.monotonic(), "AWAY", 0.0, False, False),
            "system": self.hardware.read_system_stats(),
            "last_alarm_epoch": 0.0,
        }
        self._last_db_log_ts = 0.0
        self._last_sys_poll_ts = 0.0
        self._cached_sys = self.hardware.read_system_stats()

    def _resolve_pose_task_path(self, variant: str) -> Path:
        names = (
            f"pose_landmarker_{variant}.task",
            "pose_landmarker_full.task",
            "pose_landmarker_lite.task",
            "pose_landmarker_heavy.task",
        )
        search_dirs = (MODELS_DIR, BASE_DIR, BASE_DIR.parent)
        candidates = [d / name for d in search_dirs for name in names]
        for p in candidates:
            if p.exists() and p.stat().st_size > 1_000_000:
                verify_model_sha256(p, MODELS_DIR / "model_hashes.json")
                return p.resolve()
        searched = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(f"No pose_landmarker_*.task found in: {searched}")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._capture_loop, name="camera-thread", daemon=True).start()
        threading.Thread(target=self._inference_loop, name="infer-thread", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        self.hardware.close()

    def update_config(self, payload: dict) -> dict:
        with self._state_lock:
            if payload.get("direction") in VALID_DIRECTIONS:
                self.direction = payload["direction"]
            if "privacy_mode" in payload:
                self.privacy_mode = bool(payload["privacy_mode"])
            if "flip_h" in payload:
                self.flip_h = bool(payload["flip_h"])
            if "allow_data_collection" in payload:
                self.allow_data_collection = bool(payload["allow_data_collection"])
            if "save_alarm_snapshots" in payload:
                self.save_alarm_snapshots = bool(payload["save_alarm_snapshots"])
            if "snapshot_skeleton_only" in payload:
                self.snapshot_skeleton_only = bool(payload["snapshot_skeleton_only"])
            if "monitoring_active" in payload:
                self._apply_monitoring_unlocked(bool(payload["monitoring_active"]))
            if payload.get("pose_variant") in ("lite", "full", "heavy") and payload["pose_variant"] != self.pose_variant:
                self.pose_variant = payload["pose_variant"]
                self._reload_pose_flag = True

            cfg = AlertConfig(**self.fsm.export_config())
            mode = str(payload.get("mode", "")).upper()
            if mode == "DEMO":
                cfg = AlertConfig.demo_preset()
            elif mode == "WORK":
                cfg = AlertConfig.work_preset()

            for name, lo, hi in (
                ("grace_sec", 1.0, 20.0),
                ("warning_sec", 2.0, 60.0),
                ("alarm_sec", 3.0, 180.0),
                ("cooldown_sec", 3.0, 120.0),
                ("reset_good_sec", 1.0, 10.0),
            ):
                if name in payload:
                    setattr(cfg, name, max(lo, min(hi, float(payload[name]))))
            if cfg.warning_sec > cfg.alarm_sec:
                cfg.warning_sec = max(1.0, cfg.alarm_sec * 0.6)
            self.fsm.set_config(cfg)
            return self.get_config()

    def _apply_monitoring_unlocked(self, active: bool) -> None:
        self.monitoring_active = bool(active)
        self.telemetry["monitoring_active"] = self.monitoring_active
        if not self.monitoring_active:
            self._paused_frame_sent = False
            self._last_logged_state = ""
            self.smoother_2d.reset()
            self.smoother_25_2d.reset()
            self.smoother_3d.reset()
            self.smoother_25_3d.reset()
            self.fsm.reset()
            with self._raw_lock:
                self._latest_bgr = None
            self.hardware.set_led("OFF")
            self.telemetry["fps"] = 0.0
            self.telemetry["label_vi"] = "Đang tạm dừng giám sát"
        else:
            self._paused_frame_sent = False

    def set_monitoring(self, active: bool) -> dict:
        with self._state_lock:
            self._apply_monitoring_unlocked(active)
            return {"ok": True, "monitoring_active": self.monitoring_active}

    def get_config(self) -> dict:
        return {
            "monitoring_active": self.monitoring_active,
            "direction": self.direction,
            "pose_variant": self.pose_variant,
            "privacy_mode": self.privacy_mode,
            "flip_h": self.flip_h,
            "allow_data_collection": self.allow_data_collection,
            "save_alarm_snapshots": self.save_alarm_snapshots,
            "snapshot_skeleton_only": self.snapshot_skeleton_only,
            "fsm_config": self.fsm.export_config(),
        }

    def get_keep_alive(self) -> dict:
        now = time.time()
        return {
            "alive": True,
            "monitoring_active": self.monitoring_active,
            "uptime_sec": round(now - self.started_epoch, 1),
            "last_heartbeat_epoch": round(self.last_heartbeat_epoch, 2),
            "camera_backend": self.camera_backend,
            "gpio_ready": self.hardware.gpio_available,
            "fps": self.telemetry.get("fps", 0.0),
        }

    def get_status(self) -> dict:
        with self._state_lock:
            return dict(self.telemetry)

    def snooze(self, minutes: float = 5.0) -> None:
        with self._state_lock:
            self.fsm.snooze(minutes=minutes)

    def _load_tup_reference_25(self) -> np.ndarray | None:
        for p in (
            MODELS_DIR / "weight_multiview" / "class_means.json",
            MODELS_DIR / "weight" / "class_means.json",
        ):
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if "TUP" in data and len(data["TUP"]) == 25:
                        return np.asarray(data["TUP"], dtype=np.float32)
                except Exception:
                    pass
        return None

    @staticmethod
    def _rotate_pts25_yaw(pts25: np.ndarray, yaw_deg: float) -> np.ndarray:
        r = math.radians(yaw_deg)
        c, s = math.cos(r), math.sin(r)
        hip = 0.5 * (pts25[23:24] + pts25[24:25])
        rel = pts25 - hip
        out = np.stack([c * rel[:, 0] + s * rel[:, 2], rel[:, 1], -s * rel[:, 0] + c * rel[:, 2]], axis=-1) + hip
        return out.astype(np.float32)

    def _load_calibration(self) -> dict:
        default = {
            "calibrated": False,
            "pitch_offset": 0.0,
            "roll_offset": 0.0,
            "neck_offset": 0.0,
            "slope_offset": 0.0,
            "nose_sh_ref": None,
            "delta_75": None,
        }
        if self._cal_path.exists():
            try:
                data = json.loads(self._cal_path.read_text(encoding="utf-8"))
                return {**default, **{k: data[k] for k in default if k in data}}
            except Exception:
                pass
        return default

    def calibrate_upright(self) -> dict:
        with self._state_lock:
            raw = self._latest_raw_angles
            if not raw:
                return {"ok": False, "message": "Chưa phát hiện người trong khung hình để hiệu chuẩn."}
            delta_75 = None
            if self._latest_pts25_3d is not None and self._tup_ref_25 is not None:
                ref_rot = self._rotate_pts25_yaw(self._tup_ref_25, self._latest_yaw_deg)
                delta = (self._latest_pts25_3d - ref_rot).reshape(-1)
                delta_75 = [round(float(v), 5) for v in delta]
            ns_ref = raw.get("nose_sh_ratio")
            self.calibration = {
                "calibrated": True,
                "pitch_offset": round(float(raw.get("torso_pitch_deg", 0.0)), 1),
                "roll_offset": round(float(raw.get("torso_roll_deg", 0.0)), 1),
                "neck_offset": round(float(raw.get("neck_pitch_deg", 0.0)), 1),
                "slope_offset": round(float(raw.get("shoulder_slope_deg", 0.0)), 1),
                "nose_sh_ref": round(float(ns_ref), 4) if ns_ref is not None and ns_ref > 0.05 else None,
                "delta_75": delta_75,
            }
            self._cal_path.parent.mkdir(parents=True, exist_ok=True)
            self._cal_path.write_text(json.dumps(self.calibration, indent=2), encoding="utf-8")
            return {"ok": True, "calibration": {k: v for k, v in self.calibration.items() if k != "delta_75"}}

    def reset_calibration(self) -> dict:
        with self._state_lock:
            self.calibration = {
                "calibrated": False,
                "pitch_offset": 0.0,
                "roll_offset": 0.0,
                "neck_offset": 0.0,
                "slope_offset": 0.0,
                "nose_sh_ref": None,
                "delta_75": None,
            }
            if self._cal_path.exists():
                self._cal_path.unlink(missing_ok=True)
            return {"ok": True, "calibration": {k: v for k, v in self.calibration.items() if k != "delta_75"}}

    @staticmethod
    def _compute_2d_shoulder_tilt_deg(pts7_2d: np.ndarray) -> float | None:
        l_sh, r_sh = pts7_2d[3], pts7_2d[4]
        dx = float(abs(l_sh[0] - r_sh[0]))
        if dx < 32.0:
            return None
        dy = float(l_sh[1] - r_sh[1])
        return round(-math.degrees(math.atan2(dy, dx)), 1)

    @staticmethod
    def _compute_nose_shoulder_ratio(pts7_2d: np.ndarray, pts7_3d: np.ndarray) -> float:
        # Normalized vertical distance from Nose to Midpoint of Shoulders (shrinks sharply on forward lean TLF)
        m_sh_3d = 0.5 * (pts7_3d[3] + pts7_3d[4])
        sh_w_3d = float(np.linalg.norm(pts7_3d[3] - pts7_3d[4]))
        r3d = float(m_sh_3d[1] - pts7_3d[0, 1]) / max(sh_w_3d, 0.15)

        l_sh, r_sh = pts7_2d[3], pts7_2d[4]
        sh_w_2d = float(np.linalg.norm(l_sh - r_sh))
        if sh_w_2d >= 36.0:
            m_sh_2d_y = 0.5 * float(l_sh[1] + r_sh[1])
            r2d = (m_sh_2d_y - float(pts7_2d[0, 1])) / sh_w_2d
            return round(0.55 * r2d + 0.45 * r3d, 4)
        return round(r3d, 4)

    def _apply_geometry_posture_fusion(
        self,
        label: str,
        p_bad: float,
        probs_map: dict[str, float],
        angles: dict,
    ) -> tuple[str, float, dict[str, float]]:
        """Combine ML predictions with two desk-resilient geometric cues:
        1. Shoulder tilt (shoulder_slope_deg) + torso roll -> cleanly separate TLL / TLR from TLF.
        2. Nose-to-shoulder-midpoint vertical shrinkage (nose_sh_drop_pct) when shoulders are level -> detect TLF.
        """
        slope = float(angles.get("shoulder_slope_deg", 0.0))
        roll = float(angles.get("torso_roll_deg", 0.0))
        pitch = float(angles.get("torso_pitch_deg", 0.0))
        drop_pct = float(angles.get("nose_sh_drop_pct", 0.0))
        abs_slope = abs(slope)
        abs_roll = abs(roll)

        def _shift_probs(target_lbl: str, conf: float) -> tuple[str, float, dict[str, float]]:
            new_probs = dict(probs_map)
            c_val = round(float(np.clip(conf, 0.62, 0.96)), 3)
            rem = max(0.02, 1.0 - c_val)
            other_keys = [k for k in new_probs if k != target_lbl]
            old_sum = sum(new_probs.get(k, 0.0) for k in other_keys)
            new_probs[target_lbl] = c_val
            for k in other_keys:
                if old_sum > 1e-6:
                    new_probs[k] = round(new_probs[k] / old_sum * rem, 3)
                else:
                    new_probs[k] = round(rem / max(1, len(other_keys)), 3)
            return target_lbl, float(np.clip(max(float(p_bad), c_val), 0.0, 1.0)), new_probs

        # 1. Lateral lean disambiguation via shoulder slope + roll (TLL vs TLR)
        if abs_slope >= 9.0 or abs_roll >= 12.0:
            lat_signal = (-slope * 1.25) + (roll * 0.75)
            lat_lbl = "TLL" if lat_signal > 0.0 else "TLR"
            strength = max(abs_slope, abs_roll * 0.85)
            lat_dominates_pitch = abs_slope >= 9.0 and abs_slope >= abs(pitch) * 0.45
            if (
                (label == "TLF" and (lat_dominates_pitch or abs_roll >= 13.0))
                or (label == "TUP" and (abs_slope >= 12.0 or abs_roll >= 15.0))
                or (label in ("TLL", "TLR") and label != lat_lbl and abs_slope >= 9.0)
            ):
                return _shift_probs(lat_lbl, 0.62 + (strength - 9.0) * 0.028)
            return label, p_bad, probs_map

        # 2. Forward lean detection via nose-to-shoulder-midpoint vertical shrinkage when shoulders are level
        if drop_pct >= 24.0 and label in ("TUP", "TLB"):
            conf = 0.66 + (drop_pct - 24.0) * 0.011
            return _shift_probs("TLF", conf)

        return label, p_bad, probs_map

    def _apply_ergonomic_guard(self, raw_label: str, probs: np.ndarray, classes: list[str], angles: dict) -> tuple[str, float, dict[str, float]]:
        pitch = float(angles.get("torso_pitch_deg", 0.0))
        roll = float(angles.get("torso_roll_deg", 0.0))
        neck = float(angles.get("neck_pitch_deg", 0.0))
        slope = abs(float(angles.get("shoulder_slope_deg", 0.0)))

        # ISO 11226:2000 & RULA physical safe-zone guard prevents false TLF alarms from desk camera tilt/domain shift
        phys_tlf = pitch >= 16.0 or neck >= 24.0
        phys_tlb = pitch <= -15.0
        phys_lat = abs(roll) >= 14.0 or slope >= 12.0

        probs_map = {c: round(float(p), 3) for c, p in zip(classes, probs)}
        p_bad = 1.0 - float(probs[classes.index("TUP")])
        label = raw_label

        if label == "TLF" and not phys_tlf:
            label = "TUP"
            p_bad = min(p_bad, max(0.05, pitch / 40.0))
        elif label == "TLB" and not phys_tlb:
            label = "TUP"
            p_bad = min(p_bad, max(0.05, abs(pitch) / 40.0))
        elif label in ("TLL", "TLR") and not phys_lat:
            label = "TUP"
            p_bad = min(p_bad, max(0.05, abs(roll) / 35.0))
        elif label == "TUP" and (pitch >= 22.0 or neck >= 30.0):
            label = "TLF"
            p_bad = max(p_bad, 0.82)

        if label == "TUP" and raw_label != "TUP":
            probs_map["TUP"] = round(max(0.75, 1.0 - p_bad), 3)
            probs_map[raw_label] = round(min(0.20, p_bad), 3)
        return label, float(np.clip(p_bad, 0.0, 1.0)), probs_map

    def test_alarm(self) -> None:
        self.hardware.trigger_alarm(duration_sec=0.35, pulses=2)
        with self._state_lock:
            self.telemetry["last_alarm_epoch"] = time.time()

    def _capture_loop(self) -> None:
        picam2 = None
        cap = None
        try:
            from picamera2 import Picamera2

            picam2 = Picamera2()
            # Full-FoV 2x2 binned sensor readout prevents ov5647 center-crop so hips stay in view
            try:
                cfg = picam2.create_video_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"},
                    sensor={"output_size": (1296, 972)},
                )
            except Exception:
                cfg = picam2.create_video_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"}
                )
            picam2.configure(cfg)
            picam2.start()
            time.sleep(0.5)
            self.camera_backend = "Picamera2 (Full-FoV CSI)"
        except Exception:
            picam2 = None
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.camera_backend = "OpenCV USB"
            else:
                self.camera_backend = "Standby"

        try:
            while self._running:
                if not self.monitoring_active:
                    time.sleep(0.15)
                    continue
                frame_bgr = None
                if picam2 is not None:
                    frame_bgr = picam2.capture_array()
                elif cap is not None and cap.isOpened():
                    ok, f = cap.read()
                    if ok:
                        frame_bgr = f
                else:
                    frame_bgr = np.full((self.height, self.width, 3), 248, dtype=np.uint8)
                    cv2.putText(frame_bgr, "NO CAMERA SIGNAL", (180, self.height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 116, 139), 2)
                    time.sleep(0.2)

                if frame_bgr is not None:
                    with self._raw_lock:
                        self._latest_bgr = frame_bgr
                else:
                    time.sleep(0.02)
        finally:
            if picam2 is not None:
                try:
                    picam2.stop()
                    picam2.close()
                except Exception:
                    pass
            if cap is not None:
                cap.release()

    def _resolve_upper_body_points_2d(self, norm_lms, w: int, h: int) -> tuple[np.ndarray, bool]:
        raw_2d = np.array([[norm_lms[i].x * w, norm_lms[i].y * h] for i in MEDIAPIPE_UPPER_INDICES], dtype=np.float32)
        l_hip_ok = norm_lms[23].visibility >= 0.35 and 0.02 <= norm_lms[23].y <= 0.99
        r_hip_ok = norm_lms[24].visibility >= 0.35 and 0.02 <= norm_lms[24].y <= 0.99
        hips_estimated = not (l_hip_ok and r_hip_ok)

        if hips_estimated:
            l_sh, r_sh = raw_2d[3], raw_2d[4]
            sh_w = max(float(np.linalg.norm(l_sh - r_sh)), 55.0)
            torso_h = sh_w * 1.32
            if not l_hip_ok:
                raw_2d[5] = np.array([l_sh[0] * 0.85 + r_sh[0] * 0.15, min(h - 10.0, l_sh[1] + torso_h)], dtype=np.float32)
            if not r_hip_ok:
                raw_2d[6] = np.array([r_sh[0] * 0.85 + l_sh[0] * 0.15, min(h - 10.0, r_sh[1] + torso_h)], dtype=np.float32)

        return self.smoother_2d.update(raw_2d), hips_estimated

    def _eval_direction2_align(self, pts7_2d: np.ndarray, norm_lms) -> tuple[str, float, dict, tuple]:
        vis_l = (norm_lms[7].visibility + norm_lms[11].visibility + norm_lms[23].visibility) / 3.0
        vis_r = (norm_lms[8].visibility + norm_lms[12].visibility + norm_lms[24].visibility) / 3.0
        side = getattr(self, "_dir2_side", "L")
        if side == "L" and vis_r > vis_l + 0.14:
            side = "R"
        elif side == "R" and vis_l > vis_r + 0.14:
            side = "L"
        self._dir2_side = side

        if side == "L":
            p_ear, p_sh, p_hip = pts7_2d[1], pts7_2d[3], pts7_2d[5]
        else:
            p_ear, p_sh, p_hip = pts7_2d[2], pts7_2d[4], pts7_2d[6]

        v_h = p_sh - p_hip
        v_e = p_ear - p_sh
        nh = float(np.linalg.norm(v_h)) + 1e-6
        ne = float(np.linalg.norm(v_e)) + 1e-6

        spine_deg = math.degrees(math.acos(float(np.clip(np.dot(-v_h, v_e) / (nh * ne), -1.0, 1.0))))
        v_up = np.array([0.0, -1.0], dtype=np.float32)
        torso_inc = math.degrees(math.acos(float(np.clip(np.dot(v_h, v_up) / nh, -1.0, 1.0))))
        neck_inc = math.degrees(math.acos(float(np.clip(np.dot(v_e, v_up) / ne, -1.0, 1.0))))

        # Deviation of mid-spine/shoulder off straight Hip->Ear line (reveals curved back clearly)
        v_line = p_ear - p_hip
        n_line = float(np.linalg.norm(v_line)) + 1e-6
        t_proj = float(np.clip(np.dot(p_sh - p_hip, v_line) / (n_line * n_line), 0.15, 0.85))
        p_proj = p_hip + t_proj * v_line
        dev_vec = p_sh - p_proj
        bend_pct = round(float(np.linalg.norm(dev_vec)) / n_line * 100.0, 1)
        p_bend = 0.25 * p_hip + 0.50 * p_sh + 0.25 * p_ear + 0.35 * dev_vec

        facing = 1.0 if (pts7_2d[0][0] - p_ear[0]) >= 0 else -1.0
        signed_torso = torso_inc * (1.0 if ((p_sh[0] - p_hip[0]) * facing) >= 0 else -1.0)
        signed_neck = neck_inc * (1.0 if ((p_ear[0] - p_sh[0]) * facing) >= 0 else -1.0)

        head_offset = abs(float(p_ear[0] - p_hip[0])) / nh
        sh_offset = abs(float(p_sh[0] - p_hip[0])) / nh
        neck_torso_ratio = ne / nh

        rule_bad = (
            spine_deg < self.dir2_min_spine_deg
            or torso_inc > self.dir2_max_torso_deg
            or neck_inc > self.dir2_max_neck_deg
        )

        sv_clf = getattr(self, "sideview_kan", None)
        if sv_clf is not None:
            feat6 = np.array([spine_deg, torso_inc, neck_inc, head_offset, sh_offset, neck_torso_ratio], dtype=np.float32)
            _, _, probs = sv_clf.predict(feat6)
            kan_p_bad = float(probs[0])  # classes=["BAD", "GOOD"]
            if rule_bad:
                p_bad = max(kan_p_bad, 0.78)
            elif spine_deg >= 165.0 and torso_inc <= 16.0 and neck_inc <= 22.0:
                p_bad = min(kan_p_bad, 0.25)
            else:
                p_bad = kan_p_bad
            is_bad = p_bad >= 0.55
        else:
            is_bad = rule_bad
            if not is_bad:
                p_bad = max(0.05, min(0.30, (180.0 - spine_deg) / 60.0))
            else:
                sev = max(
                    (self.dir2_min_spine_deg - spine_deg) / 25.0,
                    (torso_inc - self.dir2_max_torso_deg) / 20.0,
                    (neck_inc - self.dir2_max_neck_deg) / 20.0,
                )
                p_bad = float(np.clip(0.75 + 0.23 * max(0.0, sev), 0.72, 0.99))

        label = "TUP" if not is_bad else ("TLB" if signed_torso < -12.0 else "TLF")

        return label, float(np.clip(p_bad, 0.0, 1.0)), {
            "torso_pitch_deg": round(signed_torso, 1),
            "torso_roll_deg": 0.0,
            "neck_pitch_deg": round(signed_neck, 1),
            "neck_roll_deg": 0.0,
            "shoulder_slope_deg": 0.0,
            "approx_cva_deg": round(max(10.0, 90.0 - neck_inc), 1),
            "dir2_spine_deg": round(spine_deg, 1),
            "dir2_bend_pct": bend_pct,
            "dir2_side": side,
        }, (p_ear, p_sh, p_hip, p_bend, p_proj, bend_pct)

    def _resolve_upper_body_points_3d(self, world_lms, hips_estimated: bool) -> np.ndarray:
        raw_3d = np.array(
            [[world_lms[i].x, world_lms[i].y, world_lms[i].z] for i in MEDIAPIPE_UPPER_INDICES],
            dtype=np.float32,
        )
        if hips_estimated:
            sh_mid = 0.5 * (raw_3d[3] + raw_3d[4])
            hip_mid = 0.5 * (raw_3d[5] + raw_3d[6])
            sh_vec = raw_3d[3] - raw_3d[4]
            sh_w = max(float(np.linalg.norm(sh_vec)), 0.28)
            if (hip_mid[1] - sh_mid[1]) < 0.18 or float(np.linalg.norm(raw_3d[5] - raw_3d[6])) < 0.08:
                u = sh_vec / (float(np.linalg.norm(sh_vec)) + 1e-6)
                base_hip = np.array([sh_mid[0], sh_mid[1] + sh_w * 1.25, sh_mid[2]], dtype=np.float32)
                raw_3d[5] = base_hip + u * (sh_w * 0.32)
                raw_3d[6] = base_hip - u * (sh_w * 0.32)
        return self.smoother_3d.update(raw_3d)

    def _inference_loop(self) -> None:
        import mediapipe as mp

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        landmarker = None
        last_ts_ms = -1
        fps_t0 = time.monotonic()
        fps_frames = 0
        fps_val = 0.0

        def _create_landmarker():
            task_path = self._resolve_pose_task_path(self.pose_variant)
            opts = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(task_path)),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.50,
                min_pose_presence_confidence=0.50,
                min_tracking_confidence=0.50,
            )
            return PoseLandmarker.create_from_options(opts)

        try:
            landmarker = _create_landmarker()
            while self._running:
                if not self.monitoring_active:
                    if not self._paused_frame_sent:
                        paused_img = np.full((self.height, self.width, 3), (248, 250, 252), dtype=np.uint8)
                        cv2.putText(paused_img, "MONITORING PAUSED", (165, self.height // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (71, 85, 105), 2, cv2.LINE_AA)
                        cv2.putText(paused_img, "Camera & AI are idle (Power Save + Privacy)", (118, self.height // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 116, 139), 1, cv2.LINE_AA)
                        ok_p, buf_p = cv2.imencode(".jpg", paused_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok_p:
                            self.frame_buffer.set(buf_p.tobytes())
                        self._paused_frame_sent = True
                    self.hardware.set_led("OFF")
                    self.last_heartbeat_epoch = time.time()
                    now_mono = time.monotonic()
                    with self._state_lock:
                        self.telemetry["monitoring_active"] = False
                        self.telemetry["fps"] = 0.0
                        self.telemetry["label_vi"] = "Đang tạm dừng giám sát"
                        self.telemetry["fsm"] = self.fsm._snapshot(now_mono, "AWAY", 0.0, False, False)
                    time.sleep(0.2)
                    continue

                if self._reload_pose_flag:
                    self._reload_pose_flag = False
                    try:
                        landmarker.close()
                    except Exception:
                        pass
                    landmarker = _create_landmarker()
                    self.smoother_2d.reset()
                    self.smoother_25_2d.reset()
                    self.smoother_3d.reset()
                    self.smoother_25_3d.reset()
                    last_ts_ms = -1

                with self._raw_lock:
                    frame_bgr = None if self._latest_bgr is None else self._latest_bgr.copy()

                if frame_bgr is None:
                    time.sleep(0.02)
                    continue

                t_loop0 = time.perf_counter()
                h, w = frame_bgr.shape[:2]
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                ts_ms = max(int(time.monotonic() * 1000), last_ts_ms + 1)
                last_ts_ms = ts_ms

                t_pose0 = time.perf_counter()
                result = landmarker.detect_for_video(mp_img, ts_ms)
                pose_ms = (time.perf_counter() - t_pose0) * 1000.0

                if self.privacy_mode:
                    canvas = np.full((h, w, 3), (252, 250, 248), dtype=np.uint8)
                    for gx in range(0, w, 48):
                        cv2.line(canvas, (gx, 0), (gx, h), (236, 232, 226), 1)
                    for gy in range(0, h, 48):
                        cv2.line(canvas, (0, gy), (w, gy), (236, 232, 226), 1)
                else:
                    canvas = cv2.flip(frame_bgr, 1) if self.flip_h else frame_bgr

                def _mirror_pts(arr: np.ndarray) -> np.ndarray:
                    if not self.flip_h:
                        return arr
                    out = np.array(arr, dtype=np.float32, copy=True)
                    out[..., 0] = (w - 1.0) - out[..., 0]
                    return out

                person_detected = False
                pred_label = "AWAY"
                p_bad = 0.0
                probs_map: dict[str, float] = {}
                angles_info = dict(self.telemetry["angles"])
                yaw_deg = 0.0
                hip_status = "AWAY"
                clf_us = 0.0
                j25_3d_list: list[list[float]] | None = None
                pts7_2d_last: np.ndarray | None = None
                pts25_2d_last: np.ndarray | None = None
                hips_est_last = False
                dir2_draw_last = None

                with self._state_lock:
                    cur_dir = self.direction

                if result.pose_landmarks and result.pose_world_landmarks:
                    norm_lms = result.pose_landmarks[0]
                    world_lms = result.pose_world_landmarks[0]
                    upper_vis = float(np.mean([norm_lms[i].visibility for i in (0, 7, 8, 11, 12)]))

                    if upper_vis >= 0.45:
                        person_detected = True
                        pts7_2d, hips_estimated = self._resolve_upper_body_points_2d(norm_lms, w, h)
                        raw_25_2d = np.array([[norm_lms[i].x * w, norm_lms[i].y * h] for i in range(25)], dtype=np.float32)
                        pts25_2d = self.smoother_25_2d.update(raw_25_2d)
                        pts7_2d_last = pts7_2d
                        pts25_2d_last = pts25_2d
                        hips_est_last = hips_estimated
                        hip_status = "ESTIMATED" if hips_estimated else "DETECTED"

                        t_clf0 = time.perf_counter()
                        pts25_3d_raw, _, _ = extract_25_landmarks(world_lms, norm_lms)
                        pts25_3d = self.smoother_25_3d.update(pts25_3d_raw)
                        x75 = pts25_3d.reshape(-1).astype(np.float64)
                        j25_3d_list = pts25_3d.tolist()
                        j7_3d = self._resolve_upper_body_points_3d(world_lms, hips_estimated)
                        self._latest_pts25_3d = pts25_3d.copy()

                        if cur_dir.startswith("mv_") and self.ml75_clf.available:
                            yaw_deg = compute_yaw_estimate_deg(j7_3d)
                            self._latest_yaw_deg = yaw_deg
                            feat27, bio6 = canonicalize_and_extract_features(j7_3d)
                            raw_angles = biomech_dict(bio6)
                            sh2d = self._compute_2d_shoulder_tilt_deg(pts7_2d)
                            if sh2d is not None:
                                raw_angles["shoulder_slope_deg"] = round(0.65 * sh2d + 0.35 * raw_angles["shoulder_slope_deg"], 1)
                            ns_ratio = self._compute_nose_shoulder_ratio(pts7_2d, j7_3d)
                            raw_angles["nose_sh_ratio"] = ns_ratio
                            self._latest_raw_angles = dict(raw_angles)
                            cal = self.calibration
                            adj_pitch = round(raw_angles["torso_pitch_deg"] - cal["pitch_offset"], 1)
                            adj_roll = round(raw_angles["torso_roll_deg"] - cal["roll_offset"], 1)
                            adj_neck = round(raw_angles["neck_pitch_deg"] - cal["neck_offset"], 1)
                            adj_slope = round(raw_angles["shoulder_slope_deg"] - cal.get("slope_offset", 0.0), 1)
                            ns_ref = cal.get("nose_sh_ref") or 0.42
                            ns_drop_pct = round((ns_ref - ns_ratio) / max(ns_ref, 0.1) * 100.0, 1)
                            angles_info = {
                                **raw_angles,
                                "torso_pitch_deg": adj_pitch,
                                "torso_roll_deg": adj_roll,
                                "neck_pitch_deg": adj_neck,
                                "shoulder_slope_deg": adj_slope,
                                "nose_sh_ratio": ns_ratio,
                                "nose_sh_drop_pct": ns_drop_pct,
                                "approx_cva_deg": round(max(10.0, min(90.0, 90.0 - adj_neck)), 1),
                                "dir2_spine_deg": round(180.0 - abs(adj_pitch), 1),
                            }
                            ml_mode_map = {
                                "mv_xgboost": "xgboost",
                                "mv_svm": "svm",
                                "mv_rf": "random_forest",
                                "mv_vote": "vote",
                            }
                            try:
                                x75_eval = x75
                                if cal.get("calibrated") and cal.get("delta_75") and len(cal["delta_75"]) == 75:
                                    x75_eval = x75 - np.asarray(cal["delta_75"], dtype=np.float64)
                                pred_label, p_bad, probs, cls_list, used_name = self.ml75_clf.predict(x75_eval, mode=ml_mode_map[cur_dir])
                                self.active_ml_backend = f"mv_{used_name}"
                                probs_map = {c: round(float(p), 3) for c, p in zip(cls_list, probs)}
                                pred_label, p_bad, probs_map = self._apply_geometry_posture_fusion(
                                    pred_label, p_bad, probs_map, angles_info
                                )
                            except Exception:
                                raw_label, _, probs = self.kan_clf.predict(feat27)
                                self.active_ml_backend = "dir1_kan_fallback"
                                pred_label, p_bad, probs_map = self._apply_ergonomic_guard(
                                    raw_label, probs, self.kan_clf.classes, angles_info
                                )
                                pred_label, p_bad, probs_map = self._apply_geometry_posture_fusion(
                                    pred_label, p_bad, probs_map, angles_info
                                )
                            self._draw_upper_body_skeleton(
                                canvas, _mirror_pts(pts7_2d), pred_label, hips_estimated, dir2_pts=None, pts25_2d=_mirror_pts(pts25_2d)
                            )
                        elif cur_dir in ("dir1_kan", "dir1_mlp"):
                            yaw_deg = compute_yaw_estimate_deg(j7_3d)
                            feat27, bio6 = canonicalize_and_extract_features(j7_3d)
                            raw_angles = biomech_dict(bio6)
                            sh2d = self._compute_2d_shoulder_tilt_deg(pts7_2d)
                            if sh2d is not None:
                                raw_angles["shoulder_slope_deg"] = round(0.65 * sh2d + 0.35 * raw_angles["shoulder_slope_deg"], 1)
                            ns_ratio = self._compute_nose_shoulder_ratio(pts7_2d, j7_3d)
                            raw_angles["nose_sh_ratio"] = ns_ratio
                            self._latest_raw_angles = dict(raw_angles)
                            cal = self.calibration
                            adj_pitch = round(raw_angles["torso_pitch_deg"] - cal["pitch_offset"], 1)
                            adj_roll = round(raw_angles["torso_roll_deg"] - cal["roll_offset"], 1)
                            adj_neck = round(raw_angles["neck_pitch_deg"] - cal["neck_offset"], 1)
                            adj_slope = round(raw_angles["shoulder_slope_deg"] - cal.get("slope_offset", 0.0), 1)
                            ns_ref = cal.get("nose_sh_ref") or 0.42
                            ns_drop_pct = round((ns_ref - ns_ratio) / max(ns_ref, 0.1) * 100.0, 1)
                            angles_info = {
                                **raw_angles,
                                "torso_pitch_deg": adj_pitch,
                                "torso_roll_deg": adj_roll,
                                "neck_pitch_deg": adj_neck,
                                "shoulder_slope_deg": adj_slope,
                                "nose_sh_ratio": ns_ratio,
                                "nose_sh_drop_pct": ns_drop_pct,
                                "approx_cva_deg": round(max(10.0, min(90.0, 90.0 - adj_neck)), 1),
                                "dir2_spine_deg": round(180.0 - abs(adj_pitch), 1),
                            }

                            clf = self.kan_clf if cur_dir == "dir1_kan" else self.mlp_clf
                            self.active_ml_backend = cur_dir
                            raw_label, _, probs = clf.predict(feat27)
                            pred_label, p_bad, probs_map = self._apply_ergonomic_guard(
                                raw_label, probs, clf.classes, angles_info
                            )
                            pred_label, p_bad, probs_map = self._apply_geometry_posture_fusion(
                                pred_label, p_bad, probs_map, angles_info
                            )
                            self._draw_upper_body_skeleton(
                                canvas, _mirror_pts(pts7_2d), pred_label, hips_estimated, dir2_pts=None, pts25_2d=_mirror_pts(pts25_2d)
                            )
                        else:
                            self.active_ml_backend = "dir2_align"
                            pred_label, p_bad, angles_info, dir2_pts = self._eval_direction2_align(pts7_2d, norm_lms)
                            self._latest_raw_angles = dict(angles_info)
                            probs_map = {"TUP": round(1.0 - p_bad, 3), pred_label: round(p_bad, 3)}
                            yaw_deg = 90.0
                            draw_d2 = tuple(_mirror_pts(p) for p in dir2_pts[:5]) + (dir2_pts[5],)
                            dir2_draw_last = draw_d2
                            self._draw_upper_body_skeleton(
                                canvas, _mirror_pts(pts7_2d), pred_label, hips_estimated, dir2_pts=draw_d2, pts25_2d=None
                            )
                        clf_us = (time.perf_counter() - t_clf0) * 1e6
                    else:
                        self.smoother_2d.reset()
                        self.smoother_25_2d.reset()
                        self.smoother_3d.reset()
                        self.smoother_25_3d.reset()
                else:
                    self.smoother_2d.reset()
                    self.smoother_25_2d.reset()
                    self.smoother_3d.reset()
                    self.smoother_25_3d.reset()

                now_mono = time.monotonic()
                with self._state_lock:
                    fsm_snap = self.fsm.update(person_detected, p_bad, pred_label, now=now_mono)

                self.hardware.set_led(fsm_snap["led_color"])
                if fsm_snap["trigger_beep"]:
                    self.hardware.trigger_alarm(duration_sec=0.35, pulses=2)

                ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    self.frame_buffer.set(buf.tobytes())

                fps_frames += 1
                if (now_mono - fps_t0) >= 1.0:
                    fps_val = fps_frames / (now_mono - fps_t0)
                    fps_frames = 0
                    fps_t0 = now_mono

                if (now_mono - self._last_sys_poll_ts) >= 2.0:
                    self._cached_sys = self.hardware.read_system_stats()
                    self._last_sys_poll_ts = now_mono

                cur_state = fsm_snap["state"]
                state_changed = cur_state != self._last_logged_state
                should_log = (
                    self.allow_data_collection
                    and (
                        fsm_snap["trigger_beep"]
                        or (person_detected and (state_changed or (now_mono - self._last_db_log_ts) >= 4.0))
                        or ((not person_detected) and state_changed and self._last_logged_state != "")
                    )
                )
                if should_log:
                    rel_img_path = ""
                    if fsm_snap["trigger_beep"] and self.save_alarm_snapshots:
                        rel_img_path = self._save_alarm_snapshot(
                            canvas, pts7_2d_last, pred_label, hips_est_last, dir2_draw_last, _mirror_pts, pts25_2d=pts25_2d_last
                        )
                    self.db.log_sample(
                        direction=cur_dir,
                        state=cur_state,
                        label=pred_label,
                        p_bad=fsm_snap["smooth_p_bad"],
                        torso_pitch=angles_info.get("torso_pitch_deg", 0.0),
                        torso_roll=angles_info.get("torso_roll_deg", 0.0),
                        cva_deg=angles_info.get("approx_cva_deg", 90.0),
                        yaw_deg=yaw_deg,
                        alarm_fired=fsm_snap["trigger_beep"],
                        keypoints_3d=j25_3d_list,
                        image_path=rel_img_path,
                    )
                    self._last_db_log_ts = now_mono
                    self._last_logged_state = cur_state

                self.last_heartbeat_epoch = time.time()
                with self._state_lock:
                    self.telemetry = {
                        "monitoring_active": self.monitoring_active,
                        "direction": cur_dir,
                        "active_ml_backend": self.active_ml_backend,
                        "pose_variant": self.pose_variant,
                        "privacy_mode": self.privacy_mode,
                        "flip_h": self.flip_h,
                        "allow_data_collection": self.allow_data_collection,
                        "save_alarm_snapshots": self.save_alarm_snapshots,
                        "snapshot_skeleton_only": self.snapshot_skeleton_only,
                        "calibrated": self.calibration["calibrated"],
                        "cal_offsets": {k: v for k, v in self.calibration.items() if k != "delta_75"},
                        "camera_backend": self.camera_backend,
                        "fps": round(fps_val, 1),
                        "pose_ms": round(pose_ms, 1),
                        "clf_us": round(clf_us, 1),
                        "yaw_deg": yaw_deg,
                        "hip_status": hip_status,
                        "angles": angles_info,
                        "probs": probs_map,
                        "label_vi": UPPER_CLASS_NAMES_VI.get(pred_label, "Chờ người ngồi vào khung hình"),
                        "fsm": fsm_snap,
                        "system": self._cached_sys,
                        "last_alarm_epoch": self.hardware.last_beep_epoch,
                    }

                min_dt = 1.0 / self.target_fps
                elapsed = time.perf_counter() - t_loop0
                if elapsed < min_dt:
                    time.sleep(min_dt - elapsed)
        finally:
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass

    def _save_alarm_snapshot(
        self,
        live_canvas: np.ndarray,
        pts7_2d: np.ndarray | None,
        label: str,
        hips_estimated: bool,
        dir2_draw: tuple | None,
        mirror_fn,
        pts25_2d: np.ndarray | None = None,
    ) -> str:
        """Save event-triggered ALARM snapshot (skeleton-only by default to protect Privacy I5)."""
        try:
            now_dt = dt.datetime.now()
            day_dir = self.snapshots_dir / now_dt.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            fname = f"alarm_{now_dt.strftime('%H%M%S_%f')[:-3]}.jpg"
            out_path = day_dir / fname

            if self.snapshot_skeleton_only and pts7_2d is not None:
                h, w = live_canvas.shape[:2]
                snap = np.full((h, w, 3), (252, 250, 248), dtype=np.uint8)
                for gx in range(0, w, 48):
                    cv2.line(snap, (gx, 0), (gx, h), (236, 232, 226), 1)
                for gy in range(0, h, 48):
                    cv2.line(snap, (0, gy), (w, gy), (236, 232, 226), 1)
                m25 = mirror_fn(pts25_2d) if pts25_2d is not None else None
                self._draw_upper_body_skeleton(snap, mirror_fn(pts7_2d), label, hips_estimated, dir2_pts=dir2_draw, pts25_2d=m25)
            else:
                snap = live_canvas

            if cv2.imwrite(str(out_path), snap, [cv2.IMWRITE_JPEG_QUALITY, 78]):
                return f"{now_dt.strftime('%Y-%m-%d')}/{fname}"
        except Exception:
            pass
        return ""

    def _draw_dashed_line(self, img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thick: int = 2) -> None:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(2, int(dist // 10))
        for i in range(0, steps, 2):
            t1, t2 = i / steps, min(1.0, (i + 1) / steps)
            a = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
            b = (int(p1[0] + (p2[0] - p1[0]) * t2), int(p1[1] + (p2[1] - p1[1]) * t2))
            cv2.line(img, a, b, color, thick, cv2.LINE_AA)

    def _draw_upper_body_skeleton(
        self,
        img: np.ndarray,
        pts7: np.ndarray,
        label: str,
        hips_estimated: bool,
        dir2_pts: tuple | None,
        pts25_2d: np.ndarray | None = None,
    ) -> None:
        ok_col = (74, 163, 22)     # BGR emerald
        bad_col = (68, 38, 220)    # BGR rose-red
        accent = (235, 99, 37)     # BGR cobalt blue
        est_col = (6, 119, 217)    # BGR amber
        col = ok_col if label == "TUP" else bad_col

        if dir2_pts is not None:
            p_ear, p_sh, p_hip, p_bend, p_proj = [tuple(int(v) for v in p) for p in dir2_pts[:5]]
            bend_pct = float(dir2_pts[5])
            is_curved = label != "TUP" or bend_pct >= 6.0

            # Reference straight line from Hip to Ear + vertical axis
            self._draw_dashed_line(img, p_hip, (p_hip[0], max(12, p_ear[1] - 25)), (180, 190, 204), 1)
            self._draw_dashed_line(img, p_hip, p_ear, (148, 163, 184), 2)

            # Smooth quadratic spine curve passing through Hip -> Spine Bend Node -> Ear
            curve = []
            for k in range(17):
                t = k / 16.0
                cx = int((1 - t) ** 2 * p_hip[0] + 2 * (1 - t) * t * p_sh[0] + t ** 2 * p_ear[0])
                cy = int((1 - t) ** 2 * p_hip[1] + 2 * (1 - t) * t * p_sh[1] + t ** 2 * p_ear[1])
                curve.append((cx, cy))
            cv2.polylines(img, [np.array(curve, dtype=np.int32)], False, est_col if hips_estimated else col, 4, cv2.LINE_AA)

            # Deviation connector & Spine Bend Node popping off the straight line when back curves
            if is_curved:
                cv2.line(img, p_proj, p_bend, bad_col, 2, cv2.LINE_AA)
                cv2.circle(img, p_bend, 11, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p_bend, 8, bad_col, -1, cv2.LINE_AA)
                txt_col = (15, 23, 42) if self.privacy_mode else (255, 255, 255)
                cv2.putText(img, f"Cong {bend_pct:.0f}%", (p_bend[0] + 12, p_bend[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bad_col, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, p_bend, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p_bend, 4, ok_col, -1, cv2.LINE_AA)

            txt_col = (15, 23, 42) if self.privacy_mode else (255, 255, 255)
            for pt, tag, c in ((p_ear, "Ear", accent), (p_sh, "Shoulder", col), (p_hip, "Hip*" if hips_estimated else "Hip", est_col if hips_estimated else col)):
                cv2.circle(img, pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, pt, 5, c, -1, cv2.LINE_AA)
                cv2.putText(img, tag, (pt[0] + 10, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46, txt_col, 1, cv2.LINE_AA)
            return

        if pts25_2d is not None and len(pts25_2d) >= 25:
            h_img, w_img = img.shape[:2]
            bone_col = (74, 197, 34) if label == "TUP" else bad_col
            joint_col = (0, 200, 255)
            pt = {i: (int(pts25_2d[i][0]), int(pts25_2d[i][1])) for i in DRAW_IDS_11}
            for a_i, b_i in BONES_11:
                pa, pb = pt[a_i], pt[b_i]
                if (-40 <= pa[0] <= w_img + 40 and -40 <= pa[1] <= h_img + 40
                        and -40 <= pb[0] <= w_img + 40 and -40 <= pb[1] <= h_img + 40):
                    cv2.line(img, pa, pb, bone_col, 2, cv2.LINE_AA)
            for i in DRAW_IDS_11:
                px, py = pt[i]
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.circle(img, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, (px, py), 4, joint_col, -1, cv2.LINE_AA)
            return

        p = [(int(pt[0]), int(pt[1])) for pt in pts7]
        for a, b in ((p[0], p[1]), (p[0], p[2]), (p[3], p[4]), (p[3], p[5]), (p[4], p[6]), (p[5], p[6])):
            cv2.line(img, a, b, col, 2, cv2.LINE_AA)
        for pt_xy in p:
            cv2.circle(img, pt_xy, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt_xy, 4, (0, 200, 255), -1, cv2.LINE_AA)
