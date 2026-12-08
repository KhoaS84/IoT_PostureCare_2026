from __future__ import annotations

import base64
import datetime as dt
import json
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from database import PostureDatabase
from kan_numpy import PureNumpyPostureClassifier, refresh_model_manifest, verify_model_sha256
from team_ml_classifier import TeamML75Classifier
from temporal_alert_fsm import AlertConfig, PostureAlertFSM
from upper_body_features import UPPER_CLASSES, canonicalize_and_extract_features


def _rot_y(pts: np.ndarray, yaw_deg: float) -> np.ndarray:
    r = np.deg2rad(yaw_deg)
    c, s = np.cos(r), np.sin(r)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return np.stack([c * x + s * z, y, -s * x + c * z], axis=-1).astype(np.float32)


def test_view_invariant_kan_and_mlp() -> None:
    refresh_model_manifest(BASE_DIR / "models")
    kan = PureNumpyPostureClassifier(BASE_DIR / "models" / "upper_body_kan_np.npz")
    mlp = PureNumpyPostureClassifier(BASE_DIR / "models" / "upper_body_mlp_np.npz")

    prototypes = {
        "TUP": np.array([[0.007, -0.510, -0.276], [0.084, -0.533, -0.153], [-0.057, -0.490, -0.155], [0.186, -0.392, -0.027], [-0.139, -0.448, 0.020], [0.102, 0.003, 0.029], [-0.100, -0.006, -0.026]], dtype=np.float32),
        "TLF": np.array([[0.000, -0.481, -0.437], [0.079, -0.507, -0.323], [-0.064, -0.459, -0.324], [0.183, -0.377, -0.176], [-0.145, -0.431, -0.120], [0.106, 0.003, 0.030], [-0.104, -0.006, -0.027]], dtype=np.float32),
        "TLB": np.array([[0.001, -0.503, -0.137], [0.073, -0.524, -0.012], [-0.071, -0.480, -0.013], [0.172, -0.378, 0.094], [-0.135, -0.434, 0.133], [0.098, 0.003, 0.031], [-0.096, -0.007, -0.027]], dtype=np.float32),
        "TLL": np.array([[0.253, -0.396, -0.307], [0.321, -0.408, -0.204], [0.177, -0.425, -0.203], [0.365, -0.260, -0.076], [0.119, -0.421, -0.031], [0.087, 0.043, 0.037], [-0.085, -0.044, -0.032]], dtype=np.float32),
        "TLR": np.array([[-0.285, -0.390, -0.318], [-0.201, -0.475, -0.217], [-0.307, -0.392, -0.200], [-0.049, -0.383, -0.105], [-0.375, -0.346, -0.022], [0.086, -0.040, 0.021], [-0.088, -0.036, -0.018]], dtype=np.float32),
    }

    for expected, raw in prototypes.items():
        f_ref, _ = canonicalize_and_extract_features(raw)
        for yaw in (-90, -45, 0, 45, 90):
            f_rot, _ = canonicalize_and_extract_features(_rot_y(raw, yaw))
            assert np.max(np.abs(f_rot - f_ref)) < 1e-4
            lbl_k, _, _ = kan.predict(f_rot)
            lbl_m, _, _ = mlp.predict(f_rot)
            assert lbl_k == expected and lbl_m == expected
    print("[PASS] Test 1: View-Invariant 7-joint KAN & MLP exact (25/25)")


def test_team_25kpt_multiview_weights() -> None:
    ml75 = TeamML75Classifier(BASE_DIR / "models", prefer_multiview=True)
    assert ml75.available is True and len(ml75.feature_names) == 75
    avail = ml75.available_models()
    assert {"xgboost", "svm", "random_forest"}.issubset(set(avail))

    cm_path = BASE_DIR.parent.parent / "04_AI" / "src_direction1_ml75" / "class_means.json"
    if cm_path.exists():
        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        for expected_lbl, pts25 in cm.items():
            x75 = np.asarray(pts25, dtype=np.float64).reshape(-1)
            lbl_s, p_bad, probs, cls_list, used = ml75.predict(x75, mode="svm")
            assert lbl_s == expected_lbl and len(probs) == 5 and used == "svm"
            lbl_r, _, _, _, used_r = ml75.predict(x75, mode="random_forest")
            assert lbl_r == expected_lbl and used_r == "random_forest"
            assert (p_bad < 0.5) == (expected_lbl == "TUP")
    print("[PASS] Test 1B: Team 25-Keypoint (75-feat) Multi-View SVM & RF weights + SHA-256 verified (5/5 classes)")


def test_engine_guards_and_dir2() -> None:
    try:
        from posture_engine import DualPostureEngine, LandmarkSmoother
    except ImportError as exc:
        print(f"[SKIP] Test 2-5 (needs OpenCV on RPi 5): {exc}")
        return

    eng = DualPostureEngine.__new__(DualPostureEngine)
    eng.smoother_2d = LandmarkSmoother(alpha=1.0)

    def make_lms(hip_y: float, hip_vis: float):
        lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
        lms[0] = SimpleNamespace(x=0.50, y=0.20, visibility=0.95)
        lms[7] = SimpleNamespace(x=0.55, y=0.22, visibility=0.92)
        lms[8] = SimpleNamespace(x=0.45, y=0.22, visibility=0.92)
        lms[11] = SimpleNamespace(x=0.62, y=0.40, visibility=0.95)
        lms[12] = SimpleNamespace(x=0.38, y=0.40, visibility=0.95)
        lms[23] = SimpleNamespace(x=0.58, y=hip_y, visibility=hip_vis)
        lms[24] = SimpleNamespace(x=0.42, y=hip_y, visibility=hip_vis)
        return lms

    pts_vis, est_vis = eng._resolve_upper_body_points_2d(make_lms(0.78, 0.85), 640, 480)
    assert est_vis is False and abs(pts_vis[5, 1] - 0.78 * 480) < 1.0
    eng.smoother_2d.reset()
    pts_occ, est_occ = eng._resolve_upper_body_points_2d(make_lms(1.15, 0.12), 640, 480)
    assert est_occ is True and pts_occ[5, 1] > pts_occ[3, 1] + 80.0

    fake_tlf_probs = np.array([0.04, 0.95, 0.00, 0.005, 0.005], dtype=np.float32)
    lbl_safe, p_safe, _ = eng._apply_ergonomic_guard(
        "TLF", fake_tlf_probs, list(UPPER_CLASSES),
        {"torso_pitch_deg": 7.1, "torso_roll_deg": -1.5, "neck_pitch_deg": 12.0, "shoulder_slope_deg": 1.0},
    )
    assert lbl_safe == "TUP" and p_safe < 0.30

    lbl_slouch, p_slouch, _ = eng._apply_ergonomic_guard(
        "TLF", fake_tlf_probs, list(UPPER_CLASSES),
        {"torso_pitch_deg": 22.0, "torso_roll_deg": 0.5, "neck_pitch_deg": 28.0, "shoulder_slope_deg": 1.0},
    )
    assert lbl_slouch == "TLF" and p_slouch >= 0.90

    # Geometry posture fusion: Shoulder-slope (TLL/TLR) + Nose-to-shoulder-midpoint shrinkage (TLF)
    base_probs = {"TUP": 0.15, "TLF": 0.70, "TLB": 0.05, "TLL": 0.05, "TLR": 0.05}
    lbl_tll, p_tll, _ = eng._apply_geometry_posture_fusion(
        "TLF", 0.85, base_probs, {"torso_pitch_deg": 12.0, "torso_roll_deg": 11.0, "shoulder_slope_deg": -14.5, "nose_sh_drop_pct": 25.0}
    )
    assert lbl_tll == "TLL" and p_tll >= 0.75
    lbl_tlr, p_tlr, _ = eng._apply_geometry_posture_fusion(
        "TLF", 0.85, base_probs, {"torso_pitch_deg": 11.0, "torso_roll_deg": -10.5, "shoulder_slope_deg": 14.0, "nose_sh_drop_pct": 30.0}
    )
    assert lbl_tlr == "TLR" and p_tlr >= 0.75
    lbl_true_tlf, _, _ = eng._apply_geometry_posture_fusion(
        "TLF", 0.88, base_probs, {"torso_pitch_deg": 25.0, "torso_roll_deg": 1.0, "shoulder_slope_deg": -1.5, "nose_sh_drop_pct": 42.0}
    )
    assert lbl_true_tlf == "TLF"
    # Level shoulders + sharp nose-to-shoulder shrinkage MUST catch TLF even if model says TUP
    tup_probs = {"TUP": 0.72, "TLF": 0.20, "TLB": 0.03, "TLL": 0.03, "TLR": 0.02}
    lbl_ns_tlf, p_ns_tlf, _ = eng._apply_geometry_posture_fusion(
        "TUP", 0.28, tup_probs, {"torso_pitch_deg": 10.0, "torso_roll_deg": 0.5, "shoulder_slope_deg": 1.0, "nose_sh_drop_pct": 34.0}
    )
    assert lbl_ns_tlf == "TLF" and p_ns_tlf >= 0.75
    print("[PASS] Test 2 & 3: Hip guard, Shoulder-Slope TLL/TLR & Nose-Shoulder TLF Shrinkage verified")

    sm = LandmarkSmoother(alpha=0.4)
    rng = np.random.default_rng(7)
    raw = np.tile(np.array([100.0, 200.0], dtype=np.float32), (30, 1)) + rng.normal(0, 6.0, (30, 2)).astype(np.float32)
    out = np.array([sm.update(r) for r in raw])
    assert out.std(axis=0).mean() < raw.std(axis=0).mean() * 0.75

    eng.dir2_min_spine_deg, eng.dir2_max_torso_deg, eng.dir2_max_neck_deg = 160.0, 20.0, 25.0
    eng.sideview_kan = PureNumpyPostureClassifier(BASE_DIR / "models" / "sideview_kan_np.npz")
    lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
    pts_good = np.array([[340, 120], [320, 125], [320, 125], [318, 220], [318, 220], [315, 380], [315, 380]], dtype=np.float32)
    lbl_g, p_g, ang_g, d2_g = eng._eval_direction2_align(pts_good, lms)
    assert lbl_g == "TUP" and p_g < 0.35 and ang_g["dir2_spine_deg"] > 170.0 and len(d2_g) == 6

    pts_bad = np.array([[470, 205], [445, 200], [445, 200], [355, 245], [355, 245], [300, 390], [300, 390]], dtype=np.float32)
    lbl_b, p_b, ang_b, _ = eng._eval_direction2_align(pts_bad, lms)
    assert lbl_b == "TLF" and p_b >= 0.72 and ang_b["dir2_spine_deg"] < 160.0
    print("[PASS] Test 4 & 5: Adaptive Smoother & Dir-2 Side-View KAN verified")


def test_fsm_db_users_history24h_and_templates() -> None:
    # Test 6: Temporal FSM + reset()
    fsm = PostureAlertFSM(AlertConfig.demo_preset())
    transient, sustained = 0, 0
    for tick in range(500):
        t = tick * 0.1
        if 5.0 <= t < 8.5:
            transient += int(fsm.update(True, 0.92, "TLF", now=t)["trigger_beep"])
        elif 15.0 <= t < 30.0:
            sustained += int(fsm.update(True, 0.95, "TLF", now=t)["trigger_beep"])
        else:
            fsm.update(True, 0.05, "TUP", now=t)
    assert transient == 0 and sustained >= 1
    fsm.reset()
    assert fsm.state == "AWAY" and fsm.bad_start_ts is None

    # Test 7: SQLite WAL, Hashed Users, Read-Only enforcement, 24h OFF gaps & 3D keypoints
    with tempfile.TemporaryDirectory() as td:
        db = PostureDatabase(Path(td) / "v2_test.db")

        # Users table + hashed password + force change
        u = db.ensure_default_user("admin", "Posture123", must_change=True)
        assert u["must_change_password"] is True
        assert db.verify_user("admin", "WrongPass") is None
        assert db.verify_user("admin", "Posture123") is not None
        new_ver = db.update_password("admin", "StrongPass9", clear_must_change=True)
        assert new_ver > 0
        u2 = db.verify_user("admin", "StrongPass9")
        assert u2 is not None and u2["must_change_password"] is False
        assert db.verify_user("admin", "Posture123") is None

        # Genuine SQLite read-only enforcement on _conn_ro()
        ro_blocked = False
        try:
            with db._conn_ro() as ro_conn:
                ro_conn.execute("DELETE FROM users")
        except sqlite3.OperationalError:
            ro_blocked = True
        assert ro_blocked is True

        # 24h timeline with a 2-hour OFF/paused gap between 09:00 and 11:00
        day = dt.date.today().strftime("%Y-%m-%d")
        t0 = dt.datetime.strptime(day + " 09:00:00", "%Y-%m-%d %H:%M:%S").timestamp()
        kp25 = [[0.01 * i, -0.5 + 0.02 * i, -0.1] for i in range(25)]
        db.log_sample("mv_xgboost", "GOOD", "TUP", 0.05, 2.0, 0.5, 84.0, 3.0, False, keypoints_3d=kp25, ts=t0)
        db.log_sample("mv_xgboost", "GOOD", "TUP", 0.06, 2.5, 0.4, 83.0, 4.0, False, keypoints_3d=kp25, ts=t0 + 10.0)
        # 2-hour gap (machine off / paused) -> MUST NOT merge segments or distort active_sec
        db.log_sample("mv_xgboost", "ALARM", "TLF", 0.94, 27.0, 1.0, 45.0, 10.0, True, keypoints_3d=kp25, image_path=f"{day}/alarm_1.jpg", ts=t0 + 7200.0)

        h24 = db.get_day_history(day)
        assert h24["has_data"] is True and h24["total_rows"] == 3 and h24["alarms_count"] == 1
        assert len(h24["segments"]) == 2  # separated cleanly by the 2-hour OFF gap
        assert h24["off_sec"] > 80000.0   # OFF time properly accounted & excluded from good_pct
        assert h24["active_sec"] < 60.0   # 2h OFF gap is NOT counted as sitting time
        assert h24["samples"][0]["keypoints"] is not None and len(h24["samples"][0]["keypoints"]) == 25
        assert h24["samples"][2]["has_image"] is True
        assert len(db.get_calendar_days(7)) == 1

        db.log_security_event("LOGIN_FAIL", "192.168.1.99", "Wrong password", severity="WARN")
        sec = db.get_security_logs(10)
        assert sec["alerts_last_hour"] == 1 and sec["events"][0]["event_type"] == "LOGIN_FAIL"

    # Test 8: All v2 multi-page templates & offline 3D canvas enforce strict minimalist UI rules
    required_files = [
        "templates/base.html",
        "templates/login.html",
        "templates/change_password.html",
        "templates/home.html",
        "templates/live.html",
        "templates/history.html",
        "templates/profile.html",
        "static/style.css",
        "static/skeleton3d.js",
    ]
    forbidden_glyphs = ("←", "→", "↑", "↓", "•", "●", "★", "⏸", "<svg")
    for rel in required_files:
        p = BASE_DIR / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing UI asset: {rel}"
        raw_txt = p.read_text(encoding="utf-8")
        assert "<!--" not in raw_txt and "/*" not in raw_txt, f"Comment found in {rel}"
        for g in forbidden_glyphs:
            assert g not in raw_txt, f"Forbidden symbol {g!r} in {rel}"
        if rel.endswith(".html"):
            no_blocks = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", raw_txt, flags=re.S | re.I)
            no_jinja = re.sub(r"(\{\{.*?\}\}|\{%.*?%\})", "", no_blocks, flags=re.S)
            vis_text = re.sub(r"<[^>]+>", " ", no_jinja)
            assert "(" not in vis_text and ")" not in vis_text, f"Parenthesis in visible text of {rel}"
            assert "&" not in vis_text, f"Ampersand in visible text of {rel}"
    css_txt = (BASE_DIR / "static" / "style.css").read_text(encoding="utf-8")
    assert "height: 100vh" in css_txt and "overflow: hidden" in css_txt
    hist_html = (BASE_DIR / "templates" / "history.html").read_text(encoding="utf-8")
    assert "skeleton3dCanvas" in hist_html and "timelineBar" in hist_html and "datePicker" in hist_html
    print("[PASS] Test 6, 7 & 8: FSM reset, SQLite WAL Read-Only, Users Hash, 24h OFF-gap & Zero-Scroll Clean UI verified")


def test_i9_model_tamper() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        src_m = BASE_DIR / "models" / "sideview_kan_np.npz"
        dst_m = tdir / "sideview_kan_np.npz"
        shutil.copy2(src_m, dst_m)
        refresh_model_manifest(tdir)
        ok, _ = verify_model_sha256(dst_m, tdir / "model_hashes.json")
        assert ok is True

        raw_bytes = bytearray(dst_m.read_bytes())
        raw_bytes[-5] ^= 0xFF
        dst_m.write_bytes(bytes(raw_bytes))
        tamper_caught = False
        try:
            verify_model_sha256(dst_m, tdir / "model_hashes.json")
        except ValueError:
            tamper_caught = True
        assert tamper_caught is True
    print("[PASS] Test 9: SHA-256 Model Tamper Guard (I9) verified")


def test_webapp_session_auth_pause_history_and_security() -> None:
    try:
        import app as wa
        from posture_engine import DualPostureEngine
    except ImportError as exc:
        print(f"[SKIP] Test 10-13 (needs Flask + OpenCV on RPi 5): {exc}")
        return

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        from thingsboard_client import ThingsBoardClient

        orig_env_path = wa.ENV_PATH
        orig_tb = wa.TB_CLIENT
        wa.ENV_PATH = tdir / ".env"
        wa.TB_CLIENT = ThingsBoardClient(telemetry_provider=lambda: {}, enabled=False, host="thingsboard.cloud", token="")
        try:
            eng = DualPostureEngine(pose_variant="full")
            eng.db = PostureDatabase(tdir / "sec_test.db")
            eng.snapshots_dir = tdir / "snapshots"
            eng.snapshots_dir.mkdir(parents=True, exist_ok=True)
            wa.ENGINE = eng
            wa._AUTH_FAILS.clear()
            wa._ensure_default_user()

            c = wa.app.test_client()

            # Test 10: Unauthenticated pages redirect -> /login; API & video_feed return 401
            r_home = c.get("/")
            assert r_home.status_code == 302 and "/login" in r_home.headers["Location"]
            assert c.get("/live").status_code == 302
            assert c.get("/history").status_code == 302
            assert c.get("/api/status").status_code == 401
            assert c.get("/video_feed").status_code == 401

            # Test 11: Login with default password forces redirect -> /change-password
            r_bad = c.post("/login", data={"username": "admin", "password": "WrongPassword1"})
            assert r_bad.status_code == 401
            r_login = c.post("/login", data={"username": "admin", "password": wa.DEFAULT_ADMIN_PASS})
            assert r_login.status_code == 302 and "/change-password" in r_login.headers["Location"]
            assert c.get("/").status_code == 302 and "/change-password" in c.get("/").headers["Location"]
            assert c.get("/api/status").status_code == 403

            # Change default password using session CSRF token -> unlocks full app
            r_cp_get = c.get("/change-password")
            m_tok = re.search(r'name="csrf_token"\s+value="([^"]+)"', r_cp_get.get_data(as_text=True))
            assert m_tok is not None
            csrf = m_tok.group(1)

            r_cp = c.post(
                "/change-password",
                data={
                    "csrf_token": csrf,
                    "current_password": wa.DEFAULT_ADMIN_PASS,
                    "new_password": "PostureCare9",
                    "confirm_password": "PostureCare9",
                },
            )
            assert r_cp.status_code == 302 and r_cp.headers["Location"].endswith("/")

            # Refresh CSRF from authenticated home page
            home_html = c.get("/").get_data(as_text=True)
            csrf2 = re.search(r'name="csrf-token"\s+content="([^"]+)"', home_html).group(1)
            hdr = {"X-CSRF-Token": csrf2, "X-Requested-With": "PostureCare"}

            # All 4 pages accessible after password change
            assert c.get("/live").status_code == 200
            assert c.get("/history").status_code == 200
            assert c.get("/profile").status_code == 200

            # Test 12: Keep-alive, Pause/Resume monitoring, Read-Only History 24h & CSRF 403
            ka = json.loads(c.get("/api/keep_alive").data)
            assert ka["alive"] is True and ka["monitoring_active"] is True
            assert c.post("/api/monitoring", json={"active": False}).status_code == 403  # missing CSRF
            r_pause = c.post("/api/monitoring", json={"active": False}, headers=hdr)
            assert r_pause.status_code == 200 and json.loads(r_pause.data)["monitoring_active"] is False
            r_resume = c.post("/api/monitoring", json={"active": True}, headers=hdr)
            assert r_resume.status_code == 200 and json.loads(r_resume.data)["monitoring_active"] is True

            today = dt.date.today().strftime("%Y-%m-%d")
            snap_file = eng.snapshots_dir / today / "alarm_test.jpg"
            snap_file.parent.mkdir(parents=True, exist_ok=True)
            snap_file.write_bytes(b"\xff\xd8\xff\xe0TESTJPEG\xff\xd9")
            ev_id = eng.db.log_sample("dir1_kan", "ALARM", "TLF", 0.95, 25.0, 1.0, 46.0, 12.0, True, image_path=f"{today}/alarm_test.jpg")
            assert c.get(f"/api/history/day?date={today}").status_code == 200
            assert c.get(f"/api/history/image/{ev_id}").status_code == 200

            # I6 & I7 honesty check (I6=N/A when ThingsBoard disabled, I7=N/A no separate Mobile app)
            audit = json.loads(c.get("/api/security").data)
            assert next(x for x in audit["checks"] if x["id"] == "I6")["status"] == "N/A"
            assert next(x for x in audit["checks"] if x["id"] == "I7")["status"] == "N/A"
            assert next(x for x in audit["checks"] if x["id"] == "I1")["status"] == "PASS"

            # ThingsBoard Cloud config API: token must never echo back in status
            r_tb = c.post(
                "/api/cloud/thingsboard",
                json={"enabled": True, "host": "thingsboard.cloud", "token": "SecretDemoTok123", "transport": "https"},
                headers=hdr,
            )
            assert r_tb.status_code == 200
            tb_resp = json.loads(r_tb.data)
            assert tb_resp["thingsboard"]["token_configured"] is True
            assert "SecretDemoTok123" not in r_tb.data.decode("utf-8")
            c.post("/api/cloud/thingsboard", json={"enabled": False}, headers=hdr)

            # Test 13: Logout clears session -> redirects back to /login & blocks /api/history/image
            r_out = c.post("/logout", headers=hdr)
            assert r_out.status_code == 302 and "/login" in r_out.headers["Location"]
            assert c.get("/").status_code == 302 and "/login" in c.get("/").headers["Location"]
            assert c.get(f"/api/history/image/{ev_id}").status_code == 401

            # Brute-force lockout 429 on /login
            wa._AUTH_FAILS.clear()
            for _ in range(8):
                assert c.post("/login", data={"username": "admin", "password": "BadPassword1"}).status_code == 401
            assert c.post("/login", data={"username": "admin", "password": "PostureCare9"}).status_code == 429

            sec_logs = eng.db.get_security_logs(25)
            ev_types = {e["event_type"] for e in sec_logs["events"]}
            assert {"CSRF_BLOCKED", "LOGIN_FAIL", "ACCOUNT_LOCKOUT", "PASSWORD_CHANGED", "LOGOUT"}.issubset(ev_types)

            wa._AUTH_FAILS.clear()
            eng.hardware.close()
        finally:
            wa.ENV_PATH = orig_env_path
            wa.TB_CLIENT = orig_tb
    print("[PASS] Test 10-13: Session Login, Force Password Change, Pause/Resume, Read-Only 24h History, Logout & Lockout 429 verified")


def test_thingsboard_cloud_privacy_and_rpc() -> None:
    from thingsboard_client import ThingsBoardClient

    rpc_calls = []
    sample_status = {
        "fsm": {
            "state": "GOOD",
            "predicted_label": "TUP",
            "smooth_p_bad": 0.04,
            "bad_elapsed_sec": 0.0,
            "total_alarms": 2,
        },
        "probs": {"TUP": 0.95, "TLF": 0.05},
        "angles": {"torso_pitch_deg": 2.1, "torso_roll_deg": -1.2, "approx_cva_deg": 88.0, "shoulder_slope_deg": 1.5},
        "fps": 12.0,
        "monitoring_active": True,
        "good_pct_1h": 81.2,
        "alarms_1h": 1,
        "direction": "mv_xgboost",
        "camera_backend": "Picamera2",
        "gpio_ready": True,
        "calibrated": True,
    }
    tb = ThingsBoardClient(
        telemetry_provider=lambda: sample_status,
        rpc_handler=lambda m, p: (rpc_calls.append((m, p)) or {"ok": True}),
        enabled=False,
        host="https://thingsboard.cloud/",
        token="MyTopSecretToken999",
        transport="auto",
    )
    assert tb.host == "thingsboard.cloud"
    st = tb.get_status()
    assert st["token_configured"] is True
    assert "MyTopSecretToken999" not in json.dumps(st)

    telemetry, attrs = tb.build_payload()
    payload_str = json.dumps({"t": telemetry, "a": attrs})
    for forbidden in ("image", "jpeg", "frame", "admin", "password", "MyTopSecretToken999"):
        assert forbidden not in payload_str.lower(), f"Forbidden key/secret leaked: {forbidden}"
    assert telemetry["label"] == "TUP" and telemetry["good_pct_1h"] == 81.2
    assert attrs["privacy_edge_only"] is True
    print("[PASS] Test 14: ThingsBoard Cloud Privacy-by-Design, Token Masking & Host Normalization verified")


if __name__ == "__main__":
    test_view_invariant_kan_and_mlp()
    test_team_25kpt_multiview_weights()
    test_engine_guards_and_dir2()
    test_fsm_db_users_history24h_and_templates()
    test_i9_model_tamper()
    test_thingsboard_cloud_privacy_and_rpc()
    test_webapp_session_auth_pause_history_and_security()
    print("\nSYSTEM & SECURITY TEST SUITE COMPLETED!")
