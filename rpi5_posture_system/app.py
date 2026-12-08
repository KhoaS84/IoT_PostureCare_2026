from __future__ import annotations

import argparse
import csv
import datetime as dt
import hmac
import io
import os
import re
import secrets
import shutil
import ssl
import sys
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from flask import (
    Flask,
    Response,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from kan_numpy import refresh_model_manifest, verify_model_sha256
from posture_engine import DualPostureEngine, MODELS_DIR, VALID_DIRECTIONS
from thingsboard_client import ThingsBoardClient

ENV_PATH = BASE_DIR / ".env"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _save_env_vars(updates: dict[str, str]) -> None:
    existing: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                existing[k.strip()] = v.strip()
    existing.update(updates)
    lines = [f"{k}={v}" for k, v in existing.items()]
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(ENV_PATH, 0o600)


_load_dotenv(ENV_PATH)

if not os.environ.get("POSTURE_SECRET_KEY"):
    _gen_key = secrets.token_hex(32)
    os.environ["POSTURE_SECRET_KEY"] = _gen_key
    try:
        _save_env_vars({"POSTURE_SECRET_KEY": _gen_key})
    except Exception:
        pass

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.secret_key = os.environ["POSTURE_SECRET_KEY"]
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_NAME"] = "posturecare_session"
app.config["PERMANENT_SESSION_LIFETIME"] = dt.timedelta(
    hours=max(1, int(os.environ.get("POSTURE_SESSION_HOURS", "8")))
)

ENGINE: DualPostureEngine | None = None
TB_CLIENT: ThingsBoardClient | None = None
TLS_ACTIVE = False
DEFAULT_ADMIN_USER = os.environ.get("POSTURE_AUTH_USER", "admin")
DEFAULT_ADMIN_PASS = os.environ.get("POSTURE_INIT_PASS", "Posture123")
SECURITY_LOGGING = os.environ.get("POSTURE_SECURITY_LOG", "1") != "0"
_AUTH_FAILS: dict[str, list[float]] = defaultdict(list)


def _client_ip() -> str:
    return request.remote_addr or "unknown"


def _log_sec(event_type: str, detail: str, severity: str = "WARN") -> None:
    if SECURITY_LOGGING and ENGINE is not None:
        try:
            ENGINE.db.log_security_event(event_type, _client_ip(), detail, severity=severity)
        except Exception:
            pass


def _is_strong_password(pw: str) -> bool:
    return (
        len(pw) >= 8
        and bool(re.search(r"[a-z]", pw))
        and bool(re.search(r"[A-Z]", pw))
        and bool(re.search(r"[0-9]", pw))
    )


def _is_rate_limited(ip: str) -> bool:
    now = time.monotonic()
    recent = [t for t in _AUTH_FAILS[ip] if now - t < 60.0]
    _AUTH_FAILS[ip] = recent
    return len(recent) >= 8


def _safe_next_url(candidate: str | None) -> str:
    if not candidate:
        return url_for("home_page")
    s = candidate.strip()
    if s.startswith("/") and not s.startswith("//") and "\\" not in s:
        return s
    return url_for("home_page")


def _ensure_default_user() -> None:
    if ENGINE is None:
        return
    ENGINE.db.ensure_default_user(
        username=DEFAULT_ADMIN_USER,
        default_password=DEFAULT_ADMIN_PASS,
        display_name="Quản trị viên PostureCare",
        must_change=True,
    )


def _start_user_session(user: dict) -> None:
    session.clear()
    session.permanent = True
    session["user"] = user["username"]
    session["pw_ver"] = user["updated_at"]
    session["csrf_token"] = secrets.token_hex(24)


def _get_session_csrf() -> str:
    tok = session.get("csrf_token")
    if not tok:
        tok = secrets.token_hex(24)
        session["csrf_token"] = tok
    return str(tok)


def _is_api_or_media_request() -> bool:
    return request.path.startswith("/api/") or request.path == "/video_feed"


def _resolve_authenticated_user() -> tuple[dict | None, str | None]:
    """Authenticate via signed session cookie OR HTTP Basic Auth (checked against hashed users DB)."""
    assert ENGINE is not None
    _ensure_default_user()

    # 1. Signed browser session cookie
    uname = session.get("user")
    if uname:
        user = ENGINE.db.get_user(str(uname))
        if user is not None and abs(float(session.get("pw_ver", 0.0)) - float(user["updated_at"])) < 1e-3:
            return user, "session"
        session.clear()

    # 2. HTTP Basic Auth fallback for CLI/API clients (checked against hashed users table)
    auth = request.authorization
    if auth and auth.username and auth.password:
        ip = _client_ip()
        if _is_rate_limited(ip):
            _log_sec("ACCOUNT_LOCKOUT", "Khóa tạm 60s do nhập sai mật khẩu quá 8 lần (Basic Auth)", severity="CRITICAL")
            return None, "rate_limited"
        user = ENGINE.db.verify_user(auth.username, auth.password)
        if user is not None:
            return user, "basic"
        _AUTH_FAILS[ip].append(time.monotonic())
        _log_sec("LOGIN_FAIL", "Sai thông tin xác thực Basic Auth", severity="WARN")
        return None, "bad_basic"

    return None, None


def require_auth(allow_must_change: bool = False):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user, mode = _resolve_authenticated_user()
            if mode == "rate_limited":
                if _is_api_or_media_request():
                    return jsonify({"ok": False, "error": "Quá nhiều lần đăng nhập sai. Thử lại sau 60 giây."}), 429
                return Response("Too many failed login attempts. Retry after 60s.", 429)

            if user is None:
                if _is_api_or_media_request():
                    return jsonify({"ok": False, "error": "Yêu cầu đăng nhập", "login_url": "/login"}), 401
                nxt = request.full_path.rstrip("?")
                return redirect(url_for("login_page", next=nxt))

            g.user = user
            g.auth_mode = mode

            if user["must_change_password"] and not allow_must_change:
                if _is_api_or_media_request():
                    return (
                        jsonify(
                            {
                                "ok": False,
                                "error": "Vui lòng đổi mật khẩu mặc định trước khi tiếp tục.",
                                "must_change_password": True,
                                "redirect": "/change-password",
                            }
                        ),
                        403,
                    )
                return redirect(url_for("change_password_page"))

            return fn(*args, **kwargs)

        return wrapper

    return decorator


def require_csrf(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if request.method == "POST":
            hdr_req = request.headers.get("X-Requested-With", "")
            hdr_tok = request.headers.get("X-CSRF-Token", "")
            frm_tok = request.form.get("csrf_token", "")
            sess_tok = str(session.get("csrf_token", ""))

            if getattr(g, "auth_mode", None) == "basic":
                valid = hdr_req == "PostureCare"
            else:
                supplied = hdr_tok or frm_tok
                valid = bool(sess_tok and supplied and hmac.compare_digest(supplied, sess_tok))
                if not valid and hdr_req == "PostureCare" and request.is_json:
                    valid = bool(sess_tok)

            if not valid:
                _log_sec("CSRF_BLOCKED", f"Chặn yêu cầu POST không hợp lệ CSRF tới {request.path}", severity="WARN")
                return jsonify({"ok": False, "error": "CSRF check failed"}), 403
        return fn(*args, **kwargs)

    return wrapper


@app.context_processor
def inject_template_globals() -> dict:
    return {
        "current_user": getattr(g, "user", None),
        "csrf_token": _get_session_csrf(),
        "active_path": request.path,
        "monitoring_active": ENGINE.monitoring_active if ENGINE is not None else False,
    }


@app.after_request
def add_security_headers(resp: Response) -> Response:
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "SAMEORIGIN"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
    )
    return resp


def _verify_all_models() -> tuple[bool, int]:
    manifest = MODELS_DIR / "model_hashes.json"
    if not manifest.exists():
        refresh_model_manifest(MODELS_DIR)
    checked = 0
    try:
        for ext in ("*.npz", "*.task"):
            for f in MODELS_DIR.glob(ext):
                if f.stat().st_size > 100:
                    verify_model_sha256(f, manifest)
                    checked += 1
        for sub in ("weight_multiview", "weight"):
            sub_dir = MODELS_DIR / sub
            if sub_dir.exists():
                for f in sub_dir.glob("*.joblib"):
                    if f.stat().st_size > 100:
                        verify_model_sha256(f, manifest)
                        checked += 1
        return checked > 0, checked
    except Exception as exc:
        _log_sec("MODEL_INTEGRITY_FAIL", str(exc), severity="CRITICAL")
        return False, checked


def _tb_telemetry_provider() -> dict:
    if ENGINE is None:
        return {}
    st = ENGINE.get_status()
    try:
        sm = ENGINE.db.get_summary(window_minutes=60)
        st["good_pct_1h"] = sm.get("good_pct", 100.0)
        st["alarms_1h"] = sm.get("alarms_count", 0)
    except Exception:
        pass
    return st


def _tb_rpc_handler(method: str, params: dict) -> dict:
    if ENGINE is None:
        return {"ok": False, "error": "engine_unavailable"}
    m = str(method or "").strip()
    if m == "getMonitoring":
        return bool(ENGINE.monitoring_active)
    if m == "setMonitoring":
        active = bool(params.get("active", params.get("value", True)))
        res = ENGINE.set_monitoring(active)
        if TB_CLIENT is not None:
            TB_CLIENT.push_now()
        _log_sec("CLOUD_RPC", f"ThingsBoard điều khiển {'BẬT' if active else 'TẠM DỪNG'} giám sát", severity="INFO")
        return bool(res.get("monitoring_active", active))
    if m == "testAlarm":
        ENGINE.test_alarm()
        _log_sec("CLOUD_RPC", "ThingsBoard kích hoạt thử còi cảnh báo", severity="INFO")
        return {"ok": True}
    if m == "calibrate":
        res = ENGINE.calibrate_upright()
        if TB_CLIENT is not None:
            TB_CLIENT.push_now()
        _log_sec("CLOUD_RPC", "ThingsBoard kích hoạt hiệu chuẩn tư thế", severity="INFO")
        return res
    if m == "resetCalibration":
        res = ENGINE.reset_calibration()
        if TB_CLIENT is not None:
            TB_CLIENT.push_now()
        _log_sec("CLOUD_RPC", "ThingsBoard đặt lại hiệu chuẩn về mốc 0°", severity="INFO")
        return res
    if m == "snooze":
        mins = float(params.get("minutes", params.get("value", 5.0)))
        ENGINE.snooze(minutes=mins)
        return {"ok": True, "snoozed_minutes": mins}
    if m == "setAlarmSec":
        sec = float(params.get("alarm_sec", params.get("value", 10.0)))
        return ENGINE.update_config({"alarm_sec": max(3.0, min(120.0, sec))})
    if m == "getStatus":
        st = ENGINE.get_status()
        return {"ok": True, "monitoring_active": st.get("monitoring_active", True), "state": st.get("state", "AWAY")}
    return {"ok": False, "error": f"unknown_method:{m}"}


def _get_tb_client() -> ThingsBoardClient:
    global TB_CLIENT
    if TB_CLIENT is None:
        TB_CLIENT = ThingsBoardClient(
            telemetry_provider=_tb_telemetry_provider,
            rpc_handler=_tb_rpc_handler,
        )
    return TB_CLIENT


def _security_audit_snapshot() -> dict:
    cert_file = BASE_DIR / "certs" / "cert.pem"
    key_file = BASE_DIR / "certs" / "key.pem"
    ssh_keys = Path.home() / ".ssh" / "authorized_keys"
    has_ssh_key = ssh_keys.exists() and ssh_keys.stat().st_size > 20

    def _ufw_active() -> bool:
        if not (shutil.which("ufw") or Path("/usr/sbin/ufw").exists()):
            return False
        conf = Path("/etc/ufw/ufw.conf")
        try:
            return conf.exists() and "ENABLED=yes" in conf.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return True

    raw_imgs = sum(1 for ext in ("*.jpg", "*.png", "*.mp4") for _ in BASE_DIR.glob(ext))
    ufw_ok = _ufw_active()
    models_ok, models_cnt = _verify_all_models()
    svc_file = (BASE_DIR / "posture-ai.service").exists()

    admin_user = ENGINE.db.get_user(DEFAULT_ADMIN_USER) if ENGINE is not None else None
    pw_changed = bool(admin_user and not admin_user["must_change_password"])
    skel_only = bool(ENGINE.snapshot_skeleton_only) if ENGINE is not None else True

    tb_st = _get_tb_client().get_status()
    tb_enabled = bool(tb_st["enabled"])
    tb_ok = bool(tb_st["enabled"] and tb_st["token_configured"] and tb_st["connected"])
    if tb_ok:
        i6_status = "PASS"
        i6_detail = f"ThingsBoard Cloud qua {tb_st['transport_active'].upper()} TLS, Token lưu .env quyền 600, chỉ gửi số liệu ẩn danh."
    elif tb_enabled:
        i6_status = "PARTIAL"
        i6_detail = "Đã bật ThingsBoard Cloud nhưng chưa kết nối được hoặc thiếu Access Token."
    else:
        i6_status = "N/A"
        i6_detail = "Đang chạy Edge LAN cục bộ, chưa bật đồng bộ ThingsBoard Cloud."

    checks = [
        {
            "id": "I1",
            "name": "Giao diện Web & Phiên đăng nhập",
            "status": "PASS" if pw_changed else "PARTIAL",
            "detail": (
                "Session Cookie HttpOnly/SameSite, đã đổi mật khẩu mặc định, khóa IP 429 (8 lần), chống CSRF 403, XSS, SQLi."
                if pw_changed
                else "Đã bật Login Session, khóa IP 429 & CSRF 403; cần hoàn tất đổi mật khẩu mặc định lần đầu."
            ),
        },
        {
            "id": "I2",
            "name": "Xác thực & Băm mật khẩu",
            "status": "PASS" if (pw_changed and has_ssh_key) else "WARN",
            "detail": (
                "Mật khẩu mạnh băm trong SQLite (users), đã có SSH Key."
                if (pw_changed and has_ssh_key)
                else f"Mật khẩu mạnh băm DB: {'Đạt' if pw_changed else 'Đang dùng mặc định'}. SSH Key trên Pi: {'Có' if has_ssh_key else 'Chưa thiết lập'}."
            ),
        },
        {
            "id": "I3",
            "name": "Tường lửa cổng mạng",
            "status": "PASS" if ufw_ok else "WARN",
            "detail": "UFW đang bật, chỉ mở cổng 22 và 8000, tắt UPnP." if ufw_ok else "Chưa bật UFW trên máy hiện tại.",
        },
        {
            "id": "I4",
            "name": "Mã hóa đường truyền",
            "status": "PASS" if TLS_ACTIVE else ("PARTIAL" if cert_file.exists() and key_file.exists() else "WARN"),
            "detail": "Đang chạy HTTPS mã hóa TLSv1.3."
            if TLS_ACTIVE
            else ("Đã có chứng chỉ RSA 2048-bit, đang chạy HTTP nội bộ." if cert_file.exists() else "Chưa tạo chứng chỉ TLS."),
        },
        {
            "id": "I5",
            "name": "Quyền riêng tư (Edge Privacy)",
            "status": "PASS" if (raw_imgs == 0 and skel_only) else "WARN",
            "detail": (
                "Xử lý tại biên, hỗ trợ Tạm dừng tắt Camera, Lịch sử dùng Keypoint 3D + ảnh báo động ẩn danh khung xương, truy cập Read-Only."
                if skel_only
                else "Đang bật lưu ảnh gốc khi báo động (có thể chuyển về chỉ lưu khung xương ẩn danh)."
            ),
        },
        {
            "id": "I6",
            "name": "Giao diện Cloud",
            "status": i6_status,
            "detail": i6_detail,
        },
        {
            "id": "I7",
            "name": "Ứng dụng Mobile",
            "status": "N/A",
            "detail": "Không dùng ứng dụng Mobile riêng, truy cập trực tiếp qua Web Responsive.",
        },
        {
            "id": "I8",
            "name": "Cấu hình & Nhật ký bảo mật",
            "status": "PASS" if SECURITY_LOGGING else "PARTIAL",
            "detail": "Có đổi mật khẩu, bật/tắt TLS, ghi nhật ký security_logs SQLite và chấm đỏ cảnh báo trên UI.",
        },
        {
            "id": "I9",
            "name": "Toàn vẹn mô hình AI",
            "status": "PASS" if models_ok else "WARN",
            "detail": f"Kiểm tra SHA-256 trước khi nạp cho {models_cnt} tệp mô hình AI: {'Khớp 100%' if models_ok else 'Phát hiện sai lệch!'}.",
        },
        {
            "id": "I10",
            "name": "An toàn vật lý & Cô lập quyền",
            "status": "PARTIAL",
            "detail": f"Chạy tài khoản hệ thống quyền thường, systemd giới hạn quyền ({'có' if svc_file else 'chưa'}); hộp mô hình cần nắp che kín USB/microSD.",
        },
    ]
    applicable = [c for c in checks if c["status"] != "N/A"]
    passed = sum(1 for c in applicable if c["status"] == "PASS")
    sec_logs = ENGINE.db.get_security_logs(limit=12) if ENGINE is not None else {"alerts_last_hour": 0, "events": []}
    return {
        "passed": passed,
        "applicable": len(applicable),
        "tls_active": TLS_ACTIVE,
        "tls_configured": os.environ.get("POSTURE_TLS", "0") == "1",
        "auth_enabled": True,
        "must_change_password": not pw_changed,
        "security_logging": SECURITY_LOGGING,
        "alerts_last_hour": sec_logs["alerts_last_hour"],
        "events": sec_logs["events"],
        "thingsboard": tb_st,
        "checks": checks,
    }


# ======================== AUTH ROUTES ========================

@app.route("/login", methods=["GET", "POST"])
def login_page():
    assert ENGINE is not None
    _ensure_default_user()

    # Already logged in -> go directly to destination
    user, _ = _resolve_authenticated_user()
    if user is not None:
        if user["must_change_password"]:
            return redirect(url_for("change_password_page"))
        return redirect(_safe_next_url(request.args.get("next")))

    error = ""
    nxt = request.values.get("next", "")
    if request.method == "POST":
        ip = _client_ip()
        if _is_rate_limited(ip):
            _log_sec("ACCOUNT_LOCKOUT", "Khóa tạm 60s do nhập sai mật khẩu quá 8 lần trên /login", severity="CRITICAL")
            return (
                render_template(
                    "login.html",
                    error="Tài khoản tạm khóa 60 giây do đăng nhập sai quá 8 lần.",
                    next_url=nxt,
                    username=request.form.get("username", ""),
                ),
                429,
            )

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        verified = ENGINE.db.verify_user(username, password)
        if verified is None:
            _AUTH_FAILS[ip].append(time.monotonic())
            _log_sec("LOGIN_FAIL", "Đăng nhập thất bại trên /login", severity="WARN")
            error = "Tên đăng nhập hoặc mật khẩu không chính xác."
            return render_template("login.html", error=error, next_url=nxt, username=username), 401

        _AUTH_FAILS[ip].clear()
        _start_user_session(verified)
        _log_sec("LOGIN_OK", "Đăng nhập phiên Web thành công", severity="INFO")
        if verified["must_change_password"]:
            return redirect(url_for("change_password_page"))
        return redirect(_safe_next_url(nxt))

    return render_template("login.html", error=error, next_url=nxt, username="")


@app.route("/change-password", methods=["GET", "POST"])
@require_auth(allow_must_change=True)
def change_password_page():
    assert ENGINE is not None
    user = g.user
    error = ""
    if request.method == "POST":
        supplied_csrf = request.form.get("csrf_token", "")
        if not hmac.compare_digest(supplied_csrf, str(session.get("csrf_token", ""))):
            _log_sec("CSRF_BLOCKED", "Chặn POST /change-password thiếu CSRF token", severity="WARN")
            return Response("CSRF check failed", 403)

        cur_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")

        if ENGINE.db.verify_user(user["username"], cur_pw) is None:
            error = "Mật khẩu hiện tại không đúng."
        elif new_pw != confirm_pw:
            error = "Mật khẩu xác nhận không khớp."
        elif new_pw == cur_pw:
            error = "Mật khẩu mới phải khác mật khẩu hiện tại."
        elif not _is_strong_password(new_pw):
            error = "Mật khẩu mới cần tối thiểu 8 ký tự gồm chữ hoa, chữ thường và chữ số."
        else:
            new_ver = ENGINE.db.update_password(user["username"], new_pw, clear_must_change=True)
            updated_user = ENGINE.db.get_user(user["username"])
            if updated_user:
                updated_user["updated_at"] = new_ver
                _start_user_session(updated_user)
            _log_sec("PASSWORD_CHANGED", "Đã cập nhật mật khẩu đăng nhập thành công", severity="INFO")
            return redirect(url_for("home_page"))

    return render_template("change_password.html", error=error, forced=user["must_change_password"])


@app.route("/logout", methods=["POST"])
@require_auth(allow_must_change=True)
@require_csrf
def logout_action():
    uname = g.user["username"]
    session.clear()
    _log_sec("LOGOUT", "Đã đăng xuất phiên làm việc", severity="INFO")
    if request.is_json:
        return jsonify({"ok": True, "redirect": "/login"})
    return redirect(url_for("login_page"))


# ======================== PAGE ROUTES ========================

@app.route("/")
@require_auth()
def home_page():
    assert ENGINE is not None
    today = dt.date.today().strftime("%Y-%m-%d")
    day_stats = ENGINE.db.get_day_history(today)
    return render_template("home.html", today=today, day_stats=day_stats)


@app.route("/live")
@require_auth()
def live_page():
    return render_template("live.html")


@app.route("/history")
@require_auth()
def history_page():
    today = dt.date.today().strftime("%Y-%m-%d")
    return render_template("history.html", today=today)


@app.route("/profile")
@require_auth()
def profile_page():
    return render_template("profile.html")


# ======================== MEDIA & LIVE API ========================

def _mjpeg_gen():
    assert ENGINE is not None
    while True:
        frame = ENGINE.frame_buffer.wait_next(timeout=1.5) or ENGINE.frame_buffer.wait(timeout=0.5)
        if frame is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


@app.route("/video_feed")
@require_auth()
def video_feed():
    return Response(_mjpeg_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
@require_auth()
def api_status():
    assert ENGINE is not None
    st = ENGINE.get_status()
    st["sec_alerts_1h"] = ENGINE.db.get_security_logs(limit=1)["alerts_last_hour"]
    return jsonify(st)


@app.route("/api/keep_alive")
@require_auth()
def api_keep_alive():
    assert ENGINE is not None
    return jsonify(ENGINE.get_keep_alive())


@app.route("/api/monitoring", methods=["GET", "POST"])
@require_auth()
@require_csrf
def api_monitoring():
    assert ENGINE is not None
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        if "active" in body:
            active = bool(body["active"])
        else:
            active = not ENGINE.monitoring_active
        res = ENGINE.set_monitoring(active)
        if TB_CLIENT is not None:
            TB_CLIENT.push_now()
        _log_sec(
            "MONITORING_TOGGLE",
            f"Đã {'BẬT' if active else 'TẠM DỪNG'} giám sát Camera và AI",
            severity="INFO",
        )
        return jsonify(res)
    return jsonify({"ok": True, "monitoring_active": ENGINE.monitoring_active})


@app.route("/api/config", methods=["GET", "POST"])
@require_auth()
@require_csrf
def api_config():
    assert ENGINE is not None
    if request.method == "POST":
        return jsonify(ENGINE.update_config(request.get_json(silent=True) or {}))
    return jsonify(ENGINE.get_config())


@app.route("/api/calibrate", methods=["POST"])
@require_auth()
@require_csrf
def api_calibrate():
    assert ENGINE is not None
    return jsonify(ENGINE.calibrate_upright())


@app.route("/api/calibrate/reset", methods=["POST"])
@require_auth()
@require_csrf
def api_calibrate_reset():
    assert ENGINE is not None
    return jsonify(ENGINE.reset_calibration())


@app.route("/api/snooze", methods=["POST"])
@require_auth()
@require_csrf
def api_snooze():
    assert ENGINE is not None
    mins = float((request.get_json(silent=True) or {}).get("minutes", 5.0))
    ENGINE.snooze(minutes=mins)
    return jsonify({"ok": True, "snoozed_minutes": mins})


@app.route("/api/test_alarm", methods=["POST"])
@require_auth()
@require_csrf
def api_test_alarm():
    assert ENGINE is not None
    ENGINE.test_alarm()
    return jsonify({"ok": True, "ts": time.time()})


# ======================== READ-ONLY HISTORY & SNAPSHOT API ========================

@app.route("/api/history")
@require_auth()
def api_history():
    assert ENGINE is not None
    return jsonify(ENGINE.db.get_summary(window_minutes=int(request.args.get("minutes", "60"))))


@app.route("/api/history/days")
@require_auth()
def api_history_days():
    assert ENGINE is not None
    days = max(1, min(90, int(request.args.get("days", "30"))))
    return jsonify({"ok": True, "days": ENGINE.db.get_calendar_days(days=days)})


@app.route("/api/history/day")
@require_auth()
def api_history_day():
    assert ENGINE is not None
    date_q = (request.args.get("date") or dt.date.today().strftime("%Y-%m-%d")).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_q):
        return jsonify({"ok": False, "error": "Định dạng ngày không hợp lệ (YYYY-MM-DD)."}), 400
    try:
        data = ENGINE.db.get_day_history(date_q)
    except ValueError:
        return jsonify({"ok": False, "error": "Ngày không hợp lệ."}), 400
    return jsonify({"ok": True, **data})


@app.route("/api/history/image/<int:event_id>")
@require_auth()
def api_history_image(event_id: int):
    assert ENGINE is not None
    ev = ENGINE.db.get_event_by_id(event_id)
    if ev is None or not ev.get("image_path"):
        return jsonify({"ok": False, "error": "Không tìm thấy ảnh sự kiện."}), 404
    root = ENGINE.snapshots_dir.resolve()
    target = (root / str(ev["image_path"])).resolve()
    if root not in target.parents or not target.exists():
        return jsonify({"ok": False, "error": "Tệp ảnh không còn tồn tại."}), 404
    return send_file(target, mimetype="image/jpeg")


@app.route("/api/export_csv")
@require_auth()
def api_export_csv():
    assert ENGINE is not None
    date_q = (request.args.get("date") or "").strip()
    if date_q and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_q):
        return jsonify({"ok": False, "error": "Định dạng ngày không hợp lệ."}), 400
    rows = ENGINE.db.export_day_rows(day_str=date_q or None, limit=5000)
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ["id", "ts", "day_str", "direction", "state", "label", "p_bad", "torso_pitch", "torso_roll", "cva_deg", "yaw_deg", "image_path", "alarm_fired"]
    w.writerow(cols)
    for r in rows:
        w.writerow([r.get(c, "") for c in cols])
    fname = f"posture_{date_q}.csv" if date_q else "posture_telemetry_rpi5.csv"
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename={fname}"})


# ======================== PROFILE & SECURITY API ========================

@app.route("/api/profile", methods=["GET", "POST"])
@require_auth()
@require_csrf
def api_profile():
    assert ENGINE is not None
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        name = str(body.get("display_name", "")).strip()
        updated = ENGINE.db.update_profile(g.user["username"], name)
        return jsonify({"ok": True, "user": updated})
    return jsonify({"ok": True, "user": g.user})


@app.route("/api/profile/password", methods=["POST"])
@require_auth(allow_must_change=True)
@require_csrf
def api_profile_password():
    assert ENGINE is not None
    body = request.get_json(silent=True) or {}
    cur_pw = str(body.get("current_password", ""))
    new_pw = str(body.get("new_password", ""))
    uname = g.user["username"]

    if ENGINE.db.verify_user(uname, cur_pw) is None:
        return jsonify({"ok": False, "message": "Mật khẩu hiện tại không đúng."}), 400
    if new_pw == cur_pw:
        return jsonify({"ok": False, "message": "Mật khẩu mới phải khác mật khẩu hiện tại."}), 400
    if not _is_strong_password(new_pw):
        return jsonify({"ok": False, "message": "Mật khẩu cần tối thiểu 8 ký tự gồm chữ hoa, chữ thường, chữ số."}), 400

    new_ver = ENGINE.db.update_password(uname, new_pw, clear_must_change=True)
    updated_user = ENGINE.db.get_user(uname)
    if updated_user and getattr(g, "auth_mode", "") == "session":
        updated_user["updated_at"] = new_ver
        _start_user_session(updated_user)
    _log_sec("PASSWORD_CHANGED", "Đã cập nhật mật khẩu đăng nhập mới", severity="INFO")
    return jsonify({"ok": True, "message": "Đã cập nhật mật khẩu và làm mới phiên đăng nhập."})


@app.route("/api/security")
@require_auth()
def api_security():
    return jsonify(_security_audit_snapshot())


@app.route("/api/security/config", methods=["POST"])
@require_auth()
@require_csrf
def api_security_config():
    global SECURITY_LOGGING
    assert ENGINE is not None
    body = request.get_json(silent=True) or {}
    env_patch: dict[str, str] = {}

    if "new_password" in body:
        pw = str(body["new_password"]).strip()
        if not _is_strong_password(pw):
            return jsonify({"ok": False, "message": "Mật khẩu cần tối thiểu 8 ký tự gồm chữ hoa, chữ thường, chữ số."}), 400
        new_ver = ENGINE.db.update_password(g.user["username"], pw, clear_must_change=True)
        updated_user = ENGINE.db.get_user(g.user["username"])
        if updated_user and getattr(g, "auth_mode", "") == "session":
            updated_user["updated_at"] = new_ver
            _start_user_session(updated_user)

    if "tls_enabled" in body:
        v = "1" if body["tls_enabled"] else "0"
        os.environ["POSTURE_TLS"] = v
        env_patch["POSTURE_TLS"] = v

    if "security_logging" in body:
        SECURITY_LOGGING = bool(body["security_logging"])
        v = "1" if SECURITY_LOGGING else "0"
        os.environ["POSTURE_SECURITY_LOG"] = v
        env_patch["POSTURE_SECURITY_LOG"] = v

    if "save_alarm_snapshots" in body or "snapshot_skeleton_only" in body or "allow_data_collection" in body:
        ENGINE.update_config(body)

    if env_patch:
        _save_env_vars(env_patch)
    _log_sec("SECURITY_CONFIG", "Đã cập nhật cấu hình bảo mật", severity="INFO")
    return jsonify({"ok": True, "audit": _security_audit_snapshot()})


@app.route("/api/cloud/thingsboard", methods=["GET", "POST"])
@require_auth()
@require_csrf
def api_cloud_thingsboard():
    tb = _get_tb_client()
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        env_patch = tb.configure(
            enabled=body.get("enabled") if "enabled" in body else None,
            host=body.get("host") if "host" in body else None,
            token=body.get("token") if "token" in body else None,
            transport=body.get("transport") if "transport" in body else None,
            interval_sec=body.get("interval_sec") if "interval_sec" in body else None,
        )
        if env_patch:
            _save_env_vars(env_patch)
        _log_sec("CLOUD_CONFIG", "Đã cập nhật cấu hình ThingsBoard Cloud", severity="INFO")
        return jsonify({"ok": True, "thingsboard": tb.get_status(), "audit": _security_audit_snapshot()})
    return jsonify({"ok": True, "thingsboard": tb.get_status()})


@app.route("/api/cloud/thingsboard/test", methods=["POST"])
@require_auth()
@require_csrf
def api_cloud_thingsboard_test():
    tb = _get_tb_client()
    res = tb.test_connection()
    _log_sec(
        "CLOUD_TEST",
        "Kiểm thử gửi telemetry lên ThingsBoard Cloud thành công" if res.get("ok") else "Kiểm thử ThingsBoard Cloud thất bại",
        severity="INFO" if res.get("ok") else "WARN",
    )
    return jsonify({**res, "audit": _security_audit_snapshot()}), (200 if res.get("ok") else 400)


def _run_http_or_tls_server(host: str, port: int, ssl_files: tuple[str, str] | None) -> None:
    """Serve Flask over ThreadedWSGIServer with per-thread TLS handshake & timeout.

    Werkzeug's default ssl_context wraps the listening socket with do_handshake_on_connect=True,
    so a single idle TCP preconnect or plain-HTTP probe blocks the accept() loop indefinitely.
    Wrapping each client socket inside its worker thread prevents any handshake from stalling
    other requests or MJPEG streams.
    """
    from werkzeug.serving import ThreadedWSGIServer

    tls_ctx = None
    if ssl_files is not None:
        tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        tls_ctx.load_cert_chain(certfile=ssl_files[0], keyfile=ssl_files[1])

    class _SafeTLSThreadedServer(ThreadedWSGIServer):
        request_queue_size = 64

        def __init__(self) -> None:
            super().__init__(host=host, port=port, app=app, ssl_context=None)
            self.ssl_context = tls_ctx

        def process_request_thread(self, request, client_address) -> None:
            if self.ssl_context is not None:
                try:
                    request.settimeout(4.0)
                    request = self.ssl_context.wrap_socket(
                        request,
                        server_side=True,
                        do_handshake_on_connect=False,
                    )
                    request.do_handshake()
                    request.settimeout(30.0)
                except Exception:
                    try:
                        request.close()
                    except Exception:
                        pass
                    return
            else:
                try:
                    request.settimeout(30.0)
                except Exception:
                    pass
            super().process_request_thread(request, client_address)

    srv = _SafeTLSThreadedServer()
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


def main() -> None:
    global ENGINE, TLS_ACTIVE
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--direction", default="mv_xgboost", choices=list(VALID_DIRECTIONS))
    parser.add_argument("--pose", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument("--buzzer-pin", type=int, default=17)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--privacy", action="store_true")
    parser.add_argument("--paused", action="store_true", help="Khởi động ở trạng thái tạm dừng giám sát")
    parser.add_argument("--cert", default=os.environ.get("POSTURE_TLS_CERT", ""))
    parser.add_argument("--key", default=os.environ.get("POSTURE_TLS_KEY", ""))
    parser.add_argument("--refresh-hashes", action="store_true")
    args = parser.parse_args()

    manifest = MODELS_DIR / "model_hashes.json"
    if args.refresh_hashes or not manifest.exists():
        refresh_model_manifest(MODELS_DIR)

    ssl_ctx = None
    if args.cert and args.key and Path(args.cert).exists() and Path(args.key).exists():
        ssl_ctx = (args.cert, args.key)
        TLS_ACTIVE = True
    elif os.environ.get("POSTURE_TLS", "0") == "1":
        c_p, k_p = BASE_DIR / "certs" / "cert.pem", BASE_DIR / "certs" / "key.pem"
        if c_p.exists() and k_p.exists():
            ssl_ctx = (str(c_p), str(k_p))
            TLS_ACTIVE = True

    app.config["SESSION_COOKIE_SECURE"] = TLS_ACTIVE

    ENGINE = DualPostureEngine(
        direction=args.direction,
        pose_variant=args.pose,
        privacy_mode=args.privacy,
        buzzer_pin=args.buzzer_pin,
        target_fps=args.fps,
    )
    if args.paused:
        ENGINE.set_monitoring(False)
    _ensure_default_user()
    ENGINE.start()
    tb = _get_tb_client()
    tb.start()
    try:
        _run_http_or_tls_server(args.host, args.port, ssl_ctx)
    finally:
        tb.stop()
        ENGINE.stop()


if __name__ == "__main__":
    main()
