from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def _hash_password(password: str, iterations: int = 260_000) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations).hex()
    return f"pbkdf2:sha256:{iterations}${salt}${dk}"


def _verify_password(stored_hash: str, password: str) -> bool:
    try:
        scheme, salt, expected = stored_hash.split("$", 2)
        parts = scheme.split(":")
        if len(parts) == 3 and parts[0] == "pbkdf2" and parts[1] == "sha256":
            iters = int(parts[2])
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iters).hex()
            return hmac.compare_digest(dk, expected)
    except Exception:
        pass
    try:
        from werkzeug.security import check_password_hash
        return check_password_hash(stored_hash, password)
    except Exception:
        return False


def _local_day_str(ts: float | None = None) -> str:
    return dt.datetime.fromtimestamp(time.time() if ts is None else ts).strftime("%Y-%m-%d")


def _day_bounds_epoch(day_str: str) -> tuple[float, float]:
    d = dt.datetime.strptime(day_str, "%Y-%m-%d")
    start = d.timestamp()
    end = (d + dt.timedelta(days=1)).timestamp()
    return start, end


class PostureDatabase:
    """SQLite WAL storage with separated WRITE (engine/auth) and READ-ONLY (history) access."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def _conn_ro(self):
        """Genuine SQLite read-only connection used by history and export queries."""
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL DEFAULT 'Quản trị viên',
                    must_change_password INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS posture_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    day_str TEXT NOT NULL DEFAULT '',
                    direction TEXT NOT NULL,
                    state TEXT NOT NULL,
                    label TEXT NOT NULL,
                    p_bad REAL NOT NULL,
                    torso_pitch REAL,
                    torso_roll REAL,
                    cva_deg REAL,
                    yaw_deg REAL,
                    keypoints_json TEXT DEFAULT '',
                    image_path TEXT DEFAULT '',
                    alarm_fired INTEGER DEFAULT 0
                )
            """)

            # Auto-migrate legacy posture_logs.db seamlessly
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(posture_events)").fetchall()}
            migrations = (
                ("day_str", "TEXT NOT NULL DEFAULT ''"),
                ("keypoints_json", "TEXT DEFAULT ''"),
                ("image_path", "TEXT DEFAULT ''"),
            )
            for col, ddl in migrations:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE posture_events ADD COLUMN {col} {ddl}")

            # Backfill empty day_str on migrated rows
            empty_rows = conn.execute("SELECT id, ts FROM posture_events WHERE day_str = ''").fetchall()
            if empty_rows:
                conn.executemany(
                    "UPDATE posture_events SET day_str = ? WHERE id = ?",
                    [(_local_day_str(r["ts"]), r["id"]) for r in empty_rows],
                )

            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON posture_events(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_day_ts ON posture_events(day_str, ts)")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS security_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    severity TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    ip TEXT NOT NULL,
                    detail TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_seclogs_ts ON security_logs(ts)")

            # Scrub legacy username mentions from historical security logs
            legacy_logs = conn.execute(
                "SELECT id, detail FROM security_logs WHERE detail LIKE '%''%' OR detail LIKE '%admin%'"
            ).fetchall()
            if legacy_logs:
                cleaned = []
                for r in legacy_logs:
                    txt = str(r["detail"] or "")
                    txt = re.sub(r"tài khoản\s*'[^']+'", "phiên Web", txt, flags=re.IGNORECASE)
                    txt = re.sub(r"Người dùng\s*'[^']+'\s*đã", "Đã", txt, flags=re.IGNORECASE)
                    txt = re.sub(r"'admin'", "tài khoản hệ thống", txt, flags=re.IGNORECASE)
                    if txt != r["detail"]:
                        cleaned.append((txt, r["id"]))
                if cleaned:
                    conn.executemany("UPDATE security_logs SET detail = ? WHERE id = ?", cleaned)

    # ======================== USERS / AUTH ========================

    def ensure_default_user(
        self,
        username: str = "admin",
        default_password: str = "Posture123",
        display_name: str = "Quản trị viên PostureCare",
        must_change: bool = True,
    ) -> dict:
        now = time.time()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if row is not None:
                return self._public_user(row)
            pw_hash = _hash_password(default_password)
            conn.execute(
                """INSERT INTO users (username, password_hash, display_name, must_change_password, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (username, pw_hash, display_name, 1 if must_change else 0, now, now),
            )
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return self._public_user(row)

    @staticmethod
    def _public_user(row: sqlite3.Row) -> dict:
        return {
            "id": int(row["id"]),
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "must_change_password": bool(row["must_change_password"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def get_user(self, username: str) -> dict | None:
        with self._conn_ro() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return self._public_user(row) if row is not None else None

    def verify_user(self, username: str, password: str) -> dict | None:
        if not username or not password:
            return None
        with self._conn_ro() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            return None
        if _verify_password(str(row["password_hash"]), password):
            return self._public_user(row)
        return None

    def update_password(self, username: str, new_password: str, clear_must_change: bool = True) -> float:
        now = time.time()
        pw_hash = _hash_password(new_password)
        with self._lock, self._conn() as conn:
            conn.execute(
                """UPDATE users
                   SET password_hash = ?, must_change_password = ?, updated_at = ?
                   WHERE username = ?""",
                (pw_hash, 0 if clear_must_change else 1, now, username),
            )
        return now

    def update_profile(self, username: str, display_name: str) -> dict | None:
        clean_name = display_name.strip()[:64] or username
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE users SET display_name = ? WHERE username = ?",
                (clean_name, username),
            )
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return self._public_user(row) if row is not None else None

    # ======================== WRITE: ENGINE & SECURITY ========================

    def log_sample(
        self,
        direction: str,
        state: str,
        label: str,
        p_bad: float,
        torso_pitch: float,
        torso_roll: float,
        cva_deg: float,
        yaw_deg: float,
        alarm_fired: bool = False,
        keypoints_3d: list[list[float]] | None = None,
        image_path: str = "",
        ts: float | None = None,
    ) -> int:
        now = time.time() if ts is None else float(ts)
        day_str = _local_day_str(now)
        kp_json = ""
        if keypoints_3d is not None:
            rounded = [[round(float(v), 4) for v in pt] for pt in keypoints_3d]
            kp_json = json.dumps(rounded, separators=(",", ":"))
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO posture_events
                   (ts, day_str, direction, state, label, p_bad, torso_pitch, torso_roll, cva_deg, yaw_deg,
                    keypoints_json, image_path, alarm_fired)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now,
                    day_str,
                    direction,
                    state,
                    label,
                    round(float(p_bad), 3),
                    round(float(torso_pitch), 2),
                    round(float(torso_roll), 2),
                    round(float(cva_deg), 1),
                    round(float(yaw_deg), 1),
                    kp_json,
                    str(image_path or ""),
                    1 if alarm_fired else 0,
                ),
            )
            return int(cur.lastrowid)

    def log_security_event(self, event_type: str, ip: str, detail: str, severity: str = "WARN") -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO security_logs (ts, severity, event_type, ip, detail) VALUES (?, ?, ?, ?, ?)",
                (time.time(), severity, event_type, ip, detail),
            )

    def cleanup_old_data(self, retain_days: int = 30, snapshots_root: Path | None = None) -> int:
        cutoff = time.time() - max(1, int(retain_days)) * 86400.0
        with self._lock, self._conn() as conn:
            old_imgs = conn.execute(
                "SELECT image_path FROM posture_events WHERE ts < ? AND image_path != ''",
                (cutoff,),
            ).fetchall()
            cur = conn.execute("DELETE FROM posture_events WHERE ts < ?", (cutoff,))
            deleted = cur.rowcount
        if snapshots_root is not None:
            for r in old_imgs:
                rel = str(r["image_path"] or "").strip()
                if rel:
                    p = (snapshots_root / rel).resolve()
                    try:
                        if snapshots_root.resolve() in p.parents and p.exists():
                            p.unlink(missing_ok=True)
                    except Exception:
                        pass
        return int(deleted)

    # ======================== READ-ONLY: SECURITY & HISTORY ========================

    def get_security_logs(self, limit: int = 20, alert_window_min: int = 60) -> dict:
        cutoff = time.time() - alert_window_min * 60.0
        with self._conn_ro() as conn:
            rows = conn.execute(
                "SELECT ts, severity, event_type, ip, detail FROM security_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            alerts_1h = conn.execute(
                "SELECT COUNT(*) AS cnt FROM security_logs WHERE ts >= ? AND severity IN ('WARN', 'CRITICAL')",
                (cutoff,),
            ).fetchone()["cnt"]
        return {
            "alerts_last_hour": int(alerts_1h),
            "events": [dict(r) for r in rows],
        }

    def get_summary(self, window_minutes: int = 60) -> dict:
        cutoff = time.time() - window_minutes * 60.0
        with self._conn_ro() as conn:
            rows = conn.execute(
                "SELECT * FROM posture_events WHERE ts >= ? ORDER BY ts DESC LIMIT 600",
                (cutoff,),
            ).fetchall()
        active_rows = [r for r in rows if r["state"] != "AWAY"]
        total = len(active_rows)
        good = sum(1 for r in active_rows if r["label"] == "TUP" or r["state"] == "GOOD")
        alarms = sum(1 for r in rows if r["alarm_fired"] == 1)
        by_label: dict[str, int] = {}
        for r in active_rows:
            by_label[r["label"]] = by_label.get(r["label"], 0) + 1
        recent = [
            {
                "id": int(r["id"]),
                "ts": r["ts"],
                "direction": r["direction"],
                "label": r["label"],
                "torso_pitch": r["torso_pitch"],
                "cva_deg": r["cva_deg"],
                "has_image": bool(r["image_path"]),
            }
            for r in rows
            if r["alarm_fired"] == 1
        ][:15]
        return {
            "window_minutes": window_minutes,
            "total_samples": total,
            "good_pct": round(good / total * 100.0, 1) if total > 0 else 100.0,
            "bad_pct": round((total - good) / total * 100.0, 1) if total > 0 else 0.0,
            "alarms_count": alarms,
            "by_label": by_label,
            "recent_alarms": recent,
        }

    def get_calendar_days(self, days: int = 30) -> list[dict]:
        cutoff_day = (dt.date.today() - dt.timedelta(days=max(1, days) - 1)).strftime("%Y-%m-%d")
        with self._conn_ro() as conn:
            rows = conn.execute(
                """SELECT day_str,
                          COUNT(*) AS total_rows,
                          SUM(CASE WHEN state != 'AWAY' THEN 1 ELSE 0 END) AS active_rows,
                          SUM(CASE WHEN state != 'AWAY' AND (state = 'GOOD' OR label = 'TUP') THEN 1 ELSE 0 END) AS good_rows,
                          SUM(CASE WHEN alarm_fired = 1 THEN 1 ELSE 0 END) AS alarms_count
                   FROM posture_events
                   WHERE day_str >= ?
                   GROUP BY day_str
                   ORDER BY day_str DESC""",
                (cutoff_day,),
            ).fetchall()
        out = []
        for r in rows:
            act = int(r["active_rows"] or 0)
            good = int(r["good_rows"] or 0)
            out.append(
                {
                    "day": str(r["day_str"]),
                    "total_rows": int(r["total_rows"] or 0),
                    "active_rows": act,
                    "good_pct": round(good / act * 100.0, 1) if act > 0 else None,
                    "alarms_count": int(r["alarms_count"] or 0),
                }
            )
        return out

    def get_day_history(
        self,
        day_str: str | None = None,
        gap_threshold_sec: float = 30.0,
        max_samples: int = 360,
    ) -> dict:
        """Read-only 24-hour (00:00..23:59) posture timeline + 3D keypoint samples for a single date.

        Time intervals with no data or gaps > gap_threshold_sec are explicitly classified as OFF
        (device powered off or monitoring paused) and excluded from posture accuracy percentages.
        """
        target_day = day_str or _local_day_str()
        day_start, _ = _day_bounds_epoch(target_day)

        with self._conn_ro() as conn:
            rows = conn.execute(
                """SELECT id, ts, direction, state, label, p_bad, torso_pitch, torso_roll,
                          cva_deg, yaw_deg, keypoints_json, image_path, alarm_fired
                   FROM posture_events
                   WHERE day_str = ?
                   ORDER BY ts ASC""",
                (target_day,),
            ).fetchall()

        segments: list[dict] = []
        durations = {"GOOD": 0.0, "WARNING": 0.0, "ALARM": 0.0, "AWAY": 0.0}
        by_label: dict[str, int] = {}
        alarms_count = 0

        def _norm_state(raw_state: str, raw_label: str) -> str:
            st = (raw_state or "").upper()
            if st == "AWAY":
                return "AWAY"
            if st == "ALARM":
                return "ALARM"
            if st in ("WARNING", "GRACE"):
                return "WARNING" if st == "WARNING" else ("GOOD" if raw_label == "TUP" else "WARNING")
            return "GOOD" if (st == "GOOD" or raw_label == "TUP") else "WARNING"

        # Build continuous colored intervals; gaps > gap_threshold_sec remain blank (OFF / paused)
        default_step = 4.0
        n = len(rows)
        for i, r in enumerate(rows):
            sec = max(0.0, min(86399.0, float(r["ts"]) - day_start))
            st = _norm_state(r["state"], r["label"])
            if r["alarm_fired"] == 1:
                alarms_count += 1
            if st != "AWAY":
                lbl = str(r["label"] or "TUP")
                by_label[lbl] = by_label.get(lbl, 0) + 1

            if i + 1 < n:
                nxt_sec = max(0.0, min(86399.0, float(rows[i + 1]["ts"]) - day_start))
                dt_sec = nxt_sec - sec
                seg_end = nxt_sec if dt_sec <= gap_threshold_sec else min(86400.0, sec + default_step)
            else:
                seg_end = min(86400.0, sec + default_step)

            dur = max(1.0, seg_end - sec)
            durations[st] = durations.get(st, 0.0) + dur

            if segments and segments[-1]["state"] == st and (sec - segments[-1]["end_sec"]) <= 2.0:
                segments[-1]["end_sec"] = round(seg_end, 1)
                segments[-1]["count"] += 1
            else:
                segments.append(
                    {
                        "start_sec": round(sec, 1),
                        "end_sec": round(seg_end, 1),
                        "state": st,
                        "count": 1,
                    }
                )

        # Downsample evenly if day has many rows, while ALWAYS keeping ALARM, first, and last rows
        if n > max_samples and max_samples >= 2:
            keep_idx = {int(round(i * (n - 1) / (max_samples - 1))) for i in range(max_samples)}
            picked = [r for idx, r in enumerate(rows) if (idx in keep_idx or r["alarm_fired"] == 1)]
        else:
            picked = list(rows)

        samples = []
        for r in picked:
            sec = max(0.0, min(86399.0, float(r["ts"]) - day_start))
            kps = None
            raw_kp = r["keypoints_json"]
            if raw_kp:
                try:
                    kps = json.loads(raw_kp)
                except Exception:
                    kps = None
            samples.append(
                {
                    "id": int(r["id"]),
                    "ts": float(r["ts"]),
                    "sec_of_day": round(sec, 1),
                    "time_str": dt.datetime.fromtimestamp(float(r["ts"])).strftime("%H:%M:%S"),
                    "direction": str(r["direction"]),
                    "state": _norm_state(r["state"], r["label"]),
                    "raw_state": str(r["state"]),
                    "label": str(r["label"]),
                    "p_bad": float(r["p_bad"]),
                    "torso_pitch": float(r["torso_pitch"] or 0.0),
                    "torso_roll": float(r["torso_roll"] or 0.0),
                    "cva_deg": float(r["cva_deg"] or 90.0),
                    "yaw_deg": float(r["yaw_deg"] or 0.0),
                    "keypoints": kps,
                    "has_image": bool(r["image_path"]),
                    "alarm_fired": bool(r["alarm_fired"]),
                }
            )

        active_sec = durations["GOOD"] + durations["WARNING"] + durations["ALARM"]
        good_pct = round(durations["GOOD"] / active_sec * 100.0, 1) if active_sec > 0 else None
        bad_counts = {k: v for k, v in by_label.items() if k not in ("TUP", "AWAY")}
        top_bad = max(bad_counts, key=bad_counts.get) if bad_counts else None

        return {
            "day": target_day,
            "has_data": n > 0,
            "total_rows": n,
            "active_sec": round(active_sec, 1),
            "good_sec": round(durations["GOOD"], 1),
            "warning_sec": round(durations["WARNING"], 1),
            "alarm_sec": round(durations["ALARM"], 1),
            "away_sec": round(durations["AWAY"], 1),
            "off_sec": round(max(0.0, 86400.0 - active_sec - durations["AWAY"]), 1),
            "good_pct": good_pct,
            "bad_pct": round(100.0 - good_pct, 1) if good_pct is not None else None,
            "alarms_count": alarms_count,
            "top_bad_label": top_bad,
            "by_label": by_label,
            "segments": segments,
            "samples": samples,
        }

    def get_event_by_id(self, event_id: int) -> dict | None:
        with self._conn_ro() as conn:
            row = conn.execute("SELECT * FROM posture_events WHERE id = ?", (int(event_id),)).fetchone()
            return dict(row) if row is not None else None

    def export_day_rows(self, day_str: str | None = None, limit: int = 5000) -> list[dict]:
        with self._conn_ro() as conn:
            if day_str:
                rows = conn.execute(
                    """SELECT id, ts, day_str, direction, state, label, p_bad, torso_pitch,
                              torso_roll, cva_deg, yaw_deg, image_path, alarm_fired
                       FROM posture_events
                       WHERE day_str = ?
                       ORDER BY ts ASC LIMIT ?""",
                    (day_str, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT id, ts, day_str, direction, state, label, p_bad, torso_pitch,
                              torso_roll, cva_deg, yaw_deg, image_path, alarm_fired
                       FROM posture_events
                       ORDER BY ts DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
