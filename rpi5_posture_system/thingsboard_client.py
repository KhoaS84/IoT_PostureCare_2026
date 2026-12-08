"""ThingsBoard Cloud client for PostureCare-IoT (Edge-first, Privacy-by-Design).

Publishes ONLY anonymized numeric posture telemetry and device health metrics
to ThingsBoard Cloud (thingsboard.cloud / eu.thingsboard.cloud) over TLS:
  - Transport 'auto': prefers MQTTS (8883, 2-way RPC) when paho-mqtt and port 8883
    are available, and seamlessly falls back to HTTPS REST API (443) if campus Wi-Fi
    blocks MQTT ports.
  - Strictly ZERO raw camera images, video streams, or user credentials leave the LAN.
  - Access Token is read from .env (chmod 600) and never returned in status APIs.
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable


def _read_cpu_temp_c() -> float | None:
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if p.exists():
            return round(int(p.read_text(encoding="utf-8").strip()) / 1000.0, 1)
    except Exception:
        pass
    return None


def _clean_host(raw_host: str) -> str:
    h = str(raw_host or "thingsboard.cloud").strip()
    h = h.replace("https://", "").replace("http://", "").strip("/")
    return h or "thingsboard.cloud"


class ThingsBoardClient:
    """Non-blocking background telemetry & remote-control client for ThingsBoard Cloud."""

    def __init__(
        self,
        telemetry_provider: Callable[[], dict],
        rpc_handler: Callable[[str, dict], dict] | None = None,
        enabled: bool | None = None,
        host: str | None = None,
        token: str | None = None,
        transport: str | None = None,
        interval_sec: float | None = None,
    ) -> None:
        self._telemetry_provider = telemetry_provider
        self._rpc_handler = rpc_handler

        self._lock = threading.Lock()
        self.enabled = (
            bool(enabled)
            if enabled is not None
            else os.environ.get("TB_ENABLED", "0").strip() == "1"
        )
        self.host = _clean_host(host if host is not None else os.environ.get("TB_HOST", "thingsboard.cloud"))
        self._token = str(token if token is not None else os.environ.get("TB_TOKEN", "")).strip()
        raw_tr = str(transport if transport is not None else os.environ.get("TB_TRANSPORT", "auto")).strip().lower()
        self.transport = raw_tr if raw_tr in ("auto", "https", "mqtts") else "auto"
        try:
            self.interval_sec = max(
                2.0,
                min(60.0, float(interval_sec if interval_sec is not None else os.environ.get("TB_INTERVAL_SEC", "5"))),
            )
        except Exception:
            self.interval_sec = 5.0

        self._running = False
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._mqtt = None
        self._mqtt_connected = False

        self._transport_active = "none"
        self._connected = False
        self._sent_count = 0
        self._last_ok_ts = 0.0
        self._last_error = ""
        self._last_attr_poll = 0.0
        self._last_shared_mon: bool | None = None

    @property
    def token_configured(self) -> bool:
        with self._lock:
            return len(self._token) >= 6

    def is_secure_active(self) -> bool:
        with self._lock:
            return bool(self.enabled and len(self._token) >= 6 and self._connected)

    def configure(
        self,
        enabled: bool | None = None,
        host: str | None = None,
        token: str | None = None,
        transport: str | None = None,
        interval_sec: float | None = None,
    ) -> dict[str, str]:
        env_patch: dict[str, str] = {}
        restart_mqtt = False
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
                os.environ["TB_ENABLED"] = "1" if self.enabled else "0"
                env_patch["TB_ENABLED"] = os.environ["TB_ENABLED"]
                restart_mqtt = True
            if host is not None:
                self.host = _clean_host(host)
                os.environ["TB_HOST"] = self.host
                env_patch["TB_HOST"] = self.host
                restart_mqtt = True
            if token is not None and str(token).strip():
                self._token = str(token).strip()
                os.environ["TB_TOKEN"] = self._token
                env_patch["TB_TOKEN"] = self._token
                restart_mqtt = True
            if transport is not None and str(transport).strip().lower() in ("auto", "https", "mqtts"):
                self.transport = str(transport).strip().lower()
                os.environ["TB_TRANSPORT"] = self.transport
                env_patch["TB_TRANSPORT"] = self.transport
                restart_mqtt = True
            if interval_sec is not None:
                try:
                    self.interval_sec = max(2.0, min(60.0, float(interval_sec)))
                    os.environ["TB_INTERVAL_SEC"] = str(self.interval_sec)
                    env_patch["TB_INTERVAL_SEC"] = str(self.interval_sec)
                except Exception:
                    pass
            if not self.enabled:
                self._connected = False
                self._transport_active = "none"
                self._last_error = ""
        if restart_mqtt:
            self._stop_mqtt()
            self._wake.set()
        return env_patch

    def get_status(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "host": self.host,
                "token_configured": len(self._token) >= 6,
                "transport": self.transport,
                "transport_active": self._transport_active,
                "interval_sec": self.interval_sec,
                "connected": self._connected,
                "sent_count": self._sent_count,
                "last_ok_ts": self._last_ok_ts,
                "last_error": self._last_error,
            }

    def build_payload(self) -> tuple[dict, dict]:
        """Extract strictly anonymized numeric telemetry and device attributes."""
        st = self._telemetry_provider() or {}
        ang = st.get("angles") or {}
        fsm = st.get("fsm") or {}
        probs = st.get("probs") or {}

        cur_state = str(fsm.get("state") or st.get("state") or "AWAY")
        cur_label = str(fsm.get("predicted_label") or st.get("label") or "AWAY")
        smooth_p_bad = float(fsm.get("smooth_p_bad", st.get("smooth_p_bad", 0.0)))
        if "p_bad" in st:
            raw_p_bad = float(st["p_bad"])
        elif probs and "TUP" in probs:
            raw_p_bad = max(0.0, min(1.0, 1.0 - float(probs["TUP"])))
        else:
            raw_p_bad = smooth_p_bad

        telemetry = {
            "state": cur_state,
            "label": cur_label,
            "p_bad": round(raw_p_bad, 3),
            "smooth_p_bad": round(smooth_p_bad, 3),
            "torso_pitch": round(float(ang.get("torso_pitch_deg", 0.0)), 1),
            "torso_roll": round(float(ang.get("torso_roll_deg", 0.0)), 1),
            "cva_deg": round(float(ang.get("approx_cva_deg", 90.0)), 1),
            "shoulder_slope": round(float(ang.get("shoulder_slope_deg", 0.0)), 1),
            "bad_elapsed_sec": round(float(fsm.get("bad_elapsed_sec", st.get("bad_elapsed_sec", 0.0))), 1),
            "total_alarms": int(fsm.get("total_alarms", st.get("total_alarms", 0))),
            "fps": round(float(st.get("fps", 0.0)), 1),
            "monitoring_active": 1 if st.get("monitoring_active", True) else 0,
            "good_pct_1h": round(float(st.get("good_pct_1h", 100.0)), 1),
            "alarms_1h": int(st.get("alarms_1h", 0)),
        }
        cpu_temp = _read_cpu_temp_c()
        if cpu_temp is None and isinstance(st.get("system"), dict) and st["system"].get("cpu_temp_c") is not None:
            cpu_temp = round(float(st["system"]["cpu_temp_c"]), 1)
        if cpu_temp is not None:
            telemetry["cpu_temp_c"] = cpu_temp

        attrs = {
            "model_direction": str(st.get("direction", "mv_xgboost")),
            "camera_backend": str(st.get("camera_backend", "Unknown")),
            "gpio_ready": bool(st.get("gpio_ready", False)),
            "calibrated": bool(st.get("calibrated", False)),
            "privacy_edge_only": True,
        }
        return telemetry, attrs

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="thingsboard-cloud", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        self._stop_mqtt()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def push_now(self) -> None:
        self._wake.set()

    def test_connection(self) -> dict:
        with self._lock:
            host = self.host
            token = self._token
            transport = self.transport
        if len(token) < 6:
            return {"ok": False, "message": "Chưa nhập Access Token của thiết bị trên ThingsBoard Cloud."}
        telemetry, attrs = self.build_payload()
        ok, used, err = self._send_once(host, token, transport, telemetry, attrs)
        with self._lock:
            if ok:
                self._connected = True
                self._transport_active = used
                self._sent_count += 1
                self._last_ok_ts = time.time()
                self._last_error = ""
            else:
                self._connected = False
                self._last_error = err
        return {
            "ok": ok,
            "transport_active": used,
            "message": f"Đã gửi telemetry thành công qua {used.upper()}." if ok else f"Kết nối thất bại: {err}",
            "status": self.get_status(),
        }

    # ======================== TRANSPORTS ========================

    def _post_https_json(self, host: str, token: str, endpoint: str, payload: dict) -> None:
        safe_token = urllib.parse.quote(token, safe="")
        url = f"https://{host}/api/v1/{safe_token}/{endpoint}"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "PostureCare-IoT/2.0"},
            method="POST",
        )
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=6.0, context=ctx) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"HTTP {resp.status}")

    def _poll_https_shared_attrs(self, host: str, token: str) -> None:
        if self._rpc_handler is None:
            return
        safe_token = urllib.parse.quote(token, safe="")
        url = f"https://{host}/api/v1/{safe_token}/attributes?sharedKeys=monitoring_active,alarm_sec"
        req = urllib.request.Request(url, headers={"User-Agent": "PostureCare-IoT/2.0"}, method="GET")
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=5.0, context=ctx) as resp:
                if resp.status != 200:
                    return
                raw = resp.read().decode("utf-8", errors="ignore").strip()
                if not raw:
                    return
                body = json.loads(raw)
                shared = body.get("shared") if isinstance(body, dict) else None
                if not isinstance(shared, dict):
                    return
                if "monitoring_active" in shared:
                    val = bool(shared["monitoring_active"])
                    if self._last_shared_mon is not None and val != self._last_shared_mon:
                        self._rpc_handler("setMonitoring", {"active": val})
                    self._last_shared_mon = val
                if "alarm_sec" in shared:
                    self._rpc_handler("setAlarmSec", {"alarm_sec": float(shared["alarm_sec"])})
        except Exception:
            pass

    def _ensure_mqtt(self, host: str, token: str) -> bool:
        if self._mqtt is not None and self._mqtt_connected:
            return True
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except Exception:
            return False

        # Quick TCP reachability check on port 8883 before starting MQTT loop
        try:
            with socket.create_connection((host, 8883), timeout=2.5):
                pass
        except Exception:
            return False

        self._stop_mqtt()
        try:
            if hasattr(mqtt, "CallbackAPIVersion"):
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            else:
                client = mqtt.Client()
            client.username_pw_set(token)
            client.tls_set(tls_version=ssl.PROTOCOL_TLS_CLIENT)

            connected_ev = threading.Event()

            def _on_connect(cl, _ud, _flags, rc, *_args):
                ok = rc == 0 or str(rc) == "Success"
                self._mqtt_connected = ok
                if ok:
                    cl.subscribe("v1/devices/me/rpc/request/+", qos=1)
                    connected_ev.set()

            def _on_disconnect(_cl, *_args):
                self._mqtt_connected = False

            def _on_message(cl, _ud, msg):
                try:
                    req_id = msg.topic.rsplit("/", 1)[-1]
                    data = json.loads(msg.payload.decode("utf-8", errors="ignore"))
                    method = str(data.get("method", ""))
                    params = data.get("params")
                    if not isinstance(params, dict):
                        params = {"value": params}
                    res = self._rpc_handler(method, params) if self._rpc_handler else {"ok": False}
                    cl.publish(f"v1/devices/me/rpc/response/{req_id}", json.dumps(res), qos=1)
                except Exception:
                    pass

            client.on_connect = _on_connect
            client.on_disconnect = _on_disconnect
            client.on_message = _on_message
            client.connect(host, 8883, keepalive=30)
            client.loop_start()
            if connected_ev.wait(timeout=4.0):
                self._mqtt = client
                return True
            client.loop_stop()
            client.disconnect()
            return False
        except Exception:
            self._stop_mqtt()
            return False

    def _stop_mqtt(self) -> None:
        cl = self._mqtt
        self._mqtt = None
        self._mqtt_connected = False
        if cl is not None:
            try:
                cl.loop_stop()
                cl.disconnect()
            except Exception:
                pass

    def _send_once(
        self,
        host: str,
        token: str,
        transport: str,
        telemetry: dict,
        attrs: dict | None = None,
    ) -> tuple[bool, str, str]:
        if transport in ("auto", "mqtts"):
            if self._ensure_mqtt(host, token) and self._mqtt is not None:
                try:
                    info = self._mqtt.publish("v1/devices/me/telemetry", json.dumps(telemetry, separators=(",", ":")), qos=1)
                    if attrs:
                        self._mqtt.publish("v1/devices/me/attributes", json.dumps(attrs, separators=(",", ":")), qos=1)
                    info.wait_for_publish(timeout=3.0)
                    return True, "mqtts", ""
                except Exception as exc:
                    self._stop_mqtt()
                    if transport == "mqtts":
                        return False, "mqtts", str(exc)[:140]
            elif transport == "mqtts":
                return False, "mqtts", "Không kết nối được MQTTS cổng 8883 (kiểm tra paho-mqtt hoặc firewall)."

        try:
            self._post_https_json(host, token, "telemetry", telemetry)
            if attrs:
                self._post_https_json(host, token, "attributes", attrs)
            return True, "https", ""
        except urllib.error.HTTPError as exc:
            return False, "https", f"HTTP {exc.code} (kiểm tra Access Token hoặc Host)"
        except Exception as exc:
            return False, "https", str(exc)[:140]

    def _loop(self) -> None:
        backoff = 0.0
        attr_tick = 0
        while self._running:
            with self._lock:
                enabled = self.enabled
                host = self.host
                token = self._token
                transport = self.transport
                interval = self.interval_sec

            if not enabled or len(token) < 6:
                self._stop_mqtt()
                self._wake.wait(timeout=2.0)
                self._wake.clear()
                continue

            telemetry, attrs = self.build_payload()
            send_attrs = attrs if (attr_tick % 6 == 0) else None
            ok, used, err = self._send_once(host, token, transport, telemetry, send_attrs)
            with self._lock:
                if ok:
                    self._connected = True
                    self._transport_active = used
                    self._sent_count += 1
                    self._last_ok_ts = time.time()
                    self._last_error = ""
                    backoff = 0.0
                    attr_tick += 1
                else:
                    self._connected = False
                    self._last_error = err
                    backoff = min(30.0, max(5.0, backoff * 2.0 if backoff else 5.0))

            if ok and used == "https" and (time.time() - self._last_attr_poll) >= 10.0:
                self._last_attr_poll = time.time()
                self._poll_https_shared_attrs(host, token)

            self._wake.wait(timeout=backoff if backoff > 0 else interval)
            self._wake.clear()
