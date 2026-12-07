from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path


def ensure_alarm_wav(wav_path: Path) -> Path:
    if wav_path.exists() and wav_path.stat().st_size > 1000:
        return wav_path
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 22050
    samples = []
    for freq, dur, amp in ((880.0, 0.14, 0.55), (0.0, 0.08, 0.0), (1174.66, 0.18, 0.60)):
        n = int(sr * dur)
        for i in range(n):
            if freq <= 0:
                val = 0
            else:
                env = min(1.0, i / 200.0, (n - i) / 200.0)
                val = int(32767 * amp * env * math.sin(2.0 * math.pi * freq * i / sr))
            samples.append(struct.pack("<h", val))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"".join(samples))
    return wav_path


class HardwareAlarmManager:
    def __init__(
        self,
        buzzer_pin: int = 17,
        led_green_pin: int = 27,
        led_red_pin: int = 23,
        gpio_chip: str = "/dev/gpiochip4",
        wav_path: Path | None = None,
        active_low_buzzer: bool = False,
        passive_buzzer: bool = False,
    ) -> None:
        self.buzzer_pin = buzzer_pin
        self.led_pins = {"GREEN": led_green_pin, "RED": led_red_pin}
        self.gpio_chip = gpio_chip
        self.active_low_buzzer = active_low_buzzer
        self.passive_buzzer = passive_buzzer or (os.environ.get("POSTURE_PASSIVE_BUZZER", "0") == "1")
        self.wav_path = ensure_alarm_wav(wav_path or (Path(__file__).resolve().parent / "assets" / "alert_beep.wav"))

        self._lock = threading.Lock()
        self._gpio_req = None
        self._gpiod = None
        self.gpio_available = False
        self.audio_cmd = shutil.which("aplay") or shutil.which("paplay")
        self.current_led = "OFF"
        self.beep_count = 0
        self.last_beep_epoch = 0.0
        self._init_gpio()

    def _init_gpio(self) -> None:
        try:
            import gpiod

            chip = self.gpio_chip if os.path.exists(self.gpio_chip) else "/dev/gpiochip0"
            if not os.path.exists(chip):
                return
            off_v = gpiod.line.Value.ACTIVE if self.active_low_buzzer else gpiod.line.Value.INACTIVE
            cfg = {
                pin: gpiod.LineSettings(
                    direction=gpiod.line.Direction.OUTPUT,
                    output_value=(off_v if pin == self.buzzer_pin else gpiod.line.Value.INACTIVE),
                )
                for pin in (self.buzzer_pin, *self.led_pins.values())
            }
            self._gpio_req = gpiod.request_lines(chip, consumer="posture-ai-iot", config=cfg)
            self._gpiod = gpiod
            self.gpio_available = True
        except Exception:
            self.gpio_available = False

    def set_led(self, color: str) -> None:
        mapped = "RED" if color == "YELLOW" else color
        if mapped == self.current_led:
            return
        self.current_led = mapped
        if not self.gpio_available or self._gpio_req is None:
            return
        with self._lock:
            try:
                Val = self._gpiod.line.Value
                for cname, pin in self.led_pins.items():
                    self._gpio_req.set_value(pin, Val.ACTIVE if cname == mapped else Val.INACTIVE)
            except Exception:
                pass

    def _pulse_passive(self, duration_sec: float, freq_hz: float = 2400.0) -> None:
        Val = self._gpiod.line.Value
        half_period = 0.5 / freq_hz
        end_t = time.perf_counter() + duration_sec
        high = True
        while time.perf_counter() < end_t:
            with self._lock:
                try:
                    self._gpio_req.set_value(self.buzzer_pin, Val.ACTIVE if high else Val.INACTIVE)
                except Exception:
                    return
            high = not high
            time.sleep(half_period)
        with self._lock:
            try:
                self._gpio_req.set_value(self.buzzer_pin, Val.INACTIVE)
            except Exception:
                pass

    def trigger_alarm(self, duration_sec: float = 0.35, pulses: int = 2) -> None:
        self.beep_count += 1
        self.last_beep_epoch = time.time()

        def _worker() -> None:
            if self.gpio_available and self._gpio_req is not None:
                Val = self._gpiod.line.Value
                on_v = Val.INACTIVE if self.active_low_buzzer else Val.ACTIVE
                off_v = Val.ACTIVE if self.active_low_buzzer else Val.INACTIVE
                pulse_dur = duration_sec / max(pulses, 1)
                for _ in range(pulses):
                    if self.passive_buzzer:
                        self._pulse_passive(pulse_dur)
                    else:
                        with self._lock:
                            try:
                                self._gpio_req.set_value(self.buzzer_pin, on_v)
                            except Exception:
                                pass
                        time.sleep(pulse_dur)
                        with self._lock:
                            try:
                                self._gpio_req.set_value(self.buzzer_pin, off_v)
                            except Exception:
                                pass
                    time.sleep(0.10)

            if self.audio_cmd and self.wav_path.exists():
                try:
                    subprocess.run(
                        [self.audio_cmd, "-q", str(self.wav_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=3,
                        check=False,
                    )
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def read_system_stats(self) -> dict:
        temp_c = 0.0
        try:
            temp_c = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000.0, 1)
        except Exception:
            pass

        mem_pct = 0.0
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                p = line.split()
                if len(p) >= 2:
                    info[p[0].rstrip(":")] = int(p[1])
            if info.get("MemTotal", 0) > 0:
                mem_pct = round((info["MemTotal"] - info.get("MemAvailable", 0)) / info["MemTotal"] * 100.0, 1)
        except Exception:
            pass

        return {
            "temp_c": temp_c,
            "ram_pct": mem_pct,
            "gpio_ready": self.gpio_available,
            "audio_ready": bool(self.audio_cmd),
            "buzzer_pin": self.buzzer_pin,
            "led_state": self.current_led,
            "beep_count": self.beep_count,
        }

    def close(self) -> None:
        if self.gpio_available and self._gpio_req is not None:
            try:
                Val = self._gpiod.line.Value
                off_b = Val.ACTIVE if self.active_low_buzzer else Val.INACTIVE
                self._gpio_req.set_value(self.buzzer_pin, off_b)
                for pin in self.led_pins.values():
                    self._gpio_req.set_value(pin, Val.INACTIVE)
                self._gpio_req.release()
            except Exception:
                pass
