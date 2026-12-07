"""4-Stage Ergonomic Temporal Hysteresis State Machine for Sitting Posture Alerts.

Prevents false alarms (transient reaching, picking up items, turning head) and
alarm flutter at angle boundaries using dual-threshold hysteresis + cooldown.
Supports 2 built-in profiles:
  - DEMO_MODE: Fast response (Grace 3s -> Warning 5s -> Alarm 10s, Cooldown 10s)
  - WORK_MODE: Ergonomic daily study/office use (Grace 5s -> Warning 15s -> Alarm 30s, Cooldown 45s)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import time


@dataclass
class AlertConfig:
    mode: str = "DEMO"                  # "DEMO" or "WORK"
    smooth_window: int = 5              # Majority/EMA smoothing frames
    enter_bad_prob: float = 0.70        # Enter BAD when P(bad) >= 0.70
    exit_bad_prob: float = 0.35         # Exit BAD when P(bad) <= 0.35 (P(good) >= 0.65)
    grace_sec: float = 3.0              # Ignore transient movements < 3s
    warning_sec: float = 5.0            # Soft visual / Yellow LED cue
    alarm_sec: float = 10.0             # Trigger Speaker / Buzzer + Red LED
    reset_good_sec: float = 2.0         # Continuous GOOD required to clear alarm
    cooldown_sec: float = 10.0          # Repeat reminder interval if still bad
    away_timeout_sec: float = 3.0       # Pause timers if user leaves desk
    sedentary_break_sec: float = 2700.0 # 45 min continuous sitting reminder

    @classmethod
    def demo_preset(cls) -> "AlertConfig":
        return cls(
            mode="DEMO",
            smooth_window=5,
            grace_sec=3.0,
            warning_sec=5.0,
            alarm_sec=10.0,
            reset_good_sec=2.0,
            cooldown_sec=10.0,
            sedentary_break_sec=300.0,
        )

    @classmethod
    def work_preset(cls) -> "AlertConfig":
        return cls(
            mode="WORK",
            smooth_window=10,
            grace_sec=5.0,
            warning_sec=15.0,
            alarm_sec=30.0,
            reset_good_sec=3.0,
            cooldown_sec=45.0,
            sedentary_break_sec=2700.0,
        )


class PostureAlertFSM:
    """Deterministic temporal state machine driving Speaker/Buzzer + LED + Dashboard."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.cfg = config or AlertConfig.demo_preset()
        self.prob_hist: deque[float] = deque(maxlen=self.cfg.smooth_window)
        self.state: str = "AWAY"        # AWAY, GOOD, GRACE, WARNING, ALARM
        self.in_bad_zone: bool = False
        self.bad_start_ts: float | None = None
        self.good_recovery_ts: float | None = None
        self.last_person_ts: float | None = None
        self.last_beep_ts: float = 0.0
        self.session_sit_sec: float = 0.0
        self.last_tick_ts: float | None = None
        self.snooze_until_ts: float = 0.0
        self.total_alarms_triggered: int = 0

    def set_config(self, cfg: AlertConfig) -> None:
        self.cfg = cfg
        self.prob_hist = deque(self.prob_hist, maxlen=cfg.smooth_window)

    def snooze(self, minutes: float = 5.0, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        self.snooze_until_ts = t + minutes * 60.0

    def update(
        self,
        person_detected: bool,
        p_bad: float,
        predicted_label: str = "TUP",
        now: float | None = None,
    ) -> dict:
        """Advance state machine by one inference tick and return actuator commands."""
        t = time.monotonic() if now is None else now
        dt = 0.0 if self.last_tick_ts is None else max(0.0, t - self.last_tick_ts)
        self.last_tick_ts = t

        trigger_beep = False
        sedentary_reminder = False

        if not person_detected:
            if self.last_person_ts is None or (t - self.last_person_ts) >= self.cfg.away_timeout_sec:
                self.state = "AWAY"
                self.in_bad_zone = False
                self.bad_start_ts = None
                self.good_recovery_ts = None
                self.prob_hist.clear()
                self.session_sit_sec = 0.0
            return self._snapshot(t, predicted_label, 0.0, False, False)

        self.last_person_ts = t
        self.session_sit_sec += dt
        if self.session_sit_sec >= self.cfg.sedentary_break_sec:
            sedentary_reminder = True

        self.prob_hist.append(float(p_bad))
        smooth_p_bad = sum(self.prob_hist) / len(self.prob_hist)

        # Dual-threshold hysteresis on posture probability
        if not self.in_bad_zone:
            if smooth_p_bad >= self.cfg.enter_bad_prob:
                self.in_bad_zone = True
                self.bad_start_ts = t
                self.good_recovery_ts = None
        else:
            if smooth_p_bad <= self.cfg.exit_bad_prob:
                if self.good_recovery_ts is None:
                    self.good_recovery_ts = t
                elif (t - self.good_recovery_ts) >= self.cfg.reset_good_sec:
                    # Confirmed sustained good posture -> reset alarm
                    self.in_bad_zone = False
                    self.bad_start_ts = None
                    self.good_recovery_ts = None
            else:
                self.good_recovery_ts = None

        bad_elapsed = 0.0 if self.bad_start_ts is None else (t - self.bad_start_ts)

        if not self.in_bad_zone:
            self.state = "GOOD"
        elif bad_elapsed < self.cfg.grace_sec:
            self.state = "GRACE"
        elif bad_elapsed < self.cfg.alarm_sec:
            self.state = "WARNING" if bad_elapsed >= self.cfg.warning_sec else "GRACE"
        else:
            self.state = "ALARM"
            if t >= self.snooze_until_ts and (t - self.last_beep_ts) >= self.cfg.cooldown_sec:
                trigger_beep = True
                self.last_beep_ts = t
                self.total_alarms_triggered += 1

        return self._snapshot(t, predicted_label, smooth_p_bad, trigger_beep, sedentary_reminder)

    def _snapshot(
        self,
        t: float,
        label: str,
        smooth_p_bad: float,
        trigger_beep: bool,
        sedentary_reminder: bool,
    ) -> dict:
        bad_elapsed = 0.0 if self.bad_start_ts is None else round(t - self.bad_start_ts, 2)
        led_color = {
            "AWAY": "OFF",
            "GOOD": "GREEN",
            "GRACE": "GREEN",
            "WARNING": "YELLOW",
            "ALARM": "RED",
        }[self.state]
        return {
            "state": self.state,
            "led_color": led_color,
            "trigger_beep": trigger_beep,
            "sedentary_reminder": sedentary_reminder,
            "snoozed": t < self.snooze_until_ts,
            "predicted_label": label if self.state != "AWAY" else "AWAY",
            "smooth_p_bad": round(smooth_p_bad, 3),
            "bad_elapsed_sec": bad_elapsed,
            "alarm_threshold_sec": self.cfg.alarm_sec,
            "session_sit_min": round(self.session_sit_sec / 60.0, 1),
            "total_alarms": self.total_alarms_triggered,
            "mode": self.cfg.mode,
        }

    def export_config(self) -> dict:
        return asdict(self.cfg)
