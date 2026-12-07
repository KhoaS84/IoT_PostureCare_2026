from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from hardware_alarm import HardwareAlarmManager


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--buzzer-pin", type=int, default=17)
    parser.add_argument("--green-pin", type=int, default=27)
    parser.add_argument("--red-pin", type=int, default=23)
    parser.add_argument("--passive", action="store_true")
    args = parser.parse_args()

    hw = HardwareAlarmManager(
        buzzer_pin=args.buzzer_pin,
        led_green_pin=args.green_pin,
        led_red_pin=args.red_pin,
        passive_buzzer=args.passive,
    )
    if not hw.gpio_available:
        print("GPIO unavailable on this machine.")
        return
    try:
        print(f"1/3 LED Xanh (GPIO {args.green_pin}) ON...")
        hw.set_led("GREEN")
        time.sleep(1.2)

        print(f"2/3 LED Do (GPIO {args.red_pin}) ON...")
        hw.set_led("RED")
        time.sleep(1.2)

        mode = "PASSIVE 2.4kHz" if args.passive else "ACTIVE DC"
        print(f"3/3 Buzzer (GPIO {args.buzzer_pin}, {mode}) BEEP...")
        hw.trigger_alarm(duration_sec=0.5, pulses=2)
        time.sleep(1.2)

        hw.set_led("OFF")
        print("Hardware I/O test completed.")
    finally:
        hw.close()


if __name__ == "__main__":
    main()
