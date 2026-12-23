# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Radiolink transmitter input for flying a simulated PX4 drone by hand (optional evaluation mode).

Ported from the data collection repo (``isaacsim/scripts/rc_input.py``, ``drone_rc.py``; ``docs/drone_teleop.md``
there has the input probe that measured :data:`DEFAULT_RC`).

Radiolink transmitter -> receiver -> Raspberry Pi Pico (MicroPython) -> USB serial, one line per frame (142.9 Hz)::

    RC, 0, 0, 1006, 1002, 995, 996, 200, 200, 200, 1800

Header ``RC`` plus 10 integers: values 1 and 2 are signal-lost flags, 3-6 the four stick axes.

:class:`DroneRc` hands one drone to the transmitter once PX4 flies it in offboard hold and all four sticks are near
center (so it does not jump), and takes it back to offboard hold when the signal is lost or the input is invalid.
Only the standard library is used for the serial port (``termios``). The port needs the ``dialout`` group
(``sudo usermod -aG dialout $USER``, then log in again); this is a machine setting, done by the user.

Port ``"script"`` replaces the transmitter with :class:`ScriptedRcInput` (sticks set by a test script).

Show the raw values (which number moves with which stick or switch)::

    python -m drone_grasp_rl.px4.rc --watch [--port /dev/serial/by-id/...]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

HEADER = "RC"
N_VALUES = 10
AXES = ("pitch", "roll", "throttle", "yaw")  # PX4Commander.set_sticks order

DEFAULT_RC = {
    # The by-id name does not change with plug order. Another Pico: ls /dev/serial/by-id/ and pass --rc_port.
    "port": "/dev/serial/by-id/usb-MicroPython_Board_in_FS_mode_e6647c15678f4f38-if00",
    "baudrate": 115200,
    "stale_sec": 0.2,  # wall time without a line -> no input (normal gap 7 ms)
    "lost_flags": [1, 2],
    "axes": {
        "roll": {"index": 3, "min": 200, "center": 1003, "max": 1800, "sign": 1},
        "pitch": {"index": 4, "min": 204, "center": 999, "max": 1800, "sign": -1},  # right stick up -> smaller value
        "throttle": {"index": 5, "min": 217, "center": 993, "max": 1800, "sign": 1},
        "yaw": {"index": 6, "min": 200, "center": 994, "max": 1800, "sign": 1},
    },
    "range_margin": 60,  # beyond the measured min/max by more than this: invalid input (handled like signal loss)
    "deadzone": 0.02,
    "handover_center": 0.1,  # all four axes within this to hand over
    "px4_params": {"MAN_ARM_GESTURE": 0},  # at PX4 start: no arming by stick gesture
    "handover_params": {  # set at run time just before handing over (at start they slowed the takeoff)
        "MPC_VEL_MANUAL": 0.5,  # m/s horizontal at full stick (PX4 default 10; the work area is about 1 m)
        # m/s^2 at full stick (PX4 default 3: it tilted 19 deg to reach the 0.5 m/s in 0.17 s; now about 6 deg)
        "MPC_ACC_HOR": 1.0,
        "MPC_JERK_MAX": 4.0,  # m/s^3 (default 8): the stick reversal and the brake stepped the acceleration in 0.2 s
        "MPC_MAN_Y_MAX": 60.0,  # deg/s yaw at full stick
        "MPC_Z_VEL_MAX_UP": 0.5,  # m/s (also limits offboard)
        "MPC_Z_VEL_MAX_DN": 0.5,
    },
}
"""Settings of the user's transmitter, measured in the data collection repo (``config/rc_input.yaml``)."""


def parse_line(line: str) -> list[int]:
    parts = line.strip().split(",")
    if parts[0] != HEADER:
        raise ValueError(f"header is not {HEADER!r}: {line!r}")
    if len(parts) != 1 + N_VALUES:
        raise ValueError(f"not {N_VALUES} values ({len(parts) - 1}): {line!r}")
    try:
        return [int(p) for p in parts[1:]]
    except ValueError:
        raise ValueError(f"non-integer value: {line!r}") from None


class RcReader:
    """Reads the serial port in a thread; keeps the latest ``(monotonic time, values)``."""

    def __init__(self, port: str, baudrate: int = 115200):
        import termios
        import tty

        try:
            self.fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        except PermissionError as e:
            raise PermissionError(f"{port}: no permission (add the user to the dialout group and log in again)") from e
        try:
            tty.setraw(self.fd)
            attr = termios.tcgetattr(self.fd)
            speed = getattr(termios, f"B{int(baudrate)}")
            attr[4] = attr[5] = speed
            attr[2] |= termios.CLOCAL | termios.CREAD
            termios.tcsetattr(self.fd, termios.TCSANOW, attr)
            termios.tcflush(self.fd, termios.TCIFLUSH)
        except Exception:
            os.close(self.fd)
            raise
        self.latest, self.n_bad, self.error = None, 0, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        import select

        buf, first = b"", True
        try:
            while not self._stop.is_set():
                if not select.select([self.fd], [], [], 0.2)[0]:
                    continue
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    raise OSError("serial device closed (unplugged?)")
                t = time.monotonic()
                *raws, buf = (buf + chunk).split(b"\n")
                for raw in raws:
                    if first:  # the first line after the flush may be partial
                        first = False
                        continue
                    line = raw.decode("ascii", errors="replace").strip()
                    if line:
                        try:
                            self.latest = (t, parse_line(line))
                        except ValueError:
                            self.n_bad += 1
        except Exception as e:  # noqa: BLE001
            self.error = e

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        os.close(self.fd)


class RcInput:
    """Serial reader plus mapping to sticks ``(pitch, roll, throttle, yaw)`` in [-1, 1]."""

    def __init__(self, cfg: dict, port: str | None = None):
        self.cfg = cfg
        self.reader = RcReader(port or cfg["port"], cfg["baudrate"])

    def sticks(self, values):
        c = self.cfg
        if any(values[i - 1] != 0 for i in c["lost_flags"]):
            return None, f"transmitter signal lost (flags {[values[i - 1] for i in c['lost_flags']]})"
        out = []
        for name in AXES:
            ax = c["axes"][name]
            v = values[ax["index"] - 1]
            if not (ax["min"] - c["range_margin"] <= v <= ax["max"] + c["range_margin"]):
                return None, f"{name} value {v} outside {ax['min']}..{ax['max']}"
            span = (ax["max"] - ax["center"]) if v >= ax["center"] else (ax["center"] - ax["min"])
            x = max(-1.0, min(1.0, (v - ax["center"]) / span)) * ax["sign"]
            out.append(0.0 if abs(x) < c["deadzone"] else x)
        return tuple(out), None

    def centered(self, sticks) -> bool:
        return all(abs(x) <= self.cfg["handover_center"] for x in sticks)

    def poll(self):
        if self.reader.error is not None:
            raise RuntimeError(f"serial read error: {self.reader.error!r}") from self.reader.error
        last = self.reader.latest
        if last is None:
            return None, "no line received"
        age = time.monotonic() - last[0]
        if age > self.cfg["stale_sec"]:
            return None, f"no line for {age:.2f} s (Pico / USB)"
        return self.sticks(last[1])

    def close(self):
        self.reader.close()


class ScriptedRcInput(RcInput):
    """Stand-in for the transmitter in tests: :meth:`set` sticks ``(pitch, roll, throttle, yaw)``, or None for a
    lost signal."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.value, self.why = (0.0, 0.0, 0.0, 0.0), None

    def set(self, sticks, why: str = "scripted signal loss"):
        self.value = None if sticks is None else tuple(float(x) for x in sticks)
        self.why = None if sticks is not None else why

    def poll(self):
        return self.value, self.why

    def close(self):
        pass


class DroneRc:
    """Hands one PX4 drone to the transmitter and back. Call :meth:`update` every control step."""

    NOTICE_SEC = 5.0

    def __init__(self, cfg: dict, port: str | None = None):
        self.cfg = cfg
        self.rc = ScriptedRcInput(cfg) if port == "script" else RcInput(cfg, port)
        self.sticks, self.why = None, "no line received"
        self.n_handover, self.n_takeback = 0, 0
        self._notice = (None, -1e9)

    def _say(self, t, msg, repeat=True):
        last, t0 = self._notice
        if msg != last or (repeat and t - t0 >= self.NOTICE_SEC):
            print(f"[drone_rc] t {t:7.1f} s  {msg}", flush=True)
            self._notice = (msg, t)

    def update(self, cmd, ready: bool, hold_target, t: float):
        """``cmd``: the drone's :class:`PX4Commander`; ``ready``: it flies in offboard hold (takeoff done, not killed);
        ``hold_target``: where to hold when taking back."""
        self.sticks, self.why = self.rc.poll()
        if cmd.want_manual:
            if self.sticks is None:
                cmd.takeback(hold_target)
                self.n_takeback += 1
                self._say(t, f"no transmitter input ({self.why}): back to offboard hold")
            else:
                cmd.set_sticks(*self.sticks)
            return
        if not (ready and cmd.connected and cmd.armed):
            return
        if self.sticks is None:
            self._say(t, f"no transmitter input ({self.why}): not handing over (the drone holds on its own)")
            return
        if cmd.sticks is None:
            cmd.set_sticks(0.0, 0.0, 0.0, 0.0)  # PX4 must see manual input before position mode
        if cmd.mode != "OFFBOARD":
            return
        if not self.rc.centered(self.sticks):
            names = [n for n, x in zip(AXES, self.sticks, strict=True) if abs(x) > self.cfg["handover_center"]]
            self._say(t, f"sticks not centered ({', '.join(names)}): center them to take over")
            return
        hp = self.cfg["handover_params"] or {}
        if not cmd.params_confirmed(hp):
            if any(cmd.param_wanted.get(k) != float(v) for k, v in hp.items()):
                cmd.set_params(hp)
            self._say(t, "setting the transmitter PX4 parameters (hand over once confirmed)")
            return
        cmd.set_sticks(*self.sticks)
        cmd.handover()
        self.n_handover += 1
        self._say(t, "handed over to the transmitter (PX4 position mode)", repeat=False)

    def taken_back_by_reset(self, cmd, hold_target):
        """The environment reset teleported the drone: hold there in offboard, hand over again when centered."""
        if cmd.want_manual:
            cmd.takeback(hold_target)

    def close(self):
        self.rc.close()


def watch(port: str, baudrate: int = 115200):
    """Print the latest values until Ctrl+C (to see which value number belongs to which stick or switch)."""
    reader = RcReader(port, baudrate)
    print("value no.  " + " ".join(f"{i + 1:5d}" for i in range(N_VALUES)) + "    (Ctrl+C to stop)")
    try:
        while True:
            if reader.error is not None:
                raise RuntimeError(f"serial read error: {reader.error!r}")
            if reader.latest is not None:
                vals = " ".join(f"{x:5d}" for x in reader.latest[1])
                age = time.monotonic() - reader.latest[0]
                print(f"\r           {vals}   age {age:4.2f} s, bad lines {reader.n_bad}", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        reader.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Radiolink transmitter input through the Pico (serial).")
    ap.add_argument("--port", default=DEFAULT_RC["port"], help="Serial device (/dev/serial/by-id/... is stable).")
    ap.add_argument("--watch", action="store_true", help="Print the raw values.")
    a = ap.parse_args()
    if not a.watch:
        ap.print_help()
        return 1
    watch(a.port, DEFAULT_RC["baudrate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
