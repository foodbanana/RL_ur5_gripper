# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offboard link to PX4 (the same MAVLink commands a companion computer sends to a real PX4 drone).

Ported from the data collection repo (``isaacsim/scripts/drone_cmd.py``).

:class:`PX4Commander` connects to PX4's offboard API link (UDP ``14540 + instance``):

- position setpoints (SET_POSITION_TARGET_LOCAL_NED, position + yaw, optionally with velocity and acceleration
  feedforward for a moving target) are sent continuously at ``setpoint_hz``; PX4 leaves offboard mode when they stop
  for 0.5 s;
- :meth:`fly_to` sets the setpoint, then requests offboard mode, then arming, re-requesting every ``retry_sec``
  until PX4 reports them (taking off works the same way, with the setpoint above the drone);
- :meth:`handover` / :meth:`takeback`: hand the drone to a transmitter (PX4 position mode, MANUAL_CONTROL on this
  link) and back to offboard hold (``drone_grasp_rl.px4.rc``);
- :meth:`set_params`: change float parameters at run time (PARAM_SET until PARAM_VALUE confirms).

Coordinates: positions are ENU relative to PX4's local origin (the controller uses each environment's origin), and
PX4 local NED is ``(y, x, -z)``; yaw_ned = pi/2 - yaw_enu. Time: :meth:`tick` gets the simulation time (PX4 runs in
lockstep with it).

:class:`CommandServer` is the UDP port (localhost) on which ``scripts/drone_cmd.py`` sends JSON commands.
"""

from __future__ import annotations

import json
import math
import socket

import numpy as np
from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mav2

M = mavutil.mavlink

MAIN_MODE = {
    1: "MANUAL",
    2: "ALTCTL",
    3: "POSCTL",
    4: "AUTO",
    5: "ACRO",
    6: "OFFBOARD",
    7: "STABILIZED",
    8: "RATTITUDE",
}
AUTO_SUB = {1: "READY", 2: "TAKEOFF", 3: "LOITER", 4: "MISSION", 5: "RTL", 6: "LAND", 8: "FOLLOW", 9: "PRECLAND"}
POS_YAW_MASK = 0b0000_1001_1111_1000  # use position and yaw only
POS_VEL_ACC_YAW_MASK = 0b0000_1000_0000_0000  # position, velocity and acceleration (feedforward) and yaw
KILL_MAGIC = 21196
DISABLE_STREAMS = ("HIGHRES_IMU", "ATTITUDE_QUATERNION", "ODOMETRY")
"""Streams turned off after connecting (not used; less work for the receiver)."""


def mode_name(custom_mode: int) -> str:
    main, sub = (custom_mode >> 16) & 0xFF, (custom_mode >> 24) & 0xFF
    name = MAIN_MODE.get(main, f"main{main}")
    if main == 4:
        name += "." + AUTO_SUB.get(sub, f"sub{sub}")
    return name


def enu_to_ned(p) -> np.ndarray:
    return np.array([p[1], p[0], -p[2]], dtype=float)


class CommandServer:
    """JSON requests over UDP on localhost; :meth:`poll` never blocks."""

    def __init__(self, port: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("127.0.0.1", int(port)))
        except OSError as e:
            raise RuntimeError(f"cannot open the drone command port {port} (another simulator using it?): {e}") from e
        self.sock.setblocking(False)

    def poll(self):
        out = []
        while True:
            try:
                data, addr = self.sock.recvfrom(65536)
            except BlockingIOError:
                return out
            try:
                out.append((json.loads(data.decode()), addr))
            except ValueError:
                self.reply(addr, {"ok": False, "error": "not JSON"})

    def reply(self, addr, obj):
        self.sock.sendto(json.dumps(obj).encode(), addr)

    def close(self):
        self.sock.close()


class PX4Commander:
    def __init__(self, port: int, setpoint_hz: float = 20.0, retry_sec: float = 1.0, target_system: int = 1):
        self.disable_ids = [int(getattr(mav2, f"MAVLINK_MSG_ID_{name}")) for name in DISABLE_STREAMS]
        self._streams_sent = False
        self.conn = mavutil.mavlink_connection(f"udpin:0.0.0.0:{int(port)}")
        self.sp_period, self.retry = 1.0 / float(setpoint_hz), float(retry_sec)
        self.sys = int(target_system)
        self.target, self.yaw = None, 0.0
        self.vel, self.acc = None, None
        self.want_offboard, self.want_armed = False, False
        self.want_manual = False
        self.sticks = None  # (pitch, roll, throttle, yaw) in [-1, 1]; None = MANUAL_CONTROL never sent
        self.armed, self.mode, self.landed = False, None, None
        self.estimate, self.estimate_yaw = None, None
        self.estimate_vel = None
        self.px4_target = None
        self.param_values, self.param_wanted = {}, {}
        self.messages = []  # (t, severity, text) from PX4 STATUSTEXT
        self.t, self._t_sp, self._t_req = 0.0, -1e9, -1e9
        self.connected = False

    def close(self):
        self.conn.close()

    # -- receive --
    def poll(self):
        while (m := self.conn.recv_match(blocking=False)) is not None:
            if m.get_srcSystem() != self.sys:
                continue
            k = m.get_type()
            if k == "HEARTBEAT" and m.get_srcComponent() == 1:
                self.connected = True
                self.armed = bool(m.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                self.mode = mode_name(m.custom_mode)
            elif k == "LOCAL_POSITION_NED":
                self.estimate = np.array([m.y, m.x, -m.z])
                self.estimate_vel = np.array([m.vy, m.vx, -m.vz])
            elif k == "POSITION_TARGET_LOCAL_NED":  # PX4's own position setpoint (NaN on axes it does not hold)
                self.px4_target = np.array([m.y, m.x, -m.z], dtype=float)
            elif k == "ATTITUDE":
                self.estimate_yaw = math.pi / 2 - m.yaw
            elif k == "EXTENDED_SYS_STATE":
                self.landed = {0: "undefined", 1: "on_ground", 2: "in_air", 3: "takeoff", 4: "landing"}.get(
                    m.landed_state
                )
            elif k == "PARAM_VALUE":
                name = m.param_id.decode() if isinstance(m.param_id, bytes) else str(m.param_id)
                self.param_values[name.rstrip("\x00")] = float(m.param_value)
            elif k == "STATUSTEXT":
                self.messages.append((round(self.t, 3), int(m.severity), m.text))
                del self.messages[:-50]

    # -- send --
    def _command(self, cmd, *params):
        p = list(params) + [0.0] * (7 - len(params))
        self.conn.mav.command_long_send(self.sys, 1, cmd, 0, *p)

    def _send_setpoint(self):
        n = enu_to_ned(self.target)
        if self.vel is None:
            mask, v, a = POS_YAW_MASK, np.zeros(3), np.zeros(3)
        else:
            mask, v, a = POS_VEL_ACC_YAW_MASK, enu_to_ned(self.vel), enu_to_ned(self.acc)
        self.conn.mav.set_position_target_local_ned_send(
            int(self.t * 1000), self.sys, 1, M.MAV_FRAME_LOCAL_NED, mask,
            n[0], n[1], n[2], v[0], v[1], v[2], a[0], a[1], a[2], math.pi / 2 - self.yaw, 0,
        )  # fmt: skip

    def _send_manual(self):
        # PX4 MANUAL_CONTROL: x pitch (forward +), y roll (right +), r yaw (right +) in -1000..1000, z throttle 0..1000
        pitch, roll, thr, yaw = self.sticks if self.want_manual else (0.0, 0.0, 0.0, 0.0)
        self.conn.mav.manual_control_send(
            self.sys, round(pitch * 1000), round(roll * 1000), round((thr + 1.0) * 500), round(yaw * 1000), 0
        )

    def _param_ok(self, name) -> bool:
        if name not in self.param_wanted:  # not requested yet
            return False
        got, want = self.param_values.get(name), float(self.param_wanted[name])
        return got is not None and abs(got - want) <= 1e-4 * max(1.0, abs(want))

    def _send_params(self):
        for name, v in self.param_wanted.items():
            if not self._param_ok(name):
                self.conn.mav.param_set_send(self.sys, 1, name.encode(), float(v), M.MAV_PARAM_TYPE_REAL32)

    # -- commands --
    def goto(self, target, yaw=None, vel=None, acc=None):
        """Position setpoint; with ``vel`` and ``acc`` (ENU) also their feedforward (a moving target)."""
        self.target = np.asarray(target, dtype=float)
        self.vel = None if vel is None else np.asarray(vel, dtype=float)
        self.acc = None if vel is None else np.zeros(3) if acc is None else np.asarray(acc, dtype=float)
        if yaw is not None:
            self.yaw = float(yaw)

    def fly_to(self, target, yaw=None):
        """Offboard position setpoint plus arming (also the takeoff); :meth:`tick` re-requests until done."""
        self.goto(target, yaw)
        self.want_offboard, self.want_armed = True, True

    def set_params(self, params: dict):
        for name, v in params.items():
            if not math.isfinite(float(v)):
                raise ValueError(f"PX4 parameter value is not finite: {name}={v}")
            self.param_wanted[str(name)] = float(v)
            self.param_values.pop(str(name), None)
        if self.connected:
            self._send_params()

    def params_confirmed(self, names=None) -> bool:
        return all(self._param_ok(n) for n in (self.param_wanted if names is None else names))

    def set_sticks(self, pitch, roll, throttle, yaw):
        v = (float(pitch), float(roll), float(throttle), float(yaw))
        if not all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in v):
            raise ValueError(f"stick values outside [-1, 1]: {v}")
        self.sticks = v

    def handover(self):
        """Hand the drone to the transmitter: request position mode; setpoints stop once PX4 is in it."""
        if self.sticks is None:
            raise RuntimeError("no stick values (set_sticks first)")
        self.want_manual, self.want_offboard = True, False
        self._t_req = -1e9

    def takeback(self, target, yaw=None):
        """Back from the transmitter: offboard hold at ``target``."""
        self.want_manual = False
        self.goto(target, yaw)
        self.want_offboard = True
        self._t_req = -1e9

    def kill(self):
        """Forced disarm in the air (motors stop at once)."""
        self.want_offboard, self.want_armed, self.want_manual = False, False, False
        self.target = None
        self._command(M.MAV_CMD_COMPONENT_ARM_DISARM, 0, KILL_MAGIC)

    def tick(self, t: float):
        """Call every physics step with the simulation time: receive, send setpoints, re-request mode and arming."""
        self.t = float(t)
        self.poll()
        if self.connected and not self._streams_sent:
            for mid in self.disable_ids:
                self._command(M.MAV_CMD_SET_MESSAGE_INTERVAL, mid, -1)
            self._streams_sent = True
        if self.sticks is not None and self.connected:
            self._send_manual()
        if self.want_manual and self.mode == "POSCTL":
            self.target = None  # handed over: stop the setpoints (sent until then so offboard holds)
        if self.target is not None and self.t - self._t_sp >= self.sp_period:
            self._send_setpoint()
            self._t_sp = self.t
        if self.t - self._t_req >= self.retry:
            self.conn.mav.heartbeat_send(M.MAV_TYPE_GCS, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            if self.connected and self.param_wanted and not self.params_confirmed():
                self._send_params()
            if self.connected and self.want_manual and self.armed and self.mode != "POSCTL":
                self._command(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 3, 0)
            elif self.connected and self.want_offboard and self.target is not None and self.mode != "OFFBOARD":
                self._command(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6, 0)
            elif self.connected and self.want_armed and self.mode == "OFFBOARD" and not self.armed:
                self._command(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            self._t_req = self.t
