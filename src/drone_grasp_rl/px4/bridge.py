# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lockstep MAVLink link between the simulator and one PX4 SITL process.

Ported from the data collection repo (``isaacsim/scripts/px4_bridge.py``), which follows the Pegasus Simulator PX4
backend (livealive7/PegasusSimulator b1256ca ``logic/backends/px4_mavlink_backend.py``, BSD-3-Clause, Copyright (c)
2023 Marcelo Jacinto).

The simulator is the TCP server on ``sim_port + instance`` (4560 + i); PX4's ``simulator_mavlink`` module connects to
it. Every physics step (:meth:`PX4Bridge.step`):

1. after the first motor command, wait for HIL_ACTUATOR_CONTROLS (lockstep: PX4's clock only moves with the sensor
   time stamps the simulator sends, so PX4 runs at the simulator's speed, faster or slower than real time);
2. send a heartbeat (1 Hz wall time), HIL_SENSOR (IMU, magnetometer, barometer; ``fields_updated`` marks the new ones)
   and VISION_POSITION_ESTIMATE (motion capture, with a reset counter that is raised after a teleport);
3. update the virtual sensors with this step's state (sent next step, the Pegasus order).

Motor commands to rotor speeds: when armed (``SAFETY_ARMED`` bit), ``omega_i = (u_i + offset_i) scaling_i +
zero_position_armed_i`` clipped to ``[0, omega_max]``, else 0 (Pegasus ``QuadraticThrustCurve``). Rotor order = PX4
motor order.

Differences from Pegasus: HIL_SENSOR gets the barometer temperature (Pegasus passed the GPS altitude there), and a
silent PX4 raises an error instead of blocking forever.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .launcher import PX4Launcher
from .sensors import SensorSuite

try:
    from pymavlink import mavutil
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pymavlink is missing; install the PX4 extra: uv sync --locked --extra isaacsim --extra px4"
    ) from e

SENSOR_ACCEL, SENSOR_GYRO, SENSOR_MAG, SENSOR_BARO = 0b111, 0b111000, 0b111000000, 0b1101000000000
ARMED_FLAG = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED


class PX4Bridge:
    """Sensor-in, motor-out link to one PX4 instance. Call :meth:`step` once per physics step."""

    def __init__(
        self,
        build: dict,
        airframe: str,
        instance: int,
        run_dir: Path,
        params: dict,
        sensors_cfg: dict,
        dt: float,
        omega_max: float,
        motor_map: dict,
        n_rotors: int,
        seed: int,
        sim_port: int = 4560,
        lockstep_timeout: float = 10.0,
    ):
        self.n = int(n_rotors)
        self.omega_max = float(omega_max)
        self.offset = np.broadcast_to(np.asarray(motor_map["input_offset"], dtype=float), (self.n,))
        self.scaling = np.broadcast_to(np.asarray(motor_map["input_scaling"], dtype=float), (self.n,))
        self.zero_armed = np.broadcast_to(np.asarray(motor_map["zero_position_armed"], dtype=float), (self.n,))
        self.port = int(sim_port) + int(instance)
        self.timeout = float(lockstep_timeout)
        self.run_dir = Path(run_dir)
        self.launcher = PX4Launcher(build, airframe, instance, self.run_dir, params)
        self.sensors = SensorSuite(sensors_cfg, dt, seed)
        self.dt = float(dt)
        self.conn = None
        self.t_us = 0
        self.heartbeat, self.first_actuator = False, False
        self.armed, self.u = False, np.zeros(self.n)
        self.omega = np.zeros(self.n)
        self.pending = None
        self.last = {"imu": None, "baro": None, "mag": None}
        self.last_hb_wall = 0.0
        self.n_actuator = 0
        self.n_extra = 0  # motor commands beyond one per step (drained)
        self.mocap_resets = 0

    @property
    def status(self) -> str:
        if not self.heartbeat:
            return "waiting_heartbeat"
        return "lockstep" if self.first_actuator else "waiting_actuator"

    def start(self):
        self.conn = mavutil.mavlink_connection(f"tcpin:localhost:{self.port}")  # listen first, then start PX4
        self.launcher.launch()

    def stop(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        self.launcher.kill()

    def teleported(self, new_frame: bool = True):
        """The drone was moved by the simulator: drop the IMU history; with ``new_frame`` (the pose PX4 sees jumped)
        also the queued mocap readings, and tell EKF2 the vision frame was reset."""
        if not new_frame:
            self.sensors.imu.v_prev = None
            return
        self.sensors.teleported()
        self.mocap_resets = (self.mocap_resets + 1) % 256
        if self.pending is not None:
            # the pending reading is from before the teleport: sent with the new reset counter it would reset EKF2 to
            # the old pose (HIL_SENSOR still goes out every step, PX4's lockstep needs it)
            self.pending["mocap"] = None

    def _check_alive(self):
        if not self.launcher.alive():
            raise RuntimeError(f"PX4 exited (log: {self.run_dir / 'px4_console.log'})")

    def _handle(self, msg) -> bool:
        if msg.get_type() != "HIL_ACTUATOR_CONTROLS":
            return False
        self.first_actuator = True
        self.n_actuator += 1
        self.armed = bool(msg.mode & ARMED_FLAG)
        self.u = np.asarray(msg.controls[: self.n], dtype=float)
        if self.armed:
            self.omega = np.clip((self.u + self.offset) * self.scaling + self.zero_armed, 0.0, self.omega_max)
        else:
            self.omega = np.zeros(self.n)
        return True

    def _poll(self):
        if not self.first_actuator:
            while (m := self.conn.recv_match(blocking=False)) is not None:
                self._handle(m)
            return
        deadline = time.monotonic() + self.timeout
        while True:
            m = self.conn.recv_match(blocking=True, timeout=0.5)
            if m is not None and self._handle(m):
                break
            self._check_alive()
            if time.monotonic() > deadline:
                raise RuntimeError(f"no PX4 motor command for {self.timeout} s (lockstep lost, port {self.port})")
        # anything already queued is newer: use the latest (a backlog would delay every later motor command)
        while (m := self.conn.recv_match(blocking=False)) is not None:
            if self._handle(m):
                self.n_extra += 1

    def _send_sensors(self):
        d = self.pending
        fields = 0
        for key, bits in (("imu", SENSOR_ACCEL | SENSOR_GYRO), ("mag", SENSOR_MAG), ("baro", SENSOR_BARO)):
            if d[key] is not None:
                fields |= bits
                self.last[key] = d[key]
        imu, mag, baro = self.last["imu"], self.last["mag"], self.last["baro"]
        acc, gyro = (imu["acc"], imu["gyro"]) if imu else (np.zeros(3), np.zeros(3))
        m = mag["mag"] if mag else np.zeros(3)
        b = baro or {"abs_pressure_hpa": 0.0, "pressure_alt": 0.0, "temperature": 0.0}
        self.conn.mav.hil_sensor_send(
            self.t_us,
            *map(float, acc),
            *map(float, gyro),
            *map(float, m),
            float(b["abs_pressure_hpa"]),
            0.0,
            float(b["pressure_alt"]),
            float(b["temperature"]),
            fields,
        )
        mc = d["mocap"]
        if mc is not None:
            cov = [float("nan")] + [0.0] * 20  # unknown: PX4 uses EKF2_EVP_NOISE / EKF2_EVA_NOISE (EKF2_EV_NOISE_MD 1)
            self.conn.mav.vision_position_estimate_send(
                self.t_us, *map(float, mc["pos_ned"]), *map(float, mc["euler"]), cov, self.mocap_resets
            )

    def step(self, p, v, R, w_body) -> np.ndarray:
        """Exchange this step's state with PX4; return the rotor speeds [rad/s] for the next step.

        Args:
            p, v: body position and velocity relative to the PX4 local origin (ENU) [m, m/s].
            R: body (FLU) to world rotation.
            w_body: angular velocity in the body frame (FLU) [rad/s].
        """
        self._check_alive()
        if not self.heartbeat and self.conn.wait_heartbeat(blocking=False) is not None:
            self.heartbeat = True
        if self.heartbeat:
            self._poll()
            now = time.monotonic()
            if now - self.last_hb_wall > 1.0:
                self.conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_GENERIC, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
                )
                self.last_hb_wall = now
            self.t_us += int(round(self.dt * 1e6))
            if self.pending is not None:
                self._send_sensors()
        self.pending = self.sensors.update(p, v, R, w_body)
        return self.omega.copy()
