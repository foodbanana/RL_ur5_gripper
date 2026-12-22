# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Virtual sensors sent to PX4 SITL: IMU, barometer, magnetometer and indoor motion capture.

Ported from the data collection repo (``isaacsim/scripts/px4_sensors.py``), which follows the Pegasus Simulator sensors
(livealive7/PegasusSimulator b1256ca ``logic/sensors/{imu,barometer,magnetometer}.py``, BSD-3-Clause, Copyright (c) 2023
Marcelo Jacinto, license in ``assets/data/drones/iris/LICENSE.PegasusSimulator``). The formulas are those of the PX4
sitl_gazebo plugins. Only the fixed version is kept (the data collection repo's ``pegasus_compat: false``): gyro bias
correlation time 1000 s, accelerometer bias added to the measurement, barometer noise N(0, 1 Pa).

Position comes from motion capture only (indoor, no GPS, no optical flow): the true body pose ``latency`` ago plus
noise, as MAVLink VISION_POSITION_ESTIMATE. The real counterpart of this is an external pose source (mocap or a fiducial
tracker) feeding the flight controller, so PX4 never sees the arm.

Input convention (Isaac): ``p, v`` body position and velocity in world ENU, ``R`` body (FLU) to world rotation, ``w``
angular velocity in body FLU. Output convention (PX4): body FRD, world NED. The IMU acceleration is the difference of
the velocities minus gravity, so pushes from the gripper show up as they would on a real IMU.

Differences from Pegasus: random numbers come from a seeded ``np.random.Generator``; sensor periods count whole physics
steps.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from .geo_mag import GRAVITY_VECTOR, get_mag_declination, get_mag_inclination, get_mag_strength, reprojection

DEFAULT_SENSORS = {
    "origin_lat_lon_alt": (38.736832, -9.137977, 90.0),  # world origin (Pegasus default); only sets the magnetic field
    "imu": {
        "update_rate": 250.0,
        "gyroscope": {
            "noise_density": 3.393695767766752e-4,
            "random_walk": 3.878509448876288e-5,
            "bias_correlation_time": 1000.0,
        },
        "accelerometer": {"noise_density": 4.0e-3, "random_walk": 6.0e-3, "bias_correlation_time": 300.0},
    },
    "barometer": {"update_rate": 250.0, "drift_pa_per_sec": 0.0},
    "magnetometer": {
        "update_rate": 250.0,
        "noise_density": 4.0e-4,  # gauss / sqrt(Hz)
        "random_walk": 6.4e-6,  # gauss * sqrt(Hz)
        "bias_correlation_time": 600.0,
    },
    "mocap": {
        "update_rate": 100.0,
        "latency": 0.02,  # s, same as EKF2_EV_DELAY
        "position_noise_std": 0.001,  # m
        "angle_noise_std": 0.005,  # rad
    },
}
"""Sensor settings of the data collection repo (``config/px4_sitl.yaml``, tested there: hover RMS 19.5 mm)."""

MOCAP_EKF2_PARAMS = {
    "EKF2_GPS_CTRL": 0,
    "EKF2_OF_CTRL": 0,
    "EKF2_RNG_CTRL": 0,
    "EKF2_EV_CTRL": 11,  # bits: 1 horizontal position, 2 vertical position, 8 yaw
    "EKF2_HGT_REF": 3,  # height reference = external vision
    "EKF2_EV_NOISE_MD": 1,  # noise from the parameters below (no covariance in the message)
    "EKF2_EVP_NOISE": 0.01,  # m
    "EKF2_EVA_NOISE": 0.05,  # rad
    "EKF2_EV_DELAY": 20,  # ms = mocap latency
    "EKF2_MAG_TYPE": 5,  # no magnetometer fusion (indoor, yaw from vision)
}
"""PX4 EKF2 parameters for position and yaw from motion capture only."""

ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def enu_to_ned(x):
    return np.array([x[1], x[0], -x[2]])


def flu_to_frd(x):
    return np.array([x[0], -x[1], -x[2]])


def _bias_sigma(random_walk, tau, dt):
    """Standard deviation of the discrete bias process [Maybeck 4-114] (same formula as Pegasus and sitl_gazebo)."""
    return math.sqrt(-random_walk * random_walk * tau / 2.0 * (math.exp(-2.0 * dt / tau) - 1.0))


class RateGate:
    """Counts physics steps; True every ``1 / (rate dt)`` steps, and on the first call."""

    def __init__(self, rate, dt):
        self.n = max(1, int(round(1.0 / (rate * dt))))
        self.period = self.n * dt
        self.k = 0

    def __call__(self):
        due = self.k % self.n == 0
        self.k += 1
        return due


class IMU:
    def __init__(self, c, dt, rng):
        g, a = c["gyroscope"], c["accelerometer"]
        self.g_nd, self.g_rw, self.g_tau = g["noise_density"], g["random_walk"], g["bias_correlation_time"]
        self.a_nd, self.a_rw, self.a_tau = a["noise_density"], a["random_walk"], a["bias_correlation_time"]
        self.gate = RateGate(c["update_rate"], dt)
        self.rng = rng
        self.g_bias, self.a_bias = np.zeros(3), np.zeros(3)
        self.v_prev = None

    def update(self, p, v, R, w):
        if not self.gate():
            return None
        dt, rng = self.gate.period, self.rng
        self.g_bias = math.exp(-dt / self.g_tau) * self.g_bias + _bias_sigma(
            self.g_rw, self.g_tau, dt
        ) * rng.standard_normal(3)
        gyro = w + self.g_nd / math.sqrt(dt) * rng.standard_normal(3) + self.g_bias
        v_prev = v if self.v_prev is None else self.v_prev  # no fake acceleration on the first sample
        acc = R.T @ ((v - v_prev) / dt - GRAVITY_VECTOR)
        self.v_prev = v.copy()
        self.a_bias = math.exp(-dt / self.a_tau) * self.a_bias + _bias_sigma(
            self.a_rw, self.a_tau, dt
        ) * rng.standard_normal(3)
        acc = acc + self.a_nd / math.sqrt(dt) * rng.standard_normal(3) + self.a_bias
        return {"gyro": flu_to_frd(gyro), "acc": flu_to_frd(acc)}


class Barometer:
    T_MSL, P_MSL, LAPSE, RHO_MSL, ABS_ZERO = 288.15, 101325.0, 0.0065, 1.225, -273.15

    def __init__(self, c, dt, rng, origin_alt):
        self.gate = RateGate(c["update_rate"], dt)
        self.drift_rate = c["drift_pa_per_sec"]
        self.rng, self.origin_alt = rng, origin_alt
        self.drift = 0.0

    def update(self, p):
        if not self.gate():
            return None
        alt = self.origin_alt + p[2]
        T = self.T_MSL - self.LAPSE * alt
        pressure = self.P_MSL / (self.T_MSL / T) ** 5.2561
        n = float(self.rng.standard_normal())
        self.drift += self.drift_rate * self.gate.period
        rho = self.RHO_MSL / (self.T_MSL / T) ** 4.256
        p_alt = alt - (n + self.drift) / (np.linalg.norm(GRAVITY_VECTOR) * rho)
        return {
            "abs_pressure_hpa": (pressure + n + self.drift) * 0.01,
            "pressure_alt": p_alt,
            "temperature": T + self.ABS_ZERO,
        }


@functools.lru_cache(maxsize=4096)
def _mag_field_enu(lat, lon):
    """Earth magnetic field (ENU, gauss), cached on a 1e-5 deg (about 1 m) grid: the table lookup is slow in Python."""
    dec, inc = math.radians(get_mag_declination(lat, lon)), math.radians(get_mag_inclination(lat, lon))
    h = 0.01 * get_mag_strength(lat, lon) * math.cos(inc)
    field = enu_to_ned(np.array([h * math.cos(dec), h * math.sin(dec), math.tan(inc) * h]))  # NED <-> ENU is symmetric
    field.setflags(write=False)
    return field


class Magnetometer:
    def __init__(self, c, dt, rng, origin):
        self.nd, self.rw, self.tau = c["noise_density"], c["random_walk"], c["bias_correlation_time"]
        self.gate = RateGate(c["update_rate"], dt)
        self.rng, self.origin = rng, origin
        self.bias = np.zeros(3)

    def update(self, p, R):
        if not self.gate():
            return None
        dt = self.gate.period
        lat, lon = reprojection(p, math.radians(self.origin[0]), math.radians(self.origin[1]))
        body = flu_to_frd(R.T @ _mag_field_enu(round(math.degrees(lat), 5), round(math.degrees(lon), 5)))
        self.bias = math.exp(-dt / self.tau) * self.bias + _bias_sigma(
            self.rw, self.tau, dt
        ) * self.rng.standard_normal(3)
        return {"mag": body + self.nd / math.sqrt(dt) * self.rng.standard_normal(3) + self.bias}


class MotionCapture:
    """Every period: the true pose ``latency`` ago (rounded to physics steps) plus noise, in PX4's local NED frame."""

    def __init__(self, c, dt, rng):
        self.gate = RateGate(c["update_rate"], dt)
        self.lag = int(round(float(c["latency"]) / dt))
        self.p_std, self.a_std = float(c["position_noise_std"]), float(c["angle_noise_std"])
        self.rng, self.hist = rng, []

    def clear(self):
        self.hist = []

    def update(self, p, R):
        self.hist.append((p.copy(), R.copy()))
        if len(self.hist) > self.lag + 1:
            self.hist.pop(0)
        if not self.gate():
            return None
        p0, R0 = self.hist[0]
        Rn = ENU_TO_NED @ R0 @ np.diag([1.0, -1.0, -1.0])  # body FRD -> NED
        euler = np.array(
            [
                math.atan2(Rn[2, 1], Rn[2, 2]),
                -math.asin(max(-1.0, min(1.0, Rn[2, 0]))),
                math.atan2(Rn[1, 0], Rn[0, 0]),
            ]
        )
        return {
            "pos_ned": ENU_TO_NED @ p0 + self.p_std * self.rng.standard_normal(3),
            "euler": euler + self.a_std * self.rng.standard_normal(3),
        }


class SensorSuite:
    """All sensors of one drone. ``update`` runs every physics step and returns the readings due this step.

    Positions passed in are relative to the PX4 local origin (ENU), not to the world.
    """

    def __init__(self, c: dict, dt: float, seed: int):
        rng = np.random.default_rng(seed)
        origin = tuple(float(x) for x in c["origin_lat_lon_alt"])
        self.imu = IMU(c["imu"], dt, rng)
        self.baro = Barometer(c["barometer"], dt, rng, origin[2])
        self.mag = Magnetometer(c["magnetometer"], dt, rng, origin)
        self.mocap = MotionCapture(c["mocap"], dt, rng)

    def teleported(self):
        """Forget history after a teleport (else one step of huge fake velocity and acceleration reaches PX4)."""
        self.imu.v_prev = None
        self.mocap.clear()

    def update(self, p, v, R, w):
        return {
            "imu": self.imu.update(p, v, R, w),
            "baro": self.baro.update(p),
            "mag": self.mag.update(p, R),
            "mocap": self.mocap.update(p, R),
        }
