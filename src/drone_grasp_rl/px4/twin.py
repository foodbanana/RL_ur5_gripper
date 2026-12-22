# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A stand-in quadrotor that PX4 flies while the simulated drone cannot be flown by it.

After the judge's motor stop the simulated drone falls or hangs in the gripper, and a reset teleports it (new pose, no
velocity, level). PX4's EKF2 cannot follow such jumps: an attitude or velocity step makes it reject the vision data
and drift away. So PX4 flies this twin instead, which starts from the state PX4 last saw and moves only by PX4's motor
commands, and the simulated drone takes over again once the twin hovers steadily (``DronePX4Controller``).

Rigid body with the drone's mass, inertia, rotor layout, motor lag and body-frame linear drag. The dynamics are about
the center of mass of all drone links (as PhysX moves the articulation); the state handed in and out is that of the
body link origin, like the poses PX4's sensors are built from.
"""

from __future__ import annotations

import math

import numpy as np


def _expm_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + math.sin(th) / th * K + (1.0 - math.cos(th)) / th**2 * K @ K


class RigidTwin:
    def __init__(
        self,
        mass: float,
        inertia: np.ndarray,
        rotor_b: np.ndarray,
        com_b: np.ndarray,
        directions: np.ndarray,
        rotor_constant: float,
        rolling_moment_coefficient: float,
        drag: np.ndarray,
        tau_up: float,
        tau_down: float,
        gravity: float = 9.81,
    ):
        self.m, self.I = float(mass), np.asarray(inertia, dtype=float)
        self.I_inv = np.linalg.inv(self.I)
        self.m0, self.I0 = self.m, self.I.copy()
        self.c_b = np.asarray(com_b, dtype=float)  # center of mass in the body link frame
        self.r = np.asarray(rotor_b, dtype=float) - self.c_b  # (R, 3) rotor positions about the center of mass
        self.dir = np.asarray(directions, dtype=float)
        self.k, self.c = float(rotor_constant), float(rolling_moment_coefficient)
        self.drag = np.asarray(drag, dtype=float)
        self.tau_up, self.tau_down, self.g = tau_up, tau_down, float(gravity)
        self.pc = self.vc = self.w = None  # center of mass position, velocity (world)
        self.R = None
        self.omega = np.zeros(len(self.r))

    def set_mass(self, mass: float):
        """Mass of this environment's drone (mass randomization); the inertia scales with it."""
        self.m = float(mass)
        self.I = self.I0 * (self.m / self.m0)
        self.I_inv = np.linalg.inv(self.I)

    def start(self, p, v, R, w, omega):
        """Take over the state: body link origin position and velocity (world), rotation body->world, body rates,
        rotor speeds."""
        self.R, self.w = np.array(R, dtype=float), np.array(w, dtype=float)
        self.pc = np.asarray(p, dtype=float) + self.R @ self.c_b
        self.vc = np.asarray(v, dtype=float) + self.R @ np.cross(self.w, self.c_b)
        self.omega = np.array(omega, dtype=float)

    @property
    def p(self) -> np.ndarray:
        """Body link origin position (world)."""
        return self.pc - self.R @ self.c_b

    @property
    def v(self) -> np.ndarray:
        """Body link origin velocity (world)."""
        return self.vc - self.R @ np.cross(self.w, self.c_b)

    def step(self, omega_cmd: np.ndarray, dt: float):
        tau = np.where(omega_cmd > self.omega, self.tau_up, self.tau_down)
        self.omega = self.omega + (omega_cmd - self.omega) * (1.0 - np.exp(-dt / tau))
        f = self.k * self.omega**2
        torque = np.cross(self.r, np.outer(f, [0.0, 0.0, 1.0])).sum(axis=0)
        torque[2] += (self.c * self.omega**2 * self.dir).sum()
        force_w = self.R @ (np.array([0.0, 0.0, f.sum()]) - self.drag * (self.R.T @ self.vc))
        self.vc = self.vc + (force_w / self.m - np.array([0.0, 0.0, self.g])) * dt
        self.pc = self.pc + self.vc * dt
        self.w = self.w + self.I_inv @ (torque - np.cross(self.w, self.I @ self.w)) * dt
        self.R = self.R @ _expm_so3(self.w * dt)

    def steady(self, hold: np.ndarray, pos_tol: float, vel_tol: float, tilt_tol: float, rate_tol: float) -> bool:
        """Hovering at ``hold``: within the position [m], speed [m/s], tilt [rad] and body rate [rad/s] tolerances."""
        tilt = math.acos(max(-1.0, min(1.0, float(self.R[2, 2]))))
        return (
            float(np.linalg.norm(self.p - hold)) < pos_tol
            and float(np.linalg.norm(self.v)) < vel_tol
            and tilt < tilt_tol
            and float(np.linalg.norm(self.w)) < rate_tol
        )

    @property
    def yaw(self) -> float:
        return math.atan2(self.R[1, 0], self.R[0, 0])
