# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base IMU of v2: fixed on the Stewart top plate near the arm base, at an offset defined from the arm base.

Pipeline, every physics step: :class:`PoseDerivedImu` (clean reading from the top plate pose) -> :class:`BaseImuSampler`
(100 Hz latch + :class:`GzImuNoise` + :class:`AhrsAttitudeNoise`). The clean reading is what a real IMU at that point
measures: angular velocity and proper acceleration (+9.81 m/s^2 up at rest), including the centripetal and tangential
terms of the offset, plus the attitude an AHRS (IMU with its own orientation filter) reports.

Attitude (policy input in v2): quaternion x, y, z, w of the sensor axes (= arm base axes) in the world frame, z up.
Roll and pitch are referenced to gravity, so they mean the same in Isaac, Gazebo and on a real AHRS. Yaw is not:
Isaac's world x, Gazebo's ENU east and a real AHRS's magnetic north (unreliable on a steel deck) or its start
heading differ, and a boat's heading changes on its own. Feed the policy the yaw-free part
(:func:`gravity_in_sensor` or roll and pitch from :func:`quat_to_rpy`); the yaw is kept for logs and tools.

Why not Isaac Lab's :class:`~isaaclab.sensors.ImuCfg` (kept as :func:`base_imu_cfg` for comparison): it reads the
solver's body velocities and accelerations, and with the stiff platform drives those do not always match the motion
(``scripts/check_stewart_v2.py``, pure rotation, IMU 0.15 m off the axis, lever-arm accel 0.32 m/s^2 rms):

- PhysX: matches (accel error 0.014-0.05 m/s^2) only with velocity feedforward; with position targets alone the
  reported velocities of the ``sim`` joints are 25 % below the motion, so the gyro reads 25 % low
- Newton (MJWarp ``implicitfast``): accelerometer error 3-20 m/s^2 (the reported angular acceleration is far too
  large) and gyro 10 % low, also with feedforward

The pose is what both engines get right, so :class:`PoseDerivedImu` differentiates it: the same result on both backends,
at the cost of one physics step of delay (8.3 ms, a real IMU's filters add a few ms too).

All values are provisional until the IMU model is chosen. They come from ``data_collection_ur5_gripper`` (2026-11-04,
matched to the Gazebo VRX WAM-V IMU for sim2sim): ``config/scene_stewart.yaml`` ``imu.offset_robot_base`` and
``config/ros2_iface.yaml`` ``base.imu_hz`` / ``base.imu_noise_models.gazebo``.
"""

import math

import torch

from isaaclab.sensors import ImuCfg
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

IMU_OFFSET_ARM_BASE = (-0.15, 0.0, 0.0)
"""IMU position in the arm base frame [m] (provisional). The arm base sits on the top plate origin with no yaw
(``assets/stewart_v2.py``), so this is also the offset in the top plate frame. Axes aligned with the arm base."""

IMU_RATE_HZ = 100.0
"""Mean sample rate [Hz] (provisional). Not a divisor of the 120 Hz physics: the sensor samples on the first physics
step after each 10 ms, so intervals mix 8.33 and 16.67 ms, as in the old repository."""

IMU_NOISE_MODELS = {
    "none": None,
    # Gazebo VRX WAM-V IMU (vrx_urdf/wamv_gazebo/urdf/components/wamv_imu.xacro), per axis, gz-sensors units
    "gazebo": {
        "gyro": {
            "mean": 0.0,
            "stddev": 0.009,
            "bias_mean": 0.00075,
            "bias_stddev": 0.005,
            "dynamic_bias_stddev": 0.00002,
            "dynamic_bias_correlation_time": 400.0,
            "precision": 0.00025,
        },
        "accel": {
            "mean": 0.0,
            "stddev": 0.021,
            "bias_mean": 0.05,
            "bias_stddev": 0.0075,
            "dynamic_bias_stddev": 0.000375,
            "dynamic_bias_correlation_time": 175.0,
            "precision": 0.005,
        },
    },
}
"""Noise models for :class:`GzImuNoise`: gyro [rad/s], accel [m/s^2], correlation times [s]."""

IMU_NOISE_DEFAULT = "gazebo"

ATTITUDE_NOISE_MODELS = {
    "none": None,
    # provisional, a typical MEMS AHRS class (datasheets: roll / pitch about 0.2-0.5 deg, heading 1-2 deg RMS in
    # motion); replace with the chosen unit's values. Per angle: turn-on bias N(0, bias_stddev), slow error = first-
    # order Gauss-Markov with stationary std drift_stddev and drift_correlation_time, white noise stddev. Total RMS:
    # roll / pitch 0.29 deg, yaw 1.42 deg.
    "ahrs": {
        "tilt": {
            "stddev": math.radians(0.05),
            "bias_stddev": math.radians(0.2),
            "drift_stddev": math.radians(0.2),
            "drift_correlation_time": 100.0,
        },
        "yaw": {
            "stddev": math.radians(0.1),
            "bias_stddev": math.radians(1.0),
            "drift_stddev": math.radians(1.0),
            "drift_correlation_time": 300.0,
        },
    },
}
"""Noise models for :class:`AhrsAttitudeNoise`: angles [rad], correlation times [s]. The Gazebo WAM-V IMU (gz-sensors)
reports its orientation without noise; ``none`` matches it."""

ATTITUDE_NOISE_DEFAULT = "ahrs"


def rpy_to_matrix(rpy: torch.Tensor) -> torch.Tensor:
    """(..., 3) roll, pitch, yaw -> (..., 3, 3) Rz(yaw) Ry(pitch) Rx(roll) (the v1 pose convention)."""
    r, p, y = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack(
        [
            torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
            torch.stack([-sp, cp * sr, cp * cr], -1),
        ],
        -2,
    )


def matrix_to_rpy(rot: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 3) roll, pitch, yaw of Rz(yaw) Ry(pitch) Rx(roll)."""
    roll = torch.atan2(rot[..., 2, 1], rot[..., 2, 2])
    pitch = torch.asin((-rot[..., 2, 0]).clamp(-1.0, 1.0))
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    return torch.stack([roll, pitch, yaw], -1)


def quat_to_rpy(quat: torch.Tensor) -> torch.Tensor:
    """(..., 4) x, y, z, w -> (..., 3) roll, pitch, yaw [rad]."""
    return matrix_to_rpy(matrix_from_quat(quat))


def gravity_in_sensor(quat: torch.Tensor) -> torch.Tensor:
    """(..., 4) sensor attitude x, y, z, w -> (..., 3) unit vector of gravity (down) in the sensor axes: (0, 0, -1)
    when level. Yaw-free, smooth everywhere (no angle wrap): the attitude input to use for a policy."""
    return -matrix_from_quat(quat)[..., 2, :]


def base_imu_cfg(top_plate_prim_path: str) -> ImuCfg:
    """Isaac Lab IMU sensor on the top plate body at :data:`IMU_OFFSET_ARM_BASE`, read every physics step (only for
    comparison with :class:`PoseDerivedImu`, see the module docstring).

    ``top_plate_prim_path`` is the top plate body, e.g. ``{ENV_REGEX_NS}/Stewart/top_plate`` for the platform alone
    or ``{ENV_REGEX_NS}/Robot/Base/top_plate`` for an arm mounted on it. The 100 Hz sampling is done by
    :class:`BaseImuSampler`, not by ``update_period``: Isaac Lab restarts the period at the step that updated, so
    ``update_period=0.01`` with 120 Hz physics updates every second step (60 Hz).
    """
    return ImuCfg(prim_path=top_plate_prim_path, offset=ImuCfg.OffsetCfg(pos=IMU_OFFSET_ARM_BASE), update_period=0.0)


class PoseDerivedImu:
    """Clean IMU reading from the pose of the body it is fixed to, every physics step, any physics backend.

    With the body pose (position, rotation) at steps k, k-1, k-2 and the sensor point ``x = p + R r``:

    - specific force ``f = R_{k-1}^T ((x_k - 2 x_{k-1} + x_{k-2}) / dt^2 - g)``
    - angular velocity ``w = R_{k-1}^T vee(asym(R_k R_{k-2}^T)) / (2 dt)``

    both at step k-1 (one step of delay). ``r`` is :data:`IMU_OFFSET_ARM_BASE` in the body frame, the sensor axes
    are the body axes. After :meth:`reset` the history is filled with the first pose (reads +g, no rotation).
    :attr:`true_attitude` (N, 4) x, y, z, w is the clean attitude ``R_{k-1}`` of the same step (set by :meth:`step`).
    """

    def __init__(self, num_envs: int, device, dt: float, offset=IMU_OFFSET_ARM_BASE, gravity=(0.0, 0.0, -9.81)):
        self.n, self.device, self.dt = num_envs, device, dt
        self.offset = torch.tensor(offset, device=device, dtype=torch.float32)
        self.gravity = torch.tensor(gravity, device=device, dtype=torch.float32)
        self.x = torch.zeros(3, num_envs, 3, device=device)  # sensor point at k, k-1, k-2 (world)
        self.r = torch.eye(3, device=device).repeat(3, num_envs, 1, 1)  # rotations at k, k-1, k-2
        self.started = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.true_attitude = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).repeat(num_envs, 1)

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self.started[:] = False
        else:
            self.started[env_ids] = False

    @staticmethod
    def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
        """(N, 4) x, y, z, w (Isaac Lab 3 order) -> (N, 3, 3)."""
        x, y, z, w = q.unbind(-1)
        return torch.stack(
            [
                torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
            ],
            -2,
        )

    def step(self, pos_w: torch.Tensor, quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Body pose (N, 3), (N, 4 xyzw) after this physics step -> gyro (N, 3) [rad/s], accel (N, 3) [m/s^2]."""
        rot = self.quat_to_matrix(quat_w)
        x = pos_w + torch.einsum("nij,j->ni", rot, self.offset)
        new = ~self.started
        if new.any():  # fill the history: at rest
            self.x[:, new] = x[new]
            self.r[:, new] = rot[new]
            self.started |= new
        self.x = torch.cat([x[None], self.x[:2]])
        self.r = torch.cat([rot[None], self.r[:2]])
        acc_w = (self.x[0] - 2 * self.x[1] + self.x[2]) / self.dt**2 - self.gravity
        w = self.r[0] @ self.r[2].transpose(-1, -2)
        omega_w = torch.stack([w[:, 2, 1] - w[:, 1, 2], w[:, 0, 2] - w[:, 2, 0], w[:, 1, 0] - w[:, 0, 1]], -1)
        omega_w = omega_w / (4 * self.dt)  # asym part / 2, over 2 dt
        rt = self.r[1].transpose(-1, -2)
        self.true_attitude = quat_from_matrix(self.r[1])
        return torch.einsum("nij,nj->ni", rt, omega_w), torch.einsum("nij,nj->ni", rt, acc_w)


class GzImuNoise:
    """IMU noise as gz-sensors ``GaussianNoiseModel``, per axis and environment, on (N, 6) = gyro xyz, accel xyz.

    - turn-on bias ``N(bias_mean, bias_stddev)`` with a random sign, drawn by :meth:`reset_bias`
    - dynamic bias, a first-order Gauss-Markov process: ``b = exp(-dt/tau) b + N(0, s_d)``,
      ``s_d = sqrt(-sigma_b^2 tau / 2 * expm1(-2 dt / tau))``
    - white noise ``N(mean, stddev)``, then rounding to ``precision`` if it is positive

    The old repository drew the turn-on bias once per simulation start. Whether to redraw it per episode is a
    training decision (call :meth:`reset_bias` on reset for that).
    """

    def __init__(self, num_envs: int, device, model: str | dict | None = IMU_NOISE_DEFAULT, generator=None):
        spec = IMU_NOISE_MODELS[model] if isinstance(model, str) else model
        self.enabled = spec is not None
        self.n, self.device, self.gen = num_envs, device, generator
        if not self.enabled:
            return

        def axes(key):
            return torch.tensor([spec["gyro"][key]] * 3 + [spec["accel"][key]] * 3, device=device)

        self.mean, self.std = axes("mean"), axes("stddev")
        self.bias_mean, self.bias_std = axes("bias_mean"), axes("bias_stddev")
        self.dyn_std, self.tau = axes("dynamic_bias_stddev"), axes("dynamic_bias_correlation_time")
        self.precision = axes("precision")
        self.bias = torch.zeros(num_envs, 6, device=device)
        self.reset_bias()

    def _randn(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def reset_bias(self, env_ids: torch.Tensor | None = None):
        """Draw a new turn-on bias for ``env_ids`` (all if None)."""
        if not self.enabled:
            return
        ids = torch.arange(self.n, device=self.device) if env_ids is None else env_ids
        b = self.bias_mean + self.bias_std * self._randn(len(ids), 6)
        sign = torch.where(torch.rand(len(ids), 6, device=self.device, generator=self.gen) < 0.5, -1.0, 1.0)
        self.bias[ids] = sign * b

    def __call__(self, clean: torch.Tensor, dt: float) -> torch.Tensor:
        """Noisy sample from the clean (N, 6) reading; ``dt`` [s] since the previous sample."""
        if not self.enabled:
            return clean
        decay = torch.exp(-dt / self.tau)
        s_d = torch.sqrt(-(self.dyn_std**2) * self.tau / 2 * torch.expm1(-2 * dt / self.tau))
        self.bias = decay * self.bias + s_d * self._randn(self.n, 6)
        out = clean + self.bias + self.mean + self.std * self._randn(self.n, 6)
        return torch.where(self.precision > 0, torch.round(out / self.precision) * self.precision, out)


class AhrsAttitudeNoise:
    """AHRS attitude error, per environment, added to roll, pitch and yaw (Rz Ry Rx angles, so the error means what a
    datasheet's roll / pitch / heading accuracy means): turn-on bias + Gauss-Markov drift + white noise
    (:data:`ATTITUDE_NOISE_MODELS`). :meth:`reset_bias` draws the bias and starts the drift from its stationary
    distribution, so the error has its full size from the first sample.
    """

    def __init__(self, num_envs: int, device, model: str | dict | None = ATTITUDE_NOISE_DEFAULT, generator=None):
        spec = ATTITUDE_NOISE_MODELS[model] if isinstance(model, str) else model
        self.enabled = spec is not None
        self.n, self.device, self.gen = num_envs, device, generator
        if not self.enabled:
            return

        def axes(key):
            return torch.tensor([spec["tilt"][key]] * 2 + [spec["yaw"][key]], device=device)

        self.std, self.bias_std = axes("stddev"), axes("bias_stddev")
        self.drift_std, self.tau = axes("drift_stddev"), axes("drift_correlation_time")
        self.bias = torch.zeros(num_envs, 3, device=device)
        self.drift = torch.zeros(num_envs, 3, device=device)
        self.reset_bias()

    def _randn(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def reset_bias(self, env_ids: torch.Tensor | None = None):
        """New turn-on bias and drift start for ``env_ids`` (all if None)."""
        if not self.enabled:
            return
        ids = torch.arange(self.n, device=self.device) if env_ids is None else env_ids
        self.bias[ids] = self.bias_std * self._randn(len(ids), 3)
        self.drift[ids] = self.drift_std * self._randn(len(ids), 3)

    def __call__(self, quat: torch.Tensor, dt: float) -> torch.Tensor:
        """Noisy attitude (N, 4) x, y, z, w from the clean one; ``dt`` [s] since the previous sample."""
        if not self.enabled:
            return quat
        decay = torch.exp(-dt / self.tau)
        self.drift = decay * self.drift + self.drift_std * torch.sqrt(1 - decay**2) * self._randn(self.n, 3)
        rpy = quat_to_rpy(quat) + self.bias + self.drift + self.std * self._randn(self.n, 3)
        return quat_from_matrix(rpy_to_matrix(rpy))


class BaseImuSampler:
    """100 Hz base IMU output from a sensor read every physics step: latches a noisy sample on the first physics step
    at or after each ``k / rate`` second (as the old repository's ROS publisher did) and holds it in between.

    Call :meth:`step` once per physics step (e.g. from an action term's ``apply_actions``) with the clean reading;
    :attr:`sample` (N, 6) = gyro xyz [rad/s], accel xyz [m/s^2] and :attr:`ahrs_attitude` (N, 4) x, y, z, w (the
    noisy attitude, latched with the same sample) are the latest output, and :attr:`fresh` marks the environments
    that got a new sample in that step.
    """

    def __init__(self, num_envs: int, device, physics_dt: float, rate_hz: float = IMU_RATE_HZ,
                 noise: str | dict | None = IMU_NOISE_DEFAULT,
                 attitude_noise: str | dict | None = ATTITUDE_NOISE_DEFAULT, generator=None):  # fmt: skip
        self.n, self.device, self.dt, self.period = num_envs, device, physics_dt, 1.0 / rate_hz
        self.noise = GzImuNoise(num_envs, device, noise, generator)
        self.attitude_noise = AhrsAttitudeNoise(num_envs, device, attitude_noise, generator)
        self.identity = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
        self.ahrs_attitude = self.identity.repeat(num_envs, 1)
        self.time = torch.zeros(num_envs, device=device)
        self.next_time = torch.zeros(num_envs, device=device)
        self.sample = torch.zeros(num_envs, 6, device=device)
        self.fresh = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor | None = None, redraw_bias: bool = False):
        ids = slice(None) if env_ids is None else env_ids
        self.time[ids] = 0.0
        self.next_time[ids] = 0.0
        self.sample[ids] = 0.0
        self.ahrs_attitude[ids] = self.identity
        if redraw_bias:
            self.noise.reset_bias(env_ids)
            self.attitude_noise.reset_bias(env_ids)

    def step(
        self, ang_vel_b: torch.Tensor, lin_acc_b: torch.Tensor, quat_w: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Advance one physics step with the clean sensor values (N, 3) each and the clean attitude (N, 4) x, y, z, w
        (:attr:`PoseDerivedImu.true_attitude`; None: :attr:`ahrs_attitude` stays level); returns :attr:`sample`."""
        self.fresh = self.time + 1e-6 >= self.next_time
        if self.fresh.any():
            # the noise uses the nominal period (gz-sensors steps its bias with the sensor's update period)
            noisy = self.noise(torch.cat([ang_vel_b, lin_acc_b], dim=-1), self.period)
            self.sample = torch.where(self.fresh[:, None], noisy, self.sample)
            if quat_w is not None:
                att = self.attitude_noise(quat_w, self.period)
                self.ahrs_attitude = torch.where(self.fresh[:, None], att, self.ahrs_attitude)
            self.next_time = torch.where(self.fresh, self.next_time + self.period, self.next_time)
        self.time += self.dt
        return self.sample
