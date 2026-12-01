"""Stewart platform: geometry, inverse kinematics and the top-plate trajectory (closed-loop model).

Geometry and motion presets copied from the data collection repo (``isaacsim/config/base_stewart.yaml``,
``scripts/design_stewart.py``); attachment angles from daniel-s-ingram/stewart (MIT, ``src/ik.cpp``) scaled to these
radii. That repo moved the top plate kinematically and only drew the legs. Here the platform is a mechanism: six legs,
each a universal joint at the base plate, an actuated prismatic joint and a spherical joint at the top plate; the top
plate goes where the legs push it. A pose command goes through :func:`leg_lengths` (inverse kinematics) to the
prismatic position targets, as on a real Stewart platform controller.

The dimensions, masses and actuator limits are those of the sim-only design of the data collection repo or
assumptions (marked); replace them with the real platform's once it is measured, then rebuild the USD
(``scripts/build_stewart_usd.py``).

Frames: world z up, the platform's base frame on the floor at the base plate center, x = robot front. The top
plate's frame (rotation center = robot base mount) is at ``(x, y, HEIGHT + z)`` with rotation
Rz(yaw) Ry(pitch) Rx(roll).
"""

import math

import torch

from . import DRONE_GRASP_RL_ASSETS_DIR

HEIGHT = 1.0
"""Top surface of the top plate above the floor in the center pose [m]."""
BASE_RADIUS = 0.8
TOP_RADIUS = 0.6
BASE_PLATE = {"radius": 0.9, "thickness": 0.05}
TOP_PLATE = {"radius": 0.7, "thickness": 0.05}
BASE_ANGLES_DEG = (97.2, 82.8, -22.8, -37.2, -142.8, -157.2)
TOP_ANGLES_DEG = (142.8, 37.2, 22.8, -82.8, -97.2, 157.2)
LEG_MIN, LEG_MAX = 0.747, 1.395
"""Leg length range [m] between the joint centers (design_stewart.py: the big preset plus 3 cm margin)."""
LEG_CYLINDER_RADIUS, LEG_ROD_RADIUS = 0.045, 0.025

# masses and actuators: assumptions (no real platform yet)
TOP_PLATE_MASS = 20.0
LEG_CYLINDER_MASS, LEG_ROD_MASS, GIMBAL_MASS = 2.0, 1.0, 0.5
BASE_PLATE_MASS = 100.0
LEG_STIFFNESS = 2.0e5
"""Prismatic position drive [N/m] (assumed servo stiffness; 0.3 mm static error at ~65 N per leg)."""
LEG_DAMPING = 5.0e3
LEG_FORCE_LIMIT = 3000.0
"""[N] assumed electric linear actuator."""
LEG_SPEED_LIMIT = 0.5
"""[m/s] assumed."""
LEG_ARMATURE = 10.0
"""Reflected mass of the actuator's motor and screw [kg] (assumed; a ball-screw actuator's is of this order). Needed
on Newton: MuJoCo integrates the stiff position drive explicitly, and with only the 1 kg rod the legs oscillated."""

STEWART_USD_PATH = DRONE_GRASP_RL_ASSETS_DIR / "bases" / "stewart" / "stewart.usda"

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
BASE_OMEGA = {"x": 0.9, "y": 0.5, "z": 0.9, "roll": 0.5, "pitch": 0.9, "yaw": 0.2}
"""[rad/s] per axis; each reset scales them by U(0.7, 1.3) with a random phase."""
BIG_AMPLITUDE = {"x": 0.15, "y": 0.10, "z": 0.15, "roll": 0.105, "pitch": 0.105, "yaw": 0.053}
"""[m] / [rad]."""
MOTION_PRESETS = {"static": 0.0, "small": 0.25, "mid": 0.5, "big": 1.0}
"""Scale of :data:`BIG_AMPLITUDE` per preset."""
RAMP_TIME = 5.0
"""[s] the data collection repo's fade-in with 10u^3 - 15u^4 + 6u^5 (continuous position, velocity, acceleration).
The grasp task uses 1 s (``StewartMotionCfg.ramp_time``): with 5 s the teacher grasped (in about 4 s) before the
platform really moved."""


def anchors(device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Base anchors B (6, 3) in the platform base frame (top of the base plate) and top anchors P (6, 3) in the
    top-plate frame (bottom of the top plate)."""
    ab = torch.tensor([math.radians(a) for a in BASE_ANGLES_DEG], device=device)
    at = torch.tensor([math.radians(a) for a in TOP_ANGLES_DEG], device=device)
    b = torch.stack([BASE_RADIUS * ab.cos(), BASE_RADIUS * ab.sin(), torch.full_like(ab, BASE_PLATE["thickness"])], 1)
    p = torch.stack([TOP_RADIUS * at.cos(), TOP_RADIUS * at.sin(), torch.full_like(at, -TOP_PLATE["thickness"])], 1)
    return b, p


def rotation(rpy: torch.Tensor) -> torch.Tensor:
    """Rz(yaw) Ry(pitch) Rx(roll) for (..., 3) roll, pitch, yaw -> (..., 3, 3)."""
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


def leg_lengths(pose: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Inverse kinematics: top-plate pose (N, 6) = x, y, z offset from the center pose, roll, pitch, yaw ->
    leg lengths (N, 6) [m] between the joint centers."""
    center = pose[:, :3] + torch.tensor([0.0, 0.0, HEIGHT], device=pose.device)
    top = torch.einsum("nij,kj->nki", rotation(pose[:, 3:]), p) + center[:, None]
    return (top - b[None]).norm(dim=-1)


def nominal_leg_length() -> float:
    b, p = anchors()
    return float(leg_lengths(torch.zeros(1, 6), b, p)[0, 0])


def ramp(t: torch.Tensor, ramp_time: float = RAMP_TIME) -> torch.Tensor:
    u = (t / ramp_time).clamp(0.0, 1.0)
    return 10 * u**3 - 15 * u**4 + 6 * u**5


class SineMotion:
    """Top-plate pose command of the data collection repo: per axis ``ramp(t) * scale * A_k * sin(w_k t + phi_k)``,
    ``w_k = c_k * BASE_OMEGA[k]``, ``c_k ~ U(0.7, 1.3)`` and ``phi_k ~ U(0, 2 pi)`` drawn per environment at reset."""

    def __init__(self, num_envs: int, device, generator: torch.Generator | None = None, ramp_time: float = RAMP_TIME):
        self.n, self.device, self.gen, self.ramp_time = num_envs, device, generator, ramp_time
        self.amp = torch.tensor([BIG_AMPLITUDE[k] for k in AXES], device=device)
        self.omega0 = torch.tensor([BASE_OMEGA[k] for k in AXES], device=device)
        self.scale = torch.zeros(num_envs, device=device)
        self.omega = self.omega0.repeat(num_envs, 1)
        self.phase = torch.zeros(num_envs, 6, device=device)

    def reset(self, env_ids: torch.Tensor, scale: torch.Tensor):
        num = len(env_ids)
        c = 0.7 + 0.6 * torch.rand(num, 6, device=self.device, generator=self.gen)
        self.omega[env_ids] = c * self.omega0
        self.phase[env_ids] = 2 * math.pi * torch.rand(num, 6, device=self.device, generator=self.gen)
        self.scale[env_ids] = scale

    def pose(self, t: torch.Tensor) -> torch.Tensor:
        """Pose command (N, 6) at time t (N,) [s] since the reset: x, y, z offsets [m], roll, pitch, yaw [rad]."""
        s = (ramp(t, self.ramp_time) * self.scale)[:, None]
        return s * self.amp * torch.sin(self.omega * t[:, None] + self.phase)

    def velocity(self, t: torch.Tensor, dt: float = 1e-3) -> torch.Tensor:
        return (self.pose(t + dt) - self.pose(t - dt)) / (2 * dt)


POHANG00_REPLAY = DRONE_GRASP_RL_ASSETS_DIR / "base_motion" / "pohang00_rpy.npz"
"""Pohang canal sequence 00 (the user's lab's data), roll / pitch / yaw for :class:`ReplayMotion`
(``scripts/build_replay_motion.py``)."""
POHANG_ZONES = ("pier", "canal", "inner_port", "outer_port", "near_coastal", "unknown")
"""Zone labels of the Pohang canal data (``zone`` of the replay file): calm canal / ports, wave-driven near coast."""
REPLAY_BLOCK_S = 60.0
"""[s] blocks of a replayed recording; every ``REPLAY_TEST_EVERY``-th block is the test split (the rest: train)."""
REPLAY_TEST_EVERY = 5


class ReplayMotion:
    """Top-plate pose command replaying a recorded roll / pitch / yaw [rad] sequence
    (``scripts/build_replay_motion.py``: a real ship's motion, here the Pohang canal data), translations zero.

    Each reset starts every environment at a random point of the recording whose next ``window`` seconds lie inside
    the chosen ``split`` (``"train"``, ``"test"``: every 5th 60 s block, or ``"all"``) and, if given, the chosen
    ``zones`` (:data:`POHANG_ZONES`); ``ramp(t) * scale`` fades the motion in as for :class:`SineMotion`.
    """

    def __init__(
        self,
        num_envs: int,
        device,
        file: str,
        split: str = "all",
        window: float = 15.0,
        zones: tuple[str, ...] | None = None,
        ramp_time: float = RAMP_TIME,
        generator: torch.Generator | None = None,
    ):
        import numpy as np

        data = np.load(file)
        self.fs = float(data["fs_hz"])
        self.rpy = torch.tensor(data["rpy"], dtype=torch.float32, device=device)  # (T, 3)
        n_t = self.rpy.shape[0]
        block = (torch.arange(n_t, device=device) / (REPLAY_BLOCK_S * self.fs)).long()
        in_split = {
            "all": torch.ones(n_t, dtype=torch.bool, device=device),
            "test": block % REPLAY_TEST_EVERY == REPLAY_TEST_EVERY - 1,
            "train": block % REPLAY_TEST_EVERY != REPLAY_TEST_EVERY - 1,
        }[split]
        if isinstance(zones, str):  # a command-line override may arrive as "[a,b]" or "a,b"
            zones = tuple(z.strip(" '\"") for z in zones.strip("[]").split(",") if z.strip())
        if zones is not None:  # only windows inside these zones of the recording (POHANG_ZONES)
            unknown = [z for z in zones if z not in POHANG_ZONES]
            assert not unknown, f"unknown replay zones {unknown}, expected some of {POHANG_ZONES}"
            zone = torch.tensor(data["zone"].astype("int64"), device=device)
            ids = torch.tensor([POHANG_ZONES.index(z) for z in zones], device=device)
            in_split &= torch.isin(zone, ids)
        w = int(window * self.fs)
        # starts whose whole window is in the split: no excluded sample in [k, k + w]
        bad = torch.cumsum((~in_split).int(), 0)
        bad = torch.cat([torch.zeros(1, dtype=bad.dtype, device=device), bad])
        k = torch.arange(max(n_t - w, 1), device=device)
        self._starts = k[(bad[k + w] - bad[k]) == 0]
        assert self._starts.numel() > 0, f"no {window} s window in the {split} split / zones {zones} of {file}"
        self.n, self.device, self.gen, self.ramp_time = num_envs, device, generator, ramp_time
        self.scale = torch.zeros(num_envs, device=device)
        self.start = torch.zeros(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor, scale: torch.Tensor):
        pick = torch.randint(0, self._starts.numel(), (len(env_ids),), device=self.device, generator=self.gen)
        self.start[env_ids] = self._starts[pick].float()
        self.scale[env_ids] = scale

    def pose(self, t: torch.Tensor) -> torch.Tensor:
        """Pose command (N, 6) at time t (N,) [s] since the reset (linear interpolation of the recording)."""
        # hold the last sample past the end (in float32 ``T - 1.001`` rounds to ``T - 1``: clamp the index itself)
        x = (self.start + t * self.fs).clamp(0, self.rpy.shape[0] - 1)
        i = x.floor().long().clamp(max=self.rpy.shape[0] - 2)
        f = (x - i).clamp(0.0, 1.0)[:, None]
        rpy = (1 - f) * self.rpy[i] + f * self.rpy[i + 1]
        s = (ramp(t, self.ramp_time) * self.scale)[:, None]
        return torch.cat([torch.zeros_like(rpy), s * rpy], dim=-1)

    def velocity(self, t: torch.Tensor, dt: float = 1e-3) -> torch.Tensor:
        return (self.pose(t + dt) - self.pose(t - dt)) / (2 * dt)


class MixedMotion:
    """Per environment either a :class:`SineMotion` or a :class:`ReplayMotion`, drawn at each reset: a fraction
    ``replay_fraction`` of the resets replays the recording, at a scale drawn from ``replay_scale`` (uniform; ``None``:
    the preset scale given to :meth:`reset`), the rest runs the sine motion at the preset scale (``sine=None``: replay
    only, for the scale range alone)."""

    def __init__(
        self,
        sine: SineMotion | None,
        replay: ReplayMotion,
        replay_fraction: float,
        replay_scale: tuple[float, float] | None = None,
    ):
        self.sine, self.replay, self.fraction, self.replay_scale = sine, replay, replay_fraction, replay_scale
        self.device = replay.device
        self.use_replay = torch.zeros(replay.n, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: torch.Tensor, scale: torch.Tensor):
        num = len(env_ids)
        self.use_replay[env_ids] = torch.rand(num, device=self.device) < self.fraction
        rs = scale
        if self.replay_scale is not None:
            lo, hi = self.replay_scale
            rs = lo + (hi - lo) * torch.rand(num, device=self.device)
        if self.sine is not None:
            self.sine.reset(env_ids, scale)
        self.replay.reset(env_ids, rs)

    def pose(self, t: torch.Tensor) -> torch.Tensor:
        if self.sine is None:
            return self.replay.pose(t)
        return torch.where(self.use_replay[:, None], self.replay.pose(t), self.sine.pose(t))

    def velocity(self, t: torch.Tensor, dt: float = 1e-3) -> torch.Tensor:
        return (self.pose(t + dt) - self.pose(t - dt)) / (2 * dt)


def forward_kinematics(
    lengths: torch.Tensor, b: torch.Tensor, p: torch.Tensor, guess: torch.Tensor | None = None, iterations: int = 4
) -> torch.Tensor:
    """Top-plate pose (N, 6) = x, y, z offset from the center pose, roll, pitch, yaw from the six leg lengths (N, 6),
    by Newton-Raphson on :func:`leg_lengths` (numerical Jacobian) from ``guess`` (default: the center pose).

    A real Stewart controller has the leg lengths (actuator encoders), so this pose is available on the robot. From
    the previous step's estimate a few iterations converge to well below a micrometer.
    """
    x = torch.zeros(lengths.shape[0], 6, device=lengths.device) if guess is None else guess.clone()
    eps = 1e-5
    eye = torch.eye(6, device=lengths.device) * eps
    for _ in range(iterations):
        f = leg_lengths(x, b, p) - lengths  # (N, 6)
        jac = torch.stack(
            [(leg_lengths(x + eye[k], b, p) - leg_lengths(x - eye[k], b, p)) / (2 * eps) for k in range(6)], -1
        )
        # damped least squares, never raising: a singular or non-finite system (degenerate guess, bad input) must not
        # stop the batch; such rows take no step and fall back below. Steps are clamped to 0.2 (m, rad).
        jt = jac.transpose(-1, -2)
        step, _ = torch.linalg.solve_ex(jt @ jac + 1e-8 * torch.eye(6, device=x.device), jt @ f.unsqueeze(-1))
        step = torch.nan_to_num(step.squeeze(-1), nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.2, 0.2)
        x = x - step
    # anything that did not converge to a finite pose falls back to the center pose
    return torch.where(torch.isfinite(x).all(dim=-1, keepdim=True), x, torch.zeros_like(x))
