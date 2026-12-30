# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measurement models of the v2 actor inputs (design tex, teacher plan "3. 관측" and "랜덤화할 오차").

The actor sees what the student can measure, with the errors drawn per episode from the start of teacher training
(medium size, not tied to the curriculum); the critic gets the true values (``observations.py``).

- :class:`drone_estimate`: the drone estimate from the drone's marker and the arm FK, the design's 8 values
  (``e^B``, its rate, valid, age) plus ``e^T`` and the drone yaw. Marker-level white noise (larger along the line of
  sight), a per-episode hand-eye calibration offset and delay. The marker is lost when the camera cannot see it
  (design: no view reward, losses from the camera view geometry instead, so the teacher learns to keep the drone in
  view and the student can copy it): outside the D456 color image, facing away, or out of the detection range; plus
  rare random detection misses. A loss holds the last estimate. Occlusion by the fingers and image-specific errors
  (distance-dependent PnP bias) come with the student.
- :class:`base_measurement`: the base state at one of two input levels, drawn per episode: L1 (motion capture: pose,
  position and velocity, small noise and delay, short occlusions) or L2 (IMU/AHRS: attitude with bias and drift, no
  translation), with the sensor mode as an input (design: one teacher for both students, user decision 12/21).
  The angular velocity comes from the base IMU gyro at both levels.

Errors use the provisional models of ``assets/base_imu.py`` (AHRS attitude, gyro) and the ranges in the cfg params
until the real units are measured. Both terms keep per-env state: they advance once per env step and return the
cached result if the manager asks again in the same step. On the first step of an episode (body data from before
the reset) they report "no measurement yet": zeros, valid 0.
"""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from drone_grasp_rl.assets.base_imu import IMU_NOISE_MODELS, AhrsAttitudeNoise, GzImuNoise
from drone_grasp_rl.assets.cameras import D456
from drone_grasp_rl.assets.drone_markers import MARKERS

from .judge import get_judge

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

    from .actions import TcpIncrementAction

SENSOR_MODES = ("L1", "L2")
WRIST_COLOR_OPTICAL_OFFSET = (0.02135, -0.0115, 0.0)
"""Color optical center in the ``wrist_camera`` link [m] (URDF ``wrist_camera_color_optical_frame_joint``). The link
has the ROS ``camera_link`` axes: +x out of the lens (optical axis), +y left, +z up; image right = -y, down = -z."""
DRONE_ESTIMATE_DIM = 13
BASE_MEASUREMENT_DIM = 14
VIEW_DETECT_1280 = ((0.25, 1.0), (0.30, 0.875), (0.50, 0.8125), (0.60, 0.625), (0.70, 0.375), (0.80, 0.375))
"""Realistic view (default): ArUco detection probability against the camera-to-marker depth [m] for the 4 cm SPRY+
sticker on the 1280 x 800 color stream (``outputs/drone_assets_preview/spry_aruco/sticker_experiment.md``, views
detected of 8: 8/8 to 25 cm, 7/8 at 30, 6-7/8 at 35-50 taken as 6.5/8 to keep it monotone, 5/8 at 60, 3/8 at 70-80;
held beyond, not measured, and the task stays within ~0.4 m). Per episode one threshold ``U(0, 1)``: the marker is
detected where the probability exceeds it, so a share of the episodes (the views that fail) loses it consistently
beyond a distance, as in the experiment, instead of flickering. User 2026-12-28: the real detection runs at 1280."""
VIEW_BIAS_1280 = ((0.15, 0.001), (0.20, 0.002), (0.25, 0.006), (0.30, 0.010), (0.40, 0.015), (0.50, 0.023))
"""Realistic view (default): median position error of the marker pose [m] against the camera-to-drone distance [m]
at 1280 x 800, the sticker experiment's medians (1 / 2 / 6 / 10 / 15 / 23 mm at 15-50 cm; provisional until the real
D456 measurement). Applied as a per-episode bias along the line of sight (``N(0, 1)`` per episode times this /
0.6745), so it shrinks as the arm closes in."""
VIEW_DETECT_640 = ((0.20, 1.0), (0.25, 0.5), (0.35, 0.5), (0.40, 0.0))
"""Alternative for the 640 x 480 stream (same experiment: 7/8 at 15-20 cm, 4/8 at 25-30, 5/8 at 35 taken as 4/8,
0/8 from 40 cm; "reliable to ~20 cm")."""
VIEW_BIAS_640 = tuple((d, 2.0 * e) for d, e in VIEW_BIAS_1280)
"""Alternative for 640 x 480: twice the 1280 medians (half the resolution, an assumption)."""
VIEW_BLUR_D456 = ((0.1, 1.0), (0.2, 0.94), (0.3, 0.76), (0.4, 0.32), (0.6, 0.08), (math.inf, 0.0))
"""Motion blur (evaluation probe, off by default): per frame ArUco detection probability against the marker's image
speed as an equivalent lateral speed at its depth [m/s] (upper bin edge, probability), from the real D456 at 1280 x 800,
30 fps, indoor auto exposure (an estimated 15-20 ms), metronome-paced hand motion at 25 cm
(``docs/d456_real_measurement.md`` 3.5: 100 / 94 / 76 / 32 / 8 / 0 % in 0.1 m/s bins). The blur in marker widths is
that speed times the exposure over the marker size, so the table holds at any distance; ``view_blur_exposure`` scales
the speed for another exposure (0.25: a quarter of it, e.g. bright daylight or a fixed short exposure)."""
VIEW_BLURS = {"d456": VIEW_BLUR_D456}
"""Names for ``view_blur`` (a hydra override can pass ``view_blur=d456``)."""
FINGER_MASK_DIR = __import__("pathlib").Path(__file__).parent / "data"


def _piecewise(x: torch.Tensor, pts: tuple[tuple[float, float], ...]) -> torch.Tensor:
    """Piecewise-linear table lookup, held constant outside the table."""
    xs = torch.tensor([a for a, _ in pts], device=x.device, dtype=x.dtype)
    ys = torch.tensor([b for _, b in pts], device=x.device, dtype=x.dtype)
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, len(pts) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    f = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return y0 + f * (y1 - y0)


def _step_table(x: torch.Tensor, table: tuple[tuple[float, float], ...]) -> torch.Tensor:
    """Value of the bin of ``x`` in ``table`` ((upper edge, value), ... ascending; the last value beyond the edges)."""
    edges = torch.tensor([e for e, _ in table], device=x.device, dtype=x.dtype)
    vals = torch.tensor([v for _, v in table], device=x.device, dtype=x.dtype)
    return vals[torch.bucketize(x, edges, right=True).clamp(max=len(table) - 1)]


def _uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, device=device)


def _small_rotation(angles: torch.Tensor) -> torch.Tensor:
    """Quaternion (x, y, z, w) of a small rotation vector (N, 3) [rad]."""
    return math_utils.quat_from_angle_axis(angles.norm(dim=-1), torch.nn.functional.normalize(angles, dim=-1))


class DelayLine:
    """Per-env history of a signal at the policy rate, read back with a fractional per-env delay (linear
    interpolation between the two neighbouring samples). Reads never reach before the episode's first sample."""

    def __init__(self, num_envs: int, dim: int, max_delay_steps: float, device):
        self.buf = torch.zeros(int(math.ceil(max_delay_steps)) + 2, num_envs, dim, device=device)
        self.ptr = 0
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._ar = torch.arange(num_envs, device=device)

    def reset(self, env_ids):
        self.count[env_ids] = 0

    def push(self, x: torch.Tensor):
        self.ptr = (self.ptr + 1) % self.buf.shape[0]
        self.buf[self.ptr] = x
        self.count = (self.count + 1).clamp(max=self.buf.shape[0])

    def read(self, delay_steps: torch.Tensor) -> torch.Tensor:
        avail = (self.count - 1).clamp(min=0)
        d = torch.minimum(delay_steps, avail.float())
        k = d.floor().long()
        f = (d - k).unsqueeze(-1)
        k1 = torch.minimum(k + 1, avail)
        h = self.buf.shape[0]
        a = self.buf[(self.ptr - k) % h, self._ar]
        b = self.buf[(self.ptr - k1) % h, self._ar]
        return a + f * (b - a)


class Dropouts:
    """Random measurement losses: each step a loss starts with probability ``p`` (N,) if none runs, and lasts a
    uniform number of steps in ``steps``. :meth:`step` returns True where the measurement arrives."""

    def __init__(self, num_envs: int, device):
        self.left = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.left[env_ids] = 0

    def step(self, p: torch.Tensor, steps: tuple[int, int]) -> torch.Tensor:
        n = self.left.shape[0]
        start = (self.left == 0) & (torch.rand(n, device=p.device) < p)
        dur = torch.randint(steps[0], steps[1] + 1, (n,), device=p.device)
        self.left = torch.where(start, dur, (self.left - 1).clamp(min=0))
        return self.left == 0


class _SteppedTerm(ManagerTermBase):
    """Advances once per env step (``common_step_counter``); a second call in the same step returns the cache.

    The first instance of each term class (the ``policy`` group's, which is built first) is recorded in
    ``env.stepped_terms`` so that other groups can read the same realization (:func:`.student_obs.policy_term`)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        registry = env.__dict__.setdefault("stepped_terms", {})
        registry.setdefault(type(self).__name__, self)
        self._last_step = None
        self.out: torch.Tensor | None = None
        # parameters: the __call__ defaults, overridden by the cfg params (one source for reset and call)
        sig = inspect.signature(self.__call__)
        self.p = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
        self.p.update(cfg.params)

    def _fresh(self, env: ManagerBasedEnv) -> bool:
        step = getattr(env, "common_step_counter", None)
        if self.out is not None and step is not None and step == self._last_step:
            return False
        self._last_step = step
        return True

    def _invalidate(self):
        self._last_step = None

    def _ids(self, env_ids) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)


class drone_estimate(_SteppedTerm):
    """Drone estimate as the actor gets it, (N, 13): ``e^B`` grasp point minus TCP in the arm base frame (3),
    ``e^T`` the same in the TCP frame (3), the rate of ``e^B`` in the base frame (3), valid (1), age [s] (1, the
    delay plus the time since the last marker detection, up to ``max_age``), drone yaw relative to the base as
    (sin 2psi, cos 2psi) (2, the waist grip is symmetric under 180 deg).

    Per episode: delay ``U(delay)`` [s]; noise scale ``U(noise_scale)`` on the white noise ``sigma_lat = a + b r``
    across and ``sigma_los = a + b r`` along the camera-to-drone line (r = that distance); calibration offset
    ``N(0, calib_pos)`` [m] and ``N(0, calib_rot)`` [rad] in the TCP frame; rate noise ``U(vel_noise) + vel_noise_r
    r`` [m/s]; yaw noise ``U(yaw_noise)`` and offset ``N(0, yaw_offset)`` [rad]; random detection misses: start
    probability per step ``U(drop_prob)``, length ``drop_steps``.

    Student-only losses (design risk "지름길 학습": with the marker estimate the student need not read the image;
    countermeasure: drop the estimate for the student now and then during distillation): with ``student_drop_prob``
    above zero, :attr:`out_student` adds losses of its own (start probability per step ``U(student_drop_prob)`` per
    episode, length ``student_drop_steps``) on top of the teacher's, held the same way; the teacher's :attr:`out`, and
    so its labels, are unchanged. The student-side inputs read :attr:`out_student` (``policy_term(view="student")``,
    the M tokens, the student's predictor). With ``student_drop_prob`` zero (default) :attr:`out_student` is
    :attr:`out` and no extra random numbers are drawn. ``student_drop_min_dist`` [m] limits these losses to the
    ordinary phase (user 2026-12-27: at the end of the catch the camera shows little of the drone, so the image cannot
    stand in for the marker there): within that true TCP-to-grasp-point distance a student-only loss ends and the
    student sees the teacher's estimate. ``student_blackout_prob`` hides the estimate from the student for a whole
    episode with that probability per episode (beyond ``student_drop_min_dist`` only, if set): the approach must then
    come from the image (12/27: the per-step losses alone left the image unread); at 1.0 it is also the probe "no marker
    beyond 15 cm" for a trained student. ``student_blackout_where="near"`` hides it instead in the final approach:
    within ``student_drop_min_dist`` before the close command of ``gripper_action`` (probe: can the student finish
    on the held estimate or the image when the marker is gone at the end).

    During a loss all values hold the last estimate (design: the input keeps its last value): an MLP actor can
    extrapolate ``e^B + rate * age`` itself. Holding the drone point in the base frame and subtracting the current FK
    instead was tried: it removes the arm's own motion but adds the base-induced drone motion in the base frame
    (estimate error while tracking 6.5 -> 11.4 mm RMS at C2), so the relative estimate is kept.

    View (evaluated at the capture time, i.e. delayed with the rest): the marker (``drone_marker`` of
    ``assets/drone_markers.py``, under the body, facing down) is seen if its whole black square lies inside the
    ``camera`` color image (intrinsics of ``assets/cameras.py``) with ``view_margin_px`` to spare, its depth along the
    optical axis is within ``view_depth`` [m] (near end: the closest distance of the D456 blur measurement, 0.084 m,
    where the 4 cm ArUco marker still had sharp edges; far end: a 3 cm square at 1.5 m is 8 px per edge), and it faces
    the camera within ``view_max_angle`` [rad]. ``view_occlude_dist`` [m] (evaluation probe, 0 = off) adds the gripper
    hiding the marker at the end: from the first step the true TCP-to-grasp-point distance falls below it, the marker
    is not seen until the episode ends (the closing and the hold included).
    :attr:`visible_share` is the share of envs that saw it on the last step (for logs and checks).

    Realistic view (user 2026-12-28 after the realistic-visibility probe; ``realistic`` "off" (default, nothing
    changes and no extra random numbers), "student" (only :attr:`out_student`; the teacher keeps the view above as
    privileged information) or "all" (:attr:`out` too: teacher, baselines, evaluation)). On top of the view above:
    finger occlusion as an image-region test: the gripper's own depth in the wrist image per opening
    (``view_finger_mask``, rendered by ``scripts/gen_finger_mask.py``), the marker is lost when any of a 3 x 3 grid
    over its black square plus half the quiet zone lies behind a finger (ArUco needs the whole square), at the
    current gripper opening; the ArUco detection range of the 1280 x 800 color stream (``view_detect``,
    :data:`VIEW_DETECT_1280`; :data:`VIEW_DETECT_640` for 640 x 480); and a distance-dependent pose bias
    (``view_bias``, :data:`VIEW_BIAS_1280`). The image-bounds test keeps the 640 x 480 field of view (the 4:3 student
    image; the 16:10 stream sees a little more vertically).
    :attr:`s_artificial` marks the envs whose student-only loss (the random losses above, not the view) is on this
    step, for the image term (hide the sticker sometimes then).
    Motion blur (evaluation probe of the realistic view, ``view_blur`` None = off, e.g. :data:`VIEW_BLUR_D456`): the
    marker is also lost on a frame with the probability of the table at its image speed since the previous frame
    (0 on an episode's first frame), drawn per frame.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = self.p
        n, dev = env.num_envs, env.device
        self.dt = env.step_dt
        robot = env.scene[p["robot_cfg"].name]
        self._cam = robot.body_names.index(p["camera_body"])
        self._robot = robot
        self._drone = env.scene[p["drone_cfg"].name]
        max_delay = p["delay"][1]
        cam = {"d456": D456}[p["camera"]]
        self._intr = (cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height)
        marker = MARKERS[p["drone_marker"]][0]
        self._marker_pos = torch.tensor(marker.frame_xyz(), device=dev)
        self._marker_half = marker.size / 2.0
        self._optical = torch.tensor(WRIST_COLOR_OPTICAL_OFFSET, device=dev)
        self.visible_share = torch.zeros((), device=dev)
        # running sums for :func:`marker_stats`: steps, in view, valid, steps within 10 cm, in view within 10 cm
        self.stat_sums = torch.zeros(5, device=dev)
        # delayed truth: e^B 3, rate 3, yaw (sin, cos) 2, camera-to-drone line in the base frame 3, TCP quat in base 4,
        # marker seen 1, marker seen in the realistic view 1
        self.line = DelayLine(n, 17, max_delay / self.dt, dev)
        self.realistic = p["realistic"]
        assert self.realistic in ("off", "student", "all"), self.realistic
        self.detect_u = torch.zeros(n, device=dev)
        self.bias_k = torch.zeros(n, device=dev)
        self.s_artificial = torch.zeros(n, dtype=torch.bool, device=dev)
        self._blur_prev = torch.zeros(n, 3, device=dev)  # marker u / fx, v / fy, depth on the previous frame
        self._blur_has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self.blur_speed = torch.zeros(n, device=dev)  # equivalent lateral image speed now [m/s] (blur probe on)
        if self.realistic != "off":
            import numpy as np

            from drone_grasp_rl.assets.grippers import GRIPPER_JOINT_NAME

            path = __import__("pathlib").Path(p["view_finger_mask"])
            fm = np.load(path if path.is_absolute() else FINGER_MASK_DIR / path)
            self._fm_q = torch.tensor(fm["openings"], device=dev, dtype=torch.float32)
            self._fm_depth = torch.tensor(fm["depth"].astype(np.float32), device=dev)  # (K, H, W), 0 = no finger
            self._fm_scale = self._fm_depth.shape[2] / self._intr[4]
            self._grip = robot.joint_names.index(GRIPPER_JOINT_NAME)
            w_c, h_c = marker.corner_lengths()
            f = (marker.size + (marker.paper - marker.size) / 2) / marker.size  # black square plus half the quiet zone
            g = torch.tensor([-1.0, 0.0, 1.0], device=dev)
            gx, gy = torch.meshgrid(g * h_c / 2 * f, g * w_c / 2 * f, indexing="ij")
            self._marker_grid = self._marker_pos + torch.stack(
                [gx.flatten(), gy.flatten(), torch.zeros(9, device=dev)], -1
            )  # (9, 3) drone body frame
        self.drops = Dropouts(n, dev)
        self.delay = torch.zeros(n, device=dev)
        self.scale = torch.ones(n, device=dev)
        self.calib_pos = torch.zeros(n, 3, device=dev)
        self.calib_rot = torch.zeros(n, 3, device=dev)
        self.vel_noise = torch.zeros(n, device=dev)
        self.yaw_noise = torch.zeros(n, device=dev)
        self.yaw_offset = torch.zeros(n, device=dev)
        self.drop_prob = torch.zeros(n, device=dev)
        self.held = torch.zeros(n, 11, device=dev)  # e^B, e^T, rate, yaw sin/cos
        self.age = torch.zeros(n, device=dev)
        # student-only losses (out_student; off unless student_drop_prob > 0)
        self.s_drops = Dropouts(n, dev)
        self.s_drop_prob = torch.zeros(n, device=dev)
        self.s_held = torch.zeros(n, 11, device=dev)
        self.s_age = torch.zeros(n, device=dev)
        self.s_black = torch.zeros(n, dtype=torch.bool, device=dev)
        self.occluded = torch.zeros(n, dtype=torch.bool, device=dev)  # view_occlude_dist probe, sticky per episode
        self.out_student: torch.Tensor | None = None
        # evaluation-time forced marker loss: no estimate while start <= episode time < end [s] (never by default)
        self.forced_loss = torch.full((n, 2), math.inf, device=dev)
        self.reset()

    def reset(self, env_ids=None):
        p = self.p
        ids = self._ids(env_ids)
        k, dev = len(ids), self.device
        self.delay[ids] = _uniform(*p["delay"], k, dev) / self.dt
        self.scale[ids] = _uniform(*p["noise_scale"], k, dev)
        self.calib_pos[ids] = p["calib_pos"] * torch.randn(k, 3, device=dev)
        self.calib_rot[ids] = p["calib_rot"] * torch.randn(k, 3, device=dev)
        self.vel_noise[ids] = _uniform(*p["vel_noise"], k, dev)
        self.yaw_noise[ids] = _uniform(*p["yaw_noise"], k, dev)
        self.yaw_offset[ids] = p["yaw_offset"] * torch.randn(k, device=dev)
        self.drop_prob[ids] = _uniform(*p["drop_prob"], k, dev)
        self.line.reset(ids)
        self.drops.reset(ids)
        self.held[ids] = 0.0
        self.age[ids] = 0.0
        self.occluded[ids] = False
        if p["student_drop_prob"][1] > 0.0 or p["student_blackout_prob"] > 0.0:
            self.s_drop_prob[ids] = _uniform(*p["student_drop_prob"], k, dev)
            self.s_drops.reset(ids)
            self.s_held[ids] = 0.0
            self.s_age[ids] = 0.0
            if p["student_blackout_prob"] > 0.0:
                self.s_black[ids] = torch.rand(k, device=dev) < p["student_blackout_prob"]
        if self.realistic != "off":
            self.detect_u[ids] = torch.rand(k, device=dev)
            self.bias_k[ids] = torch.randn(k, device=dev)
            self.s_held[ids] = 0.0
            self.s_age[ids] = 0.0
            self.s_artificial[ids] = False
        self._blur_has_prev[ids] = False
        self._invalidate()

    def marker_view(self) -> tuple[torch.Tensor, ...]:
        """Marker as the camera sees it now: depth along the optical axis [m], pixel center (u, v), half the black
        square [px], cosine between the marker normal and the direction to the camera; each (N,)."""
        fx, fy, cx, cy = self._intr[:4]
        cam = self._robot.data.body_link_pose_w.torch[:, self._cam]
        cq = cam[:, 3:7]
        center = cam[:, :3] + math_utils.quat_apply(cq, self._optical.expand(cq.shape[0], 3))
        dq = self._drone.data.root_quat_w.torch
        marker = self._drone.data.root_pos_w.torch + math_utils.quat_apply(dq, self._marker_pos.expand(dq.shape[0], 3))
        v = math_utils.quat_apply_inverse(cq, marker - center)  # camera_link axes
        z = v[:, 0].clamp(min=1e-4)
        u_px = cx - fx * v[:, 1] / z
        v_px = cy - fy * v[:, 2] / z
        normal = math_utils.quat_apply(dq, torch.tensor([0.0, 0.0, -1.0], device=dq.device).expand(dq.shape[0], 3))
        to_cam = torch.nn.functional.normalize(center - marker, dim=-1)
        return v[:, 0], u_px, v_px, fx * self._marker_half / z, (normal * to_cam).sum(-1)

    def marker_seen(self) -> torch.Tensor:
        """The camera sees the marker now (view geometry of the class docstring), (N,) bool."""
        p = self.p
        w, h = self._intr[4:]
        depth, u_px, v_px, half, cos = self.marker_view()
        half = half + p["view_margin_px"]
        in_image = (u_px - half >= 0) & (u_px + half <= w) & (v_px - half >= 0) & (v_px + half <= h)
        in_range = (depth >= p["view_depth"][0]) & (depth <= p["view_depth"][1])
        return in_image & in_range & (cos >= math.cos(p["view_max_angle"]))

    def finger_occluded(self) -> torch.Tensor:
        """Realistic view: a finger lies in front of part of the marker now (class docstring), (N,) bool."""
        fx, fy, cx, cy = self._intr[:4]
        cam = self._robot.data.body_link_pose_w.torch[:, self._cam]
        cq = cam[:, 3:7]
        n = cq.shape[0]
        center = cam[:, :3] + math_utils.quat_apply(cq, self._optical.expand(n, 3))
        dq = self._drone.data.root_quat_w.torch
        pts = self._drone.data.root_pos_w.torch[:, None] + math_utils.quat_apply(
            dq[:, None].expand(n, 9, 4), self._marker_grid.expand(n, 9, 3)
        )
        v = math_utils.quat_apply_inverse(cq[:, None].expand(n, 9, 4), pts - center[:, None])
        z = v[..., 0].clamp(min=1e-4)
        s = self._fm_scale
        iu = ((cx - fx * v[..., 1] / z) * s).floor().long()
        iv = ((cy - fy * v[..., 2] / z) * s).floor().long()
        _, hm, wm = self._fm_depth.shape
        inside = (iu >= 0) & (iu < wm) & (iv >= 0) & (iv < hm)
        q = self._robot.data.joint_pos.torch[:, self._grip]
        k = (self._fm_q[None] - q[:, None]).abs().argmin(dim=1)
        d = self._fm_depth[k[:, None].expand(n, 9), iv.clamp(0, hm - 1), iu.clamp(0, wm - 1)]
        return (inside & (d > 0.0) & (d < z)).any(dim=1)

    def _truth(self, env: ManagerBasedEnv, action_name: str, judge_term: str) -> torch.Tensor:
        j = get_judge(env, judge_term)
        arm: TcpIncrementAction = env.action_manager.get_term(action_name)
        _, bq = arm.base_pose_w()
        tcp_w, tcp_q = j.tcp_pose_w()
        e_b = math_utils.quat_apply_inverse(bq, j.grasp_point_w() - tcp_w)
        # rate of e^B as seen from the moving base frame (what differencing marker + FK estimates gives)
        w_b = math_utils.quat_apply_inverse(bq, self._robot.data.body_link_ang_vel_w.torch[:, arm._base_body])
        rate = math_utils.quat_apply_inverse(bq, j.relative_velocity_w()) - torch.linalg.cross(w_b, e_b, dim=-1)
        qd = math_utils.quat_mul(math_utils.quat_conjugate(bq), self._drone.data.root_quat_w.torch)
        yaw = math_utils.euler_xyz_from_quat(qd)[2]
        cam_w = self._robot.data.body_link_pose_w.torch[:, self._cam, :3]
        los = math_utils.quat_apply_inverse(bq, self._drone.data.root_pos_w.torch - cam_w)
        tcp_qb = math_utils.quat_mul(math_utils.quat_conjugate(bq), tcp_q)
        seen = self.marker_seen()
        if self.p["view_occlude_dist"] > 0.0:
            self.occluded |= e_b.norm(dim=-1) < self.p["view_occlude_dist"]
            seen = seen & ~self.occluded
        if self.realistic != "off":
            depth, u_px, v_px = self.marker_view()[:3]
            detect = _piecewise(depth, self.p["view_detect"]) > self.detect_u
            if self.p["view_blur"] is not None:
                img = torch.stack([u_px / self._intr[0], v_px / self._intr[1], depth], dim=-1)
                prev = self._blur_prev
                speed = torch.hypot(img[:, 0] - prev[:, 0], img[:, 1] - prev[:, 1]) * 0.5 * (img[:, 2] + prev[:, 2])
                speed = torch.where(self._blur_has_prev, speed / self.dt, torch.zeros_like(speed))
                self.blur_speed = speed
                table = self.p["view_blur"]
                table = VIEW_BLURS[table] if isinstance(table, str) else table
                p_det = _step_table(speed * self.p["view_blur_exposure"], table)
                detect = detect & (torch.rand_like(p_det) < p_det)
                self._blur_prev = img
                self._blur_has_prev[:] = True
            seen_r = (seen & detect & ~self.finger_occluded()).float()[:, None]
        else:
            seen_r = seen.float()[:, None]
        seen = seen.float()[:, None]
        near = (e_b.norm(dim=-1, keepdim=True) < 0.10).float()
        self.stat_sums[0] += seen.shape[0]
        self.stat_sums[1] += seen.sum()
        self.stat_sums[3] += near.sum()
        self.stat_sums[4] += (seen * near).sum()
        return torch.cat(
            [e_b, rate, torch.sin(yaw)[:, None], torch.cos(yaw)[:, None], los, tcp_qb, seen, seen_r], dim=-1
        )

    def __call__(
        self,
        env: ManagerBasedEnv,
        delay: tuple[float, float] = (0.033, 0.080),
        noise_scale: tuple[float, float] = (0.5, 1.5),
        sigma_lat: tuple[float, float] = (0.0005, 0.003),
        sigma_los: tuple[float, float] = (0.001, 0.015),
        calib_pos: float = 0.002,
        calib_rot: float = math.radians(0.3),
        vel_noise: tuple[float, float] = (0.01, 0.03),
        vel_noise_r: float = 0.03,
        yaw_noise: tuple[float, float] = (math.radians(0.5), math.radians(2.0)),
        yaw_offset: float = math.radians(1.0),
        drop_prob: tuple[float, float] = (0.0, 0.01),
        drop_steps: tuple[int, int] = (1, 10),
        student_drop_prob: tuple[float, float] = (0.0, 0.0),
        student_drop_steps: tuple[int, int] = (10, 45),
        student_drop_min_dist: float = 0.0,
        student_blackout_prob: float = 0.0,
        student_blackout_where: str = "far",
        max_age: float = 1.0,
        zero_rate: bool = False,
        camera: str = "d456",
        drone_marker: str = "spry_plus",
        view_depth: tuple[float, float] = (0.08, 1.5),
        view_max_angle: float = math.radians(70.0),
        view_margin_px: float = 2.0,
        view_occlude_dist: float = 0.0,
        realistic: str = "off",
        view_finger_mask: str = "wrist_finger_depth_rh_p12_d456.npz",
        view_detect: tuple[tuple[float, float], ...] = VIEW_DETECT_1280,
        view_bias: tuple[tuple[float, float], ...] = VIEW_BIAS_1280,
        view_blur: str | tuple[tuple[float, float], ...] | None = None,
        view_blur_exposure: float = 1.0,
        action_name: str = "arm_action",
        gripper_action: str = "gripper_action",
        judge_term: str = "grasp_success",
        camera_body: str = "wrist_camera",
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        drone_cfg: SceneEntityCfg = SceneEntityCfg("drone"),
    ) -> torch.Tensor:
        if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
            return torch.zeros(env.num_envs, DRONE_ESTIMATE_DIM, device=env.device)
        if not self._fresh(env):
            return self.out
        n, dev = env.num_envs, env.device
        truth = self._truth(env, action_name, judge_term)
        self.line.push(truth)
        x = self.line.read(self.delay)
        e_b, rate, yaw_sc, los, tcp_qb, seen = x[:, :3], x[:, 3:6], x[:, 6:8], x[:, 8:11], x[:, 11:15], x[:, 15]
        seen_r = x[:, 16]
        tcp_qb = torch.nn.functional.normalize(tcp_qb, dim=-1)
        # white noise across / along the camera-to-drone line, scaled per episode
        r = los.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        u = los / r
        s_lat = self.scale[:, None] * (sigma_lat[0] + sigma_lat[1] * r)
        s_los = self.scale[:, None] * (sigma_los[0] + sigma_los[1] * r)
        xi = torch.randn(n, 3, device=dev)
        noise = s_lat * (xi - (xi * u).sum(-1, keepdim=True) * u) + s_los * torch.randn(n, 1, device=dev) * u
        # hand-eye calibration: offset and small rotation of the camera-to-drone vector, fixed in the TCP frame
        calib = math_utils.quat_apply(tcp_qb, self.calib_pos) + torch.linalg.cross(
            math_utils.quat_apply(tcp_qb, self.calib_rot), los, dim=-1
        )
        e_b = e_b + noise + calib
        e_t = math_utils.quat_apply_inverse(tcp_qb, e_b)
        rate = rate + (self.vel_noise[:, None] + vel_noise_r * r) * torch.randn(n, 3, device=dev)
        yaw = torch.atan2(yaw_sc[:, 0], yaw_sc[:, 1]) + self.yaw_offset + self.yaw_noise * torch.randn(n, device=dev)
        meas = torch.cat([e_b, e_t, rate, torch.sin(2.0 * yaw)[:, None], torch.cos(2.0 * yaw)[:, None]], dim=-1)
        meas_r = meas
        if self.realistic != "off":  # pose bias along the line of sight, per episode, growing with the distance
            e_b_r = e_b + (self.bias_k[:, None] * _piecewise(r, view_bias) / 0.6745) * u
            meas_r = torch.cat([e_b_r, math_utils.quat_apply_inverse(tcp_qb, e_b_r), meas[:, 6:]], dim=-1)
            if self.realistic == "all":
                meas, seen = meas_r, seen_r

        first = env.episode_length_buf == 0
        ok = self.drops.step(self.drop_prob, drop_steps) & ~first
        t_ep = env.episode_length_buf.float() * env.step_dt
        ok &= ~((t_ep >= self.forced_loss[:, 0]) & (t_ep < self.forced_loss[:, 1]))
        valid = (seen > 0.5) & ok
        self.visible_share = (seen > 0.5).float().mean()
        self.stat_sums[2] += valid.sum()
        self.held = torch.where(valid[:, None], meas, torch.where(first[:, None], torch.zeros_like(meas), self.held))
        self.age = torch.where(valid, self.delay * self.dt, torch.where(first, 0.0, self.age + self.dt))
        self.line.count.masked_fill_(first, 0)  # the reset step's sample may predate the reset
        self.out = self._assemble(self.held, valid, self.age, max_age, zero_rate)
        s_drops_on = student_drop_prob[1] > 0.0 or student_blackout_prob > 0.0
        if s_drops_on or self.realistic == "student":
            s_ok = torch.ones(n, dtype=torch.bool, device=dev)
            if s_drops_on:
                s_ok = self.s_drops.step(self.s_drop_prob, student_drop_steps)
                near = truth[:, :3].norm(dim=-1) < student_drop_min_dist  # all False at 0
                if student_drop_min_dist > 0.0:  # only in the ordinary phase: near the drone the loss ends
                    self.s_drops.left.masked_fill_(near, 0)
                    s_ok = s_ok | near
                if student_blackout_where == "near":  # the final approach: within the distance, before the close
                    closing = env.action_manager.get_term(gripper_action).closing.bool()
                    s_ok = s_ok & ~(self.s_black & near & ~closing)
                else:
                    s_ok = s_ok & ~(self.s_black & ~near)
            self.s_artificial = ~s_ok
            # off / all: seen_r is the seen above, so this is valid & s_ok; "student": the realistic view
            s_valid = (seen_r > 0.5) & ok & s_ok
            self.s_held = torch.where(
                s_valid[:, None], meas_r, torch.where(first[:, None], torch.zeros_like(meas), self.s_held)
            )
            self.s_age = torch.where(s_valid, self.delay * self.dt, torch.where(first, 0.0, self.s_age + self.dt))
            self.out_student = self._assemble(self.s_held, s_valid, self.s_age, max_age, zero_rate)
        else:
            self.out_student = self.out
        return self.out

    @staticmethod
    def _assemble(held, valid, age, max_age, zero_rate) -> torch.Tensor:
        """(N, 13) in the order e^B, e^T, rate, valid, age, yaw sin/cos."""
        out = torch.cat([held, valid.float()[:, None], age.clamp(max=max_age)[:, None]], dim=-1)
        out = torch.cat([out[:, :9], out[:, 11:13], out[:, 9:11]], dim=-1)
        if zero_rate:  # teacher ablation 'drone velocity': the rate of e^B is not given
            out[:, 6:9] = 0.0
        return out


def marker_stats(
    env: ManagerBasedRLEnv, env_ids, group: str = "policy", term: str = "drone"
) -> dict[str, torch.Tensor]:
    """Curriculum-manager logger (changes nothing): share of steps since the last call with the marker in the camera
    view, with a valid estimate, and in view while the TCP is within 10 cm of the grasp point (where the teacher must
    keep the drone in view or approach on held values)."""
    om = env.observation_manager
    est = om._group_obs_term_cfgs[group][om.active_terms[group].index(term)].func
    s = est.stat_sums
    out = {
        "in_view": s[1] / s[0].clamp(min=1.0),
        "valid": s[2] / s[0].clamp(min=1.0),
        "in_view_near": s[4] / s[3].clamp(min=1.0),
        "near_share": s[3] / s[0].clamp(min=1.0),
    }
    s.zero_()
    return out


def imu_hp_kernels(dt: float, cutoff_hz: float, seconds: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FIR taps (M,) of the L2 heave / yaw estimate (:class:`base_measurement` ``l2_imu``), newest sample first.

    The estimate is a third-order high-pass ``H(s) = s^3 / (s + w)^3`` (``w = 2 pi cutoff_hz``) of the double integral
    of the gravity-free vertical acceleration (heave) and of the integral of the yaw rate (yaw), as a ship's motion
    reference unit (MRU) computes heave. On the true signal this is ``x - r * x`` with
    ``r(t) = exp(-w t) (3 w - 3 w^2 t + w^3 t^2 / 2)`` (taps scaled to sum 1: a constant gives exactly 0); the sensor
    errors pass through ``s / (s + w)^3`` (acceleration -> position, ``g2``) and ``s^2 / (s + w)^3`` (rate -> angle,
    ``g1``). Constant biases give 0 once the filter has settled (a real unit runs continuously).
    Returns r, g2, g1, each already multiplied by ``dt``.
    """
    w = 2.0 * math.pi * cutoff_hz
    t = torch.arange(int(round(seconds / dt)), dtype=torch.float64) * dt
    e = torch.exp(-w * t)
    r = e * (3 * w - 3 * w**2 * t + 0.5 * w**3 * t**2) * dt
    r[0] *= 0.5  # trapezoid
    r = r / r.sum()
    g2 = e * (t - 0.5 * w * t**2) * dt
    g1 = e * (1.0 - 2.0 * w * t + 0.5 * w**2 * t**2) * dt
    return r.float(), g2.float(), g1.float()


class base_measurement(_SteppedTerm):
    """Base state as the actor gets it, (N, 14): gravity direction in the arm base frame (3), yaw from the rest
    pose (1), position from the rest pose in the rest frame (3), its velocity (3), angular velocity in the base frame
    (3), sensor mode (1: 0 = L1, 1 = L2).

    L1 (motion capture), per episode: delay ``U(mocap_delay)`` [s], white noise ``U(mocap_pos_noise)`` [m] and
    ``U(mocap_rot_noise)`` [rad], calibration offset ``N(0, mocap_calib_pos)`` / ``N(0, mocap_calib_rot)``, short
    occlusions (``mocap_drop_prob``, ``mocap_drop_steps``) holding the last pose. The velocity is the difference of
    the measured positions, as a motion capture SDK gives it.
    L2 (IMU/AHRS): attitude from the AHRS model (turn-on bias, Gauss-Markov drift, white noise; ``ahrs_model``),
    delay ``U(imu_delay)``; yaw, position and velocity are unknown (0). With ``l2_imu`` (v2_plan "L2 베이스 추정",
    2026-12-25) heave and yaw come from the IMU as a ship's motion reference unit gives them: a third-order high-pass
    at ``imu_hp_hz`` of the integrated acceleration / yaw rate (:func:`imu_hp_kernels`), with the white noise of the
    ``imu_model`` accelerometer and gyro (per policy-step sample) through the same integration; the heave velocity is
    the difference of the estimate. Surge and sway stay unknown (0): a 0.05 deg tilt error already leaks 0.009 m/s^2
    of gravity into them, more than the base's horizontal acceleration (offline bench: errors 3-30x their size). Bench
    (C1 / C2 / C3 sines, 0.05 Hz): heave error 0.63 / 0.37 / 0.31 of the heave's RMS (0.8-1.1 cm), yaw 0.49 / 0.34 /
    0.28 (0.2-0.3 deg). The filter history before the episode is the commanded past (warm start), as for the
    predictor.
    Both: angular velocity from the IMU gyro (``imu_model``, turn-on bias per episode), delay ``U(imu_delay)``.
    The level is L2 with probability ``l2_prob`` (eval: 0 or 1).
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        p = self.p
        n, dev = env.num_envs, env.device
        self.dt = env.step_dt
        self._arm: TcpIncrementAction = env.action_manager.get_term(p["action_name"])
        # rest pose: the managers are built after the first reset with the platform at rest
        pos, q = self._arm.base_pose_w()
        self.p_rest = pos.clone()
        self.q_rest = math_utils.yaw_quat(q).clone()
        self.ahrs = AhrsAttitudeNoise(n, dev, p["ahrs_model"])
        self.gyro = GzImuNoise(n, dev, p["imu_model"])
        max_delay = max(p["mocap_delay"][1], p["imu_delay"][1])
        self.line = DelayLine(n, 10, max_delay / self.dt, dev)  # position 3 (rest frame), quat 4, gyro 3
        self.drops = Dropouts(n, dev)
        self.l2 = torch.zeros(n, dtype=torch.bool, device=dev)
        self.mocap_delay = torch.zeros(n, device=dev)
        self.imu_delay = torch.zeros(n, device=dev)
        self.pos_noise = torch.zeros(n, device=dev)
        self.rot_noise = torch.zeros(n, device=dev)
        self.calib_pos = torch.zeros(n, 3, device=dev)
        self.calib_rot = torch.zeros(n, 3, device=dev)
        self.drop_prob = torch.zeros(n, device=dev)
        self.held = torch.zeros(n, 7, device=dev)  # L1 position 3 + quat 4
        self.q_ahrs = torch.zeros(n, 4, device=dev)  # L2 attitude in the rest frame (the predictor reads it)
        self.q_ahrs[:, 3] = 1.0
        self.has_pose = torch.zeros(n, dtype=torch.bool, device=dev)
        self.prev_pos = torch.zeros(n, 3, device=dev)
        self.vel = torch.zeros(n, 3, device=dev)
        # L2 heave / yaw from the IMU (l2_imu): true-channel and white-noise histories, newest last
        self.l2_imu = bool(p["l2_imu"])
        self.l2_est = torch.zeros(n, 2, device=dev)  # heave [m], yaw [rad] (the predictor reads it)
        self.l2_vz = torch.zeros(n, device=dev)
        if self.l2_imu:
            r, g2, g1 = imu_hp_kernels(self.dt, p["imu_hp_hz"], p["imu_hp_seconds"])
            spec = IMU_NOISE_MODELS[p["imu_model"]]
            self.hp_m = r.numel()
            self.hp_extra = int(round(p["imu_hp_history"] / self.dt))  # older estimates for the predictor's history
            length = self.hp_m + self.hp_extra
            self.hp_r = r.flip(0).to(dev)  # oldest first, as the buffers
            self.hp_g = torch.stack([g2 * spec["accel"]["stddev"], g1 * spec["gyro"]["stddev"]]).flip(1).to(dev)
            self.hp_x = torch.zeros(n, 2, length, device=dev)
            self.hp_w = torch.zeros(n, 2, length, device=dev)
            self.hp_need_fill = torch.ones(n, dtype=torch.bool, device=dev)
        self.reset()

    def reset(self, env_ids=None):
        p = self.p
        ids = self._ids(env_ids)
        k, dev = len(ids), self.device
        self.l2[ids] = torch.rand(k, device=dev) < p["l2_prob"]
        self.mocap_delay[ids] = _uniform(*p["mocap_delay"], k, dev) / self.dt
        self.imu_delay[ids] = _uniform(*p["imu_delay"], k, dev) / self.dt
        self.pos_noise[ids] = _uniform(*p["mocap_pos_noise"], k, dev)
        self.rot_noise[ids] = _uniform(*p["mocap_rot_noise"], k, dev)
        self.calib_pos[ids] = p["mocap_calib_pos"] * torch.randn(k, 3, device=dev)
        self.calib_rot[ids] = p["mocap_calib_rot"] * torch.randn(k, 3, device=dev)
        self.drop_prob[ids] = _uniform(*p["mocap_drop_prob"], k, dev)
        self.ahrs.reset_bias(ids)
        self.gyro.reset_bias(ids)
        self.line.reset(ids)
        self.drops.reset(ids)
        self.held[ids] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device=dev)  # rest pose
        self.has_pose[ids] = False
        self.prev_pos[ids] = 0.0
        self.vel[ids] = 0.0
        self.l2_est[ids] = 0.0
        self.l2_vz[ids] = 0.0
        if self.l2_imu:
            self.hp_need_fill[ids] = True  # the episode's motion is drawn after the observation reset
        self._invalidate()

    def _hp_fill(self, env: ManagerBasedEnv, ids: torch.Tensor, motion_term: str) -> None:
        """Histories of the new episodes: the commanded heave and yaw of the past (warm start) or rest, new noise."""
        k, length = ids.numel(), self.hp_x.shape[2]
        x = torch.zeros(k, 2, length, device=self.device)
        motion = env.action_manager._terms.get(motion_term)
        if motion is not None and getattr(motion.cfg, "warm_start", False):
            t = motion.time[ids][:, None] - self.imu_delay[ids][:, None] * self.dt
            t = t - self.dt * torch.arange(length - 1, -1, -1, device=self.device)
            past = motion.motion.past_pose(ids, t) * motion.amplitude_scale  # (k, 6, L)
            x = past[:, [2, 5]]
        self.hp_x[ids] = x
        self.hp_w[ids] = torch.randn(k, 2, length, device=self.device)

    def l2_history(self, ids: torch.Tensor, length: int) -> torch.Tensor:
        """L2 heave and yaw estimates (k, 2, length) of the last ``length`` steps, oldest first (the predictor's
        history at an episode start); ``length`` up to ``imu_hp_history`` / dt + 1."""
        assert self.l2_imu and length <= self.hp_extra + 1, length
        x, w = self.hp_x[ids], self.hp_w[ids]
        x = x[:, :, -(self.hp_m + length - 1) :]
        w = w[:, :, -(self.hp_m + length - 1) :]
        r = self.hp_r.expand(2, 1, -1)
        est = x[:, :, self.hp_m - 1 :] - torch.nn.functional.conv1d(x, r, groups=2)
        return est + torch.nn.functional.conv1d(w, self.hp_g[:, None], groups=2)

    @staticmethod
    def _gravity(q: torch.Tensor) -> torch.Tensor:
        return math_utils.quat_apply_inverse(q, torch.tensor([0.0, 0.0, -1.0], device=q.device).expand(q.shape[0], 3))

    def __call__(
        self,
        env: ManagerBasedEnv,
        l2_prob: float = 0.5,
        mocap_delay: tuple[float, float] = (0.005, 0.025),
        mocap_pos_noise: tuple[float, float] = (0.0002, 0.001),
        mocap_rot_noise: tuple[float, float] = (math.radians(0.02), math.radians(0.1)),
        mocap_calib_pos: float = 0.002,
        mocap_calib_rot: float = math.radians(0.2),
        mocap_drop_prob: tuple[float, float] = (0.0, 0.01),
        mocap_drop_steps: tuple[int, int] = (1, 6),
        imu_delay: tuple[float, float] = (0.005, 0.020),
        ahrs_model: str = "ahrs",
        imu_model: str = "gazebo",
        action_name: str = "arm_action",
        l2_imu: bool = False,
        imu_hp_hz: float = 0.05,
        imu_hp_seconds: float = 32.0,
        imu_hp_history: float = 9.0,
        motion_term: str = "base_motion",
    ) -> torch.Tensor:
        if not self._fresh(env):
            return self.out
        n, dev = env.num_envs, env.device
        pos, q = self._arm.base_pose_w()
        w = math_utils.quat_apply_inverse(q, self._arm._asset.data.body_link_ang_vel_w.torch[:, self._arm._base_body])
        p_rest = math_utils.quat_apply_inverse(self.q_rest, pos - self.p_rest)
        q_rest = math_utils.quat_mul(math_utils.quat_conjugate(self.q_rest), q)
        self.line.push(torch.cat([p_rest, q_rest, w], dim=-1))

        # L1: motion capture pose
        x = self.line.read(self.mocap_delay)
        q_m = math_utils.quat_mul(
            torch.nn.functional.normalize(x[:, 3:7], dim=-1),
            _small_rotation(self.calib_rot + self.rot_noise[:, None] * torch.randn(n, 3, device=dev)),
        )
        p_m = x[:, :3] + self.calib_pos + self.pos_noise[:, None] * torch.randn(n, 3, device=dev)
        first = env.episode_length_buf == 0
        seen = self.drops.step(self.drop_prob, mocap_drop_steps) & ~first
        meas = torch.cat([p_m, q_m], dim=-1)
        # first pose of the episode: no velocity yet (prev = current); before it the rest pose stands in
        start = seen & ~self.has_pose
        self.prev_pos = torch.where(start[:, None], p_m, self.prev_pos)
        self.vel = torch.where(seen[:, None], (p_m - self.prev_pos) / self.dt, self.vel)
        self.prev_pos = torch.where(seen[:, None], p_m, self.prev_pos)
        self.held = torch.where(seen[:, None], meas, self.held)
        self.has_pose |= seen
        l1_q = self.held[:, 3:7]
        l1_yaw = math_utils.wrap_to_pi(math_utils.euler_xyz_from_quat(l1_q)[2])

        # L2: AHRS attitude (the noise processes advance for every env), gyro for both levels
        y = self.line.read(self.imu_delay)
        q_imu = torch.nn.functional.normalize(y[:, 3:7], dim=-1)
        q_ahrs = self.ahrs(math_utils.quat_mul(self.q_rest, q_imu), self.dt)
        q_ahrs = math_utils.quat_mul(math_utils.quat_conjugate(self.q_rest), q_ahrs)
        self.q_ahrs = q_ahrs
        gyro = self.gyro(torch.cat([y[:, 7:10], torch.zeros(n, 3, device=dev)], dim=-1), self.dt)[:, :3]

        zeros3 = torch.zeros(n, 3, device=dev)
        l2_yaw = torch.zeros(n, 1, device=dev)
        l2_pos, l2_vel = zeros3, zeros3
        if self.l2_imu:
            fill = self.hp_need_fill & first
            if bool(fill.any()):
                self._hp_fill(env, fill.nonzero()[:, 0], motion_term)
                self.hp_need_fill &= ~fill
            yaw_now = math_utils.wrap_to_pi(math_utils.euler_xyz_from_quat(q_imu)[2])
            x_now = torch.stack([y[:, 2], yaw_now], dim=-1)
            # the first step's sample is already the history's newest (filled up to now)
            self.hp_x = torch.where(
                first[:, None, None], self.hp_x, torch.cat([self.hp_x[:, :, 1:], x_now[..., None]], 2)
            )
            w_now = torch.randn(n, 2, 1, device=dev)
            self.hp_w = torch.where(first[:, None, None], self.hp_w, torch.cat([self.hp_w[:, :, 1:], w_now], 2))
            xs, ws = self.hp_x[:, :, -self.hp_m :], self.hp_w[:, :, -self.hp_m :]
            est = xs[:, :, -1] - (xs * self.hp_r).sum(-1) + (ws * self.hp_g).sum(-1)
            self.l2_vz = torch.where(first, 0.0, (est[:, 0] - self.l2_est[:, 0]) / self.dt)
            self.l2_est = est
            l2_yaw = est[:, 1:2]
            l2_pos = torch.cat([torch.zeros(n, 2, device=dev), est[:, :1]], dim=-1)
            l2_vel = torch.cat([torch.zeros(n, 2, device=dev), self.l2_vz[:, None]], dim=-1)

        l2 = self.l2[:, None]
        grav = torch.where(l2, self._gravity(q_ahrs), self._gravity(l1_q))
        self.out = torch.cat(
            [
                grav,
                torch.where(l2, l2_yaw, l1_yaw[:, None]),
                torch.where(l2, l2_pos, self.held[:, :3]),
                torch.where(l2, l2_vel, self.vel),
                gyro,
                self.l2.float()[:, None],
            ],
            dim=-1,
        )
        self.line.count.masked_fill_(first, 0)  # the reset step's sample may predate the reset
        keep = torch.ones(BASE_MEASUREMENT_DIM, dtype=torch.bool, device=dev)
        keep[-1] = False  # the mode flag stays on the first step
        self.out = torch.where(first[:, None] & keep, 0.0, self.out)
        return self.out


class base_history(_SteppedTerm):
    """Past base measurements for the actor (teacher experiment 'base history', user request 2026-12-25): the
    ``base_term`` measurement of the same group (:class:`base_measurement`, 14) over the last ``seconds``, one sample
    every ``stride`` policy steps, oldest first and ending with the newest, flattened, (N, k x 14) with
    ``k = round(seconds / (stride x step_dt))``. At an episode start the window is filled with that step's measurement
    (zero except the sensor mode, as the measurement is on its first step), so the first ``seconds`` show no motion.
    Must come after ``base_term`` in the group (it reads that term's output of this step)."""

    def __call__(
        self, env: ManagerBasedEnv, seconds: float = 2.0, stride: int = 3, base_term: str = "base"
    ) -> torch.Tensor:
        n = env.num_envs
        k = max(1, round(seconds / (stride * env.step_dt)))
        if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
            return torch.zeros(n, k * BASE_MEASUREMENT_DIM, device=env.device)
        if not self._fresh(env):
            return self.out
        b = _sensor_term(env, base_term).out
        length = (k - 1) * stride + 1
        if getattr(self, "buf", None) is None:
            self.buf = b[:, None].repeat(1, length, 1)
        first = env.episode_length_buf == 0
        self.buf = torch.cat([self.buf[:, 1:], b[:, None]], dim=1)
        self.buf = torch.where(first[:, None, None], b[:, None].expand_as(self.buf), self.buf)
        self.out = self.buf[:, ::stride].flatten(1)
        return self.out


def _sensor_term(env: ManagerBasedEnv, name: str, group: str = "policy"):
    om = env.observation_manager
    if name not in om.active_terms[group] and "predictor" in om.active_terms:
        group = "predictor"  # student of the teacher without the predictor slot (env_cfg.use_student)
    return om._group_obs_term_cfgs[group][om.active_terms[group].index(name)].func


def measurement_params(
    env: ManagerBasedEnv, drone_term: str = "drone", base_term: str = "base", group: str = "policy"
) -> torch.Tensor:
    """Critic: the episode's drawn measurement errors (design: "에피소드 랜덤화 값"), (N, 6): marker delay [s],
    marker noise scale, marker loss probability, motion capture delay [s], IMU delay [s], level L2."""
    if not hasattr(env, "observation_manager"):  # shape probe while the managers are built
        return torch.zeros(env.num_envs, 6, device=env.device)
    d: drone_estimate = _sensor_term(env, drone_term, group)
    b: base_measurement = _sensor_term(env, base_term, group)
    return torch.stack(
        [
            d.delay * d.dt,
            d.scale,
            d.drop_prob,
            b.mocap_delay * b.dt,
            b.imu_delay * b.dt,
            b.l2.float(),
        ],
        dim=-1,
    )
