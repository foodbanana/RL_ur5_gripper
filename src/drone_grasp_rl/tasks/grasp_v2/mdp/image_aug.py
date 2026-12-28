"""Student image augmentation (design: noise, visual randomization and occlusion "증류부터(student만)", Step 2b):
the drone and the gripper stay as rendered, the rest of the scene is replaced, then the whole image is perturbed.

:class:`wrist_rgbd_aug` is the ``student_image`` term. With ``mode="off"`` (default) it returns exactly
:func:`student_obs.wrist_rgbd`, so students trained before keep their input. Otherwise, per episode and env:

- Keep mask: the drone, found from the rendered depth (exact in simulation, also where the D456 reads nothing) inside
  the drone's bounding sphere projected into the image (its pose is known in simulation), plus every pixel closer
  than ``keep_near`` (the gripper fingers, fixed in the wrist view and also in the real image).
- RGB background: one image from a bank of procedural backgrounds (multi-octave color noise, stripes and checkers,
  rectangle clutter, gradients), flipped and shifted per episode. ``mode="heldout"`` draws from a bank built with
  another seed that also contains a family the training bank lacks (random disks), for "unseen background" tests.
- Depth background: the rendered depth, nothing (no return, as walls beyond the range), or a random plane.
- Whole image: brightness, contrast, saturation, per-channel gain and gamma per episode; Gaussian pixel noise and an
  optional 3 x 3 blur per episode; depth noise growing with z^2 and small holes per step; occasional occluding
  rectangles (RGB a random color, depth no return).

``mode="blank"`` is an evaluation probe that removes the image (mid-gray RGB, no depth return), to measure how much
a policy reads the image at all; ``blank_where="far"`` / ``"near"`` removes it only while the true TCP-to-grasp-point
distance is above / within ``blank_dist`` (the ordinary phase / the end of the catch, where the camera shows little
of the drone and the D456 gives no depth closer than its minimum range), else the clean image.

In ``mode="train"`` an episode is augmented with probability ``p_aug`` (the rest stay clean); ``"heldout"`` always
augments. All of it is torch on the simulation device, per env, no rendering change.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from isaaclab.managers import ManagerTermBase, ObservationTermCfg

from drone_grasp_rl.assets.cameras import D456

from .student_obs import STUDENT_DEPTH_MAX


def _t(x):
    return getattr(x, "torch", x)


def _smooth_noise(g: torch.Generator, n: int, h: int, w: int, dev, octaves=(2, 4, 8, 16)) -> torch.Tensor:
    """(n, 1, h, w) multi-octave value noise in [0, 1]."""
    out = torch.zeros(n, 1, h, w, device=dev)
    for k, c in enumerate(octaves):
        grid = torch.rand(n, 1, c, max(2, round(c * w / h)), generator=g, device=dev)
        out += F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False) / 2**k
    lo = out.amin(dim=(2, 3), keepdim=True)
    hi = out.amax(dim=(2, 3), keepdim=True)
    return (out - lo) / (hi - lo).clamp(min=1e-6)


def _colors(g, n, dev):
    return torch.rand(n, 3, 1, 1, generator=g, device=dev)


def make_backgrounds(n: int, h: int, w: int, dev, seed: int, disks: bool = False) -> torch.Tensor:
    """(n, 3, h, w) procedural RGB backgrounds in [0, 1]; families in equal shares (plus disks if ``disks``)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    fams = 5 if disks else 4
    per = [n // fams + (1 if i < n % fams else 0) for i in range(fams)]
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=dev), torch.linspace(-1, 1, w, device=dev) * w / h, indexing="ij"
    )
    out = []
    # 0: color value noise, two colors blended by one noise field plus a colored noise field
    k = per[0]
    a, b = _colors(g, k, dev), _colors(g, k, dev)
    m = _smooth_noise(g, k, h, w, dev)
    out.append(a + (b - a) * m + 0.25 * (_smooth_noise(g, k, h, w, dev, (4, 8)) - 0.5))
    # 1: stripes or checkers at a random angle and frequency, slightly smoothed
    k = per[1]
    ang = torch.rand(k, 1, 1, generator=g, device=dev) * math.pi
    f = 1.0 + 7.0 * torch.rand(k, 1, 1, generator=g, device=dev)
    u = xx * torch.cos(ang) + yy * torch.sin(ang)
    v = -xx * torch.sin(ang) + yy * torch.cos(ang)
    s = (torch.sin(math.pi * f * u) > 0).float()
    chk = torch.rand(k, 1, 1, generator=g, device=dev) < 0.5
    s = torch.where(chk, (s + (torch.sin(math.pi * f * v) > 0).float()) % 2, s).unsqueeze(1)
    a, b = _colors(g, k, dev), _colors(g, k, dev)
    st = a + (b - a) * s
    out.append(F.avg_pool2d(F.pad(st, (1, 1, 1, 1), mode="replicate"), 3, stride=1))
    # 2: rectangle clutter on a gradient
    k = per[2]
    a, b = _colors(g, k, dev), _colors(g, k, dev)
    t = ((yy + 1) / 2).expand(k, 1, h, w)
    img = a + (b - a) * t
    for _ in range(10):
        c = _colors(g, k, dev)
        x0, y0 = (
            torch.rand(k, 1, 1, 1, generator=g, device=dev) * 2 - 1,
            torch.rand(k, 1, 1, 1, generator=g, device=dev) * 2 - 1,
        )
        sx, sy = (
            0.1 + 0.6 * torch.rand(k, 1, 1, 1, generator=g, device=dev),
            0.1 + 0.6 * torch.rand(k, 1, 1, 1, generator=g, device=dev),
        )
        on = torch.rand(k, 1, 1, 1, generator=g, device=dev) < 0.8
        inside = ((xx - x0).abs() < sx) & ((yy - y0).abs() < sy) & on
        img = torch.where(inside, c.expand_as(img), img)
    out.append(img)
    # 3: linear gradient between two colors with mild noise
    k = per[3]
    ang = torch.rand(k, 1, 1, generator=g, device=dev) * 2 * math.pi
    t = ((xx * torch.cos(ang) + yy * torch.sin(ang)) / 2.5 + 0.5).clamp(0, 1).unsqueeze(1)
    a, b = _colors(g, k, dev), _colors(g, k, dev)
    out.append(a + (b - a) * t + 0.05 * torch.randn(k, 3, h, w, generator=g, device=dev))
    if disks:  # 4: random disks (held-out family)
        k = per[4]
        img = _colors(g, k, dev).expand(k, 3, h, w).clone()
        for _ in range(12):
            c = _colors(g, k, dev)
            x0, y0 = (
                torch.rand(k, 1, 1, 1, generator=g, device=dev) * 2.6 - 1.3,
                torch.rand(k, 1, 1, 1, generator=g, device=dev) * 2 - 1,
            )
            r = 0.05 + 0.4 * torch.rand(k, 1, 1, 1, generator=g, device=dev)
            img = torch.where((xx - x0) ** 2 + (yy - y0) ** 2 < r**2, c.expand_as(img), img)
        out.append(img)
    bank = torch.cat(out, 0).clamp(0, 1)
    return bank[torch.randperm(bank.shape[0], generator=g, device=dev)]


def _uniform(lo, hi, shape, dev):
    return lo + (hi - lo) * torch.rand(shape, device=dev)


def drone_in_camera(
    env,
    sensor_name: str = "wrist_cam",
    drone_name: str = "drone",
    robot_name: str = "robot",
    camera_body: str = "wrist_camera",
    drone_center: tuple[float, float, float] = (0.0, 0.0, 0.045),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drone bounding-sphere center in the camera's optical axes (x right, y down, z forward; (N, 3) [m]) and its
    pixel (u, v), each (N,). The camera pose comes from the robot's ``camera_body`` plus the color optical offset
    (as ``sensors.drone_estimate``): the tiled camera's own ``pos_w`` / ``quat_w_ros`` are not updated while the arm
    moves (``update_latest_camera_pose`` off)."""
    from isaaclab.utils import math as math_utils

    from .sensors import WRIST_COLOR_OPTICAL_OFFSET

    robot = env.scene[robot_name]
    cache = env.__dict__.setdefault("_drone_in_camera", {})
    if camera_body not in cache:
        cache[camera_body] = robot.body_names.index(camera_body)
    cam = _t(robot.data.body_link_pose_w)[:, cache[camera_body]]
    cq = cam[:, 3:7]
    optical = torch.tensor(WRIST_COLOR_OPTICAL_OFFSET, device=cq.device).expand(cq.shape[0], 3)
    origin = cam[:, :3] + math_utils.quat_apply(cq, optical)
    drone = env.scene[drone_name]
    dq = _t(drone.data.root_quat_w)
    center = torch.tensor(drone_center, device=dq.device).expand(dq.shape[0], 3)
    c_w = _t(drone.data.root_pos_w) + math_utils.quat_apply(dq, center)
    v = math_utils.quat_apply_inverse(cq, c_w - origin)  # camera_link axes: +x out of the lens, +y left, +z up
    c = torch.stack([-v[:, 1], -v[:, 2], v[:, 0]], dim=1)
    K = _t(env.scene[sensor_name].data.intrinsic_matrices)
    zc = c[:, 2].clamp(min=1e-3)
    return c, K[:, 0, 2] + K[:, 0, 0] * c[:, 0] / zc, K[:, 1, 2] + K[:, 1, 1] * c[:, 1] / zc


def drone_camera_target(
    env,
    sensor_name: str = "wrist_cam",
    drone_name: str = "drone",
    robot_name: str = "robot",
    camera_body: str = "wrist_camera",
    drone_center: tuple[float, float, float] = (0.0, 0.0, 0.045),
    depth_range: tuple[float, float] = (D456.depth.min_z, STUDENT_DEPTH_MAX),
) -> torch.Tensor:
    """Privileged target of the student's image auxiliary loss (group ``student_aux``, not a network input), (N, 4):
    the drone center in the camera's optical axes [m] (:func:`drone_in_camera`) and 1 where it projects into the image
    within ``depth_range`` (else 0: the loss skips it). The design's countermeasure to shortcut learning, after
    DextrAH-G (the student also predicts the object position). The range starts at the D456's minimum depth (0.29 m,
    a TCP-to-grasp-point distance of about 15 cm): closer, at the end of the catch, the drone fills most of the image
    and has no depth (teacher rollouts 12/27: 31 % of the image at 10-15 cm, 78 % at 0-3 cm), so the image is not
    asked to locate it there (user 2026-12-27)."""
    n = env.num_envs
    if not hasattr(env, "termination_manager"):  # shape probe while the managers are built
        return torch.zeros(n, 4, device=env.device)
    c, u, v = drone_in_camera(env, sensor_name, drone_name, robot_name, camera_body, tuple(drone_center))
    cam = env.scene[sensor_name].cfg
    seen = (c[:, 2] > depth_range[0]) & (c[:, 2] < depth_range[1])
    seen &= (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    return torch.cat([c, seen.float()[:, None]], dim=-1)


class wrist_rgbd_aug(ManagerTermBase):
    """Wrist RGB + depth (N, 4, H, W) with the augmentation of the module docstring. Params (besides ``mode``):
    ``sensor_name``, ``depth_max``, ``drone_name``, ``drone_radius`` [m] and ``drone_center`` (body frame [m]) of the
    bounding sphere, ``keep_near`` [m], ``p_aug``, ``bank_size``."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        p = {
            "mode": "off",
            "sensor_name": "wrist_cam",
            "depth_max": STUDENT_DEPTH_MAX,
            "drone_name": "drone",
            "robot_name": "robot",
            "camera_body": "wrist_camera",
            "drone_radius": 0.2,
            "drone_center": (0.0, 0.0, 0.045),
            "keep_near": 0.2,
            "p_aug": 0.8,
            "bank_size": 512,
            "blank_where": "all",
            "blank_dist": 0.15,
            "sticker_hide": 0.0,
        }
        p.update(cfg.params)
        assert p["mode"] in ("off", "train", "heldout", "blank"), p["mode"]
        assert p["blank_where"] in ("all", "far", "near"), p["blank_where"]
        self.p = p
        n, dev = env.num_envs, env.device
        self.n, self.dev = n, dev
        cam = env.scene[p["sensor_name"]]
        self.h, self.w = cam.cfg.height, cam.cfg.width
        # sticker hiding (rendered ArUco drone): 0 no, 1 blur, 2 cover, per episode; used during student-only losses
        self.hide_mode = torch.zeros(n, dtype=torch.long, device=dev)
        if p["sticker_hide"] > 0.0:
            self._reset_hide(None)
        if p["mode"] in ("off", "blank"):
            return
        held = p["mode"] == "heldout"
        self.bank = make_backgrounds(p["bank_size"], self.h, self.w, dev, seed=1 if held else 0, disks=held)
        z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
        self.on = torch.zeros(n, dtype=torch.bool, device=dev)
        self.bg_idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.bg_flip = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.bg_shift = torch.zeros(n, 2, dtype=torch.long, device=dev)
        self.depth_mode = torch.zeros(n, dtype=torch.long, device=dev)  # 0 rendered, 1 no return, 2 plane
        self.plane = z(n, 3)
        self.bright, self.contrast, self.sat, self.gamma = z(n), z(n) + 1, z(n) + 1, z(n) + 1
        self.gain = z(n, 3) + 1
        self.noise, self.blur, self.dnoise, self.holes, self.occ = z(n), z(n), z(n), z(n), z(n)
        self.reset()

    def _reset_hide(self, env_ids):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.n, device=self.dev)[env_ids if isinstance(env_ids, slice) else slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self.dev)
        k = len(ids)
        if k == 0:
            return
        on = torch.rand(k, device=self.dev) < self.p["sticker_hide"]
        self.hide_mode[ids] = torch.where(on, 1 + (torch.rand(k, device=self.dev) < 0.5).long(), 0)

    def reset(self, env_ids=None):
        if self.p["sticker_hide"] > 0.0:
            self._reset_hide(env_ids)
        if self.p["mode"] in ("off", "blank"):
            return
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.n, device=self.dev)[env_ids if isinstance(env_ids, slice) else slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self.dev)
        k, dev = len(ids), self.dev
        if k == 0:
            return
        if self.p["mode"] == "heldout":
            self.on[ids] = True
        else:
            self.on[ids] = torch.rand(k, device=dev) < self.p["p_aug"]
        self.bg_idx[ids] = torch.randint(0, self.bank.shape[0], (k,), device=dev)
        self.bg_flip[ids] = torch.rand(k, 2, device=dev) < 0.5
        self.bg_shift[ids] = torch.stack(
            [torch.randint(0, self.h, (k,), device=dev), torch.randint(0, self.w, (k,), device=dev)], 1
        )
        r = torch.rand(k, device=dev)
        self.depth_mode[ids] = torch.where(r < 0.4, 0, torch.where(r < 0.7, 1, 2))
        self.plane[ids] = torch.stack(
            [_uniform(0.4, 1.6, k, dev), _uniform(-0.5, 0.5, k, dev), _uniform(-0.5, 0.5, k, dev)], 1
        )
        self.bright[ids] = _uniform(-0.2, 0.2, k, dev)
        self.contrast[ids] = _uniform(0.7, 1.3, k, dev)
        self.sat[ids] = _uniform(0.6, 1.4, k, dev)
        self.gamma[ids] = torch.exp(_uniform(math.log(0.8), math.log(1.25), k, dev))
        self.gain[ids] = _uniform(0.85, 1.15, (k, 3), dev)
        self.noise[ids] = _uniform(0.0, 0.03, k, dev)
        self.blur[ids] = (torch.rand(k, device=dev) < 0.2).float()
        self.dnoise[ids] = _uniform(0.0, 0.01, k, dev)  # sigma = dnoise * z^2 [m]
        self.holes[ids] = _uniform(0.0, 0.5, k, dev)  # per-step probability of a few holes
        self.occ[ids] = _uniform(0.0, 0.05, k, dev)  # per-step probability of an occluding rectangle

    def drone_projection(self, env) -> tuple[torch.Tensor, ...]:
        """:func:`drone_in_camera` with this term's names."""
        p = self.p
        return drone_in_camera(
            env, p["sensor_name"], p["drone_name"], p["robot_name"], p["camera_body"], tuple(p["drone_center"])
        )

    def _keep_mask(self, env, depth: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) bool: drone pixels (rendered depth inside the projected bounding sphere's depth band) or
        closer than ``keep_near``."""
        p = self.p
        c, u, v = self.drone_projection(env)
        K = _t(env.scene[p["sensor_name"]].data.intrinsic_matrices)
        zc = c[:, 2].clamp(min=1e-3)
        R = p["drone_radius"]
        rpx = K[:, 0, 0] * R / (zc - R).clamp(min=0.05) + 2.0
        vv, uu = torch.meshgrid(
            torch.arange(self.h, device=self.dev, dtype=torch.float32) + 0.5,
            torch.arange(self.w, device=self.dev, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        disk = (uu - u.view(-1, 1, 1)) ** 2 + (vv - v.view(-1, 1, 1)) ** 2 <= rpx.view(-1, 1, 1) ** 2
        d = depth[:, 0]
        band = (d >= (zc - R).view(-1, 1, 1)) & (d <= (zc + R).view(-1, 1, 1)) & (c[:, 2] > 0).view(-1, 1, 1)
        near = torch.isfinite(d) & (d > 0) & (d < p["keep_near"])
        return ((disk & band) | near).unsqueeze(1)

    def __call__(
        self,
        env,
        mode: str = "off",
        sensor_name: str = "wrist_cam",
        depth_max: float = STUDENT_DEPTH_MAX,
        drone_name: str = "drone",
        robot_name: str = "robot",
        camera_body: str = "wrist_camera",
        drone_radius: float = 0.2,
        drone_center: tuple[float, float, float] = (0.0, 0.0, 0.045),
        keep_near: float = 0.2,
        p_aug: float = 0.8,
        bank_size: int = 512,
        blank_where: str = "all",
        blank_dist: float = 0.15,
        sticker_hide: float = 0.0,
    ) -> torch.Tensor:
        # the parameters are read once in __init__ (self.p); listed here for the observation manager's check
        p = self.p
        if p["mode"] == "blank":  # evaluation probe: no image (mid-gray RGB, no depth return anywhere)
            img = torch.zeros(self.n, 4, self.h, self.w, device=self.dev)
            img[:, :3] = 0.5
            if p["blank_where"] == "all" or not hasattr(env, "termination_manager"):
                return img
            from .judge import get_judge

            j = get_judge(env)
            d = (j.grasp_point_w() - j.tcp_pose_w()[0]).norm(dim=-1)
            sel = d > p["blank_dist"] if p["blank_where"] == "far" else d <= p["blank_dist"]
            return torch.where(sel[:, None, None, None], img, self._clean(env))
        return self._clean(env)

    def _clean(self, env) -> torch.Tensor:
        """The rendered image, augmented in modes train / heldout, encoded as :func:`student_obs.wrist_rgbd`."""
        p = self.p
        out = env.scene[p["sensor_name"]].data.output
        rgb = _t(out["rgb"])[..., :3].float().permute(0, 3, 1, 2) / 255.0  # (N, 3, H, W)
        depth = _t(out["distance_to_image_plane"])[..., :1].float().permute(0, 3, 1, 2)  # (N, 1, H, W) [m]
        dmax = p["depth_max"]
        if p["sticker_hide"] > 0.0 and hasattr(env, "stepped_terms") and "drone_estimate" in env.stepped_terms:
            est = env.stepped_terms["drone_estimate"]
            act = est.s_artificial & (self.hide_mode > 0)
            if bool(act.any()):
                rgb = self._hide_sticker(est, rgb, act)
        if p["mode"] in ("train", "heldout") and bool(self.on.any()):
            rgb, depth = self._augment(env, rgb, depth)
        valid = torch.isfinite(depth) & (depth >= D456.depth.min_z) & (depth <= dmax)
        depth = torch.where(valid, depth / dmax, torch.zeros_like(depth))
        return torch.cat([rgb, depth], dim=1).contiguous()

    def _hide_sticker(self, est, rgb: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Blur (mode 1) or cover with the surrounding color (mode 2) the sticker's square (with its quiet zone, bend
        and any in-image rotation) where ``act``: when the student's marker estimate is dropped on purpose, the
        sticker must not stay readable in the image (user 2026-12-28), else the student reads it exactly then."""
        depth, u, v, half, _ = est.marker_view()
        s = self.w / est._intr[4]
        uc, vc = (u * s).view(-1, 1, 1, 1), (v * s).view(-1, 1, 1, 1)
        hr = (half * s * (4.0 / 3.0) * 1.45 + 1.0).view(-1, 1, 1, 1)
        yy = torch.arange(self.h, device=self.dev, dtype=torch.float32).view(1, 1, -1, 1) + 0.5
        xx = torch.arange(self.w, device=self.dev, dtype=torch.float32).view(1, 1, 1, -1) + 0.5
        box = ((xx - uc).abs() <= hr) & ((yy - vc).abs() <= hr) & (depth > 0).view(-1, 1, 1, 1)
        ring = ((xx - uc).abs() <= hr + 3) & ((yy - vc).abs() <= hr + 3) & ~box
        ringf = ring.float()
        cover = (rgb * ringf).sum(dim=(2, 3), keepdim=True) / ringf.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        xb = F.avg_pool2d(F.pad(rgb, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
        xb = F.avg_pool2d(F.pad(xb, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
        m = self.hide_mode.view(-1, 1, 1, 1)
        sel = box & act.view(-1, 1, 1, 1)
        out = torch.where(sel & (m == 1), xb, rgb)
        return torch.where(sel & (m == 2), cover.expand_as(rgb), out)

    def _augment(self, env, rgb, depth):
        n, h, w, dev = self.n, self.h, self.w, self.dev
        on = self.on.view(-1, 1, 1, 1)
        keep = self._keep_mask(env, depth)
        # background RGB: bank image, flipped and rolled per episode
        bg = self.bank[self.bg_idx]
        bg = torch.where(self.bg_flip[:, 0].view(-1, 1, 1, 1), bg.flip(3), bg)
        bg = torch.where(self.bg_flip[:, 1].view(-1, 1, 1, 1), bg.flip(2), bg)
        iy = (torch.arange(h, device=dev).view(1, h) + self.bg_shift[:, :1]) % h  # (N, H)
        ix = (torch.arange(w, device=dev).view(1, w) + self.bg_shift[:, 1:]) % w  # (N, W)
        bg = bg.gather(2, iy.view(n, 1, h, 1).expand(n, 3, h, w)).gather(3, ix.view(n, 1, 1, w).expand(n, 3, h, w))
        # soft edge: kept pixels next to the background take some of the new background (the renderer blends the
        # drone's edge with its own plain background, which would leave a halo)
        kf = keep.float()
        alpha = kf * F.avg_pool2d(F.pad(kf, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        rgb_a = alpha * rgb + (1 - alpha) * bg
        # background depth: rendered, no return, or a plane
        uu = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w)
        vv = torch.linspace(-1, 1, h, device=dev).view(1, 1, h, 1)
        pl = self.plane
        plane = (pl[:, 0].view(-1, 1, 1, 1) + pl[:, 1].view(-1, 1, 1, 1) * uu + pl[:, 2].view(-1, 1, 1, 1) * vv).clamp(
            min=0.3
        )
        dm = self.depth_mode.view(-1, 1, 1, 1)
        dbg = torch.where(dm == 0, depth, torch.where(dm == 1, torch.full_like(depth, math.inf), plane))
        depth_a = torch.where(keep, depth, dbg)
        # photometric (whole image)
        gray = rgb_a.mean(1, keepdim=True)
        x = gray + self.sat.view(-1, 1, 1, 1) * (rgb_a - gray)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = mean + self.contrast.view(-1, 1, 1, 1) * (x - mean) + self.bright.view(-1, 1, 1, 1)
        x = x * self.gain.view(-1, 3, 1, 1)
        x = x.clamp(0, 1) ** self.gamma.view(-1, 1, 1, 1)
        xb = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        x = torch.where(self.blur.view(-1, 1, 1, 1) > 0, xb, x)
        x = x + self.noise.view(-1, 1, 1, 1) * torch.randn_like(x)
        # depth noise ~ z^2 and holes
        fin = torch.isfinite(depth_a)
        dn = depth_a + self.dnoise.view(-1, 1, 1, 1) * depth_a.clamp(max=10.0) ** 2 * torch.randn_like(depth_a)
        depth_a = torch.where(fin, dn, depth_a)
        hole = torch.zeros(n, 1, h, w, dtype=torch.bool, device=dev)
        yy = torch.arange(h, device=dev).view(1, 1, h, 1)
        xx = torch.arange(w, device=dev).view(1, 1, 1, w)
        for _ in range(3):
            act = (torch.rand(n, device=dev) < self.holes).view(-1, 1, 1, 1)
            cy, cx = torch.randint(0, h, (n, 1, 1, 1), device=dev), torch.randint(0, w, (n, 1, 1, 1), device=dev)
            ry, rx = torch.randint(1, 6, (n, 1, 1, 1), device=dev), torch.randint(1, 8, (n, 1, 1, 1), device=dev)
            hole |= act & ((yy - cy).abs() <= ry) & ((xx - cx).abs() <= rx)
        # occluding rectangle: random color, no depth return
        act = (torch.rand(n, device=dev) < self.occ).view(-1, 1, 1, 1)
        cy, cx = torch.randint(0, h, (n, 1, 1, 1), device=dev), torch.randint(0, w, (n, 1, 1, 1), device=dev)
        ry = (torch.rand(n, 1, 1, 1, device=dev) * 0.2 + 0.075) * h
        rx = (torch.rand(n, 1, 1, 1, device=dev) * 0.2 + 0.075) * w
        occ = act & ((yy - cy).abs() <= ry) & ((xx - cx).abs() <= rx)
        x = torch.where(occ, torch.rand(n, 3, 1, 1, device=dev).expand_as(x), x)
        depth_a = torch.where(hole | occ, torch.full_like(depth_a, math.inf), depth_a)
        rgb = torch.where(on, x.clamp(0, 1), rgb)
        depth = torch.where(on, depth_a, depth)
        return rgb, depth
