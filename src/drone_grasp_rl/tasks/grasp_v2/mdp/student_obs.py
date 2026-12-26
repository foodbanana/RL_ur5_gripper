"""Student inputs (design: student query and image, Step 2a): the wrist D456 image as a CNN input.

The image is (N, 4, H, W): RGB in [0, 1] and depth along the optical axis divided by ``depth_max`` (valid depths
read at least min_z / depth_max = 0.19, so they stay apart from the invalid value), 0 where the real D456 reads
nothing (closer than its minimum depth, 0.29 m at 640 x 480, or no return). The zero doubles as the validity mask
(design: depth with a validity channel; here the mask is implicit, one channel less, and the patch encoder of
``drone_grasp_rl.rl.models`` reads the last channel as depth). In the last ~0.3 m before the grasp the drone is
closer than the minimum depth, so the depth channel goes dark there; the RGB channels and the marker estimate carry
the end of the approach, as on the real camera.

Noise, visual randomization and the occlusion dropout come with the distillation (design: "증류부터(student만)"),
not yet here.
"""

from __future__ import annotations

import torch

from drone_grasp_rl.assets.cameras import D456

STUDENT_DEPTH_MAX = 1.5
"""[m] Upper end of the depth channel: the drone starts 0.3-0.6 m from the gripper (start region) and the base
motion adds up to ~0.2 m."""


def wrist_rgbd(env, sensor_name: str = "wrist_cam", depth_max: float = STUDENT_DEPTH_MAX) -> torch.Tensor:
    """Wrist camera RGB + depth, (N, 4, H, W), see the module docstring."""
    out = env.scene[sensor_name].data.output
    rgb = out["rgb"]
    rgb = getattr(rgb, "torch", rgb)[..., :3].float() / 255.0
    depth = out["distance_to_image_plane"]
    depth = getattr(depth, "torch", depth)[..., :1].float()
    min_z = D456.depth.min_z
    valid = torch.isfinite(depth) & (depth >= min_z) & (depth <= depth_max)
    depth = torch.where(valid, depth / depth_max, torch.zeros_like(depth))
    return torch.cat([rgb, depth], dim=-1).permute(0, 3, 1, 2).contiguous()


def policy_term(env, cls_name: str, start: int = 0, stop: int | None = None, view: str = "teacher") -> torch.Tensor:
    """The ``policy`` group's stateful term of class ``cls_name`` (marker estimate, base measurement, predictor) as
    the teacher gets it this step, columns ``start:stop``: same noise, delay, and loss realization, so the student
    sees exactly the measurements its labels were computed from (it reads the cache; the policy group is computed
    first). ``view="student"`` reads the term's ``out_student`` where it has one (the marker estimate with the
    student-only losses, :class:`.sensors.drone_estimate`), else the same output."""
    term = env.stepped_terms[cls_name]
    out = term(env, **term.cfg.params)
    if view == "student":
        out = getattr(term, "out_student", None) if getattr(term, "out_student", None) is not None else out
    return out[:, start:stop]
