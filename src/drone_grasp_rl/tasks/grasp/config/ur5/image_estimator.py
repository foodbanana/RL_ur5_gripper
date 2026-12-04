"""Drone grasp point from the wrist RGB-D image, for the image student's slowdown without ArUco markers.

:class:`DroneImageEstimator` maps the image student's wrist frame (4, 96, 128) to the grasp point in the camera's
optical frame (x right, y down, z forward) [m], a per-axis standard deviation [m] and the probability that the drone
is in view. Trained by ``scripts/train_drone_image_estimator.py`` on frames saved by
``scripts/eval_policy.py --collect_images``; used by ``camera.marker_drone_pose_b(source="image")``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

POS_SCALE = 5.0
"""Network output units per meter of the grasp point position."""


class DroneImageEstimator(nn.Module):
    """CNN over RGB-D plus normalized pixel coordinates (CoordConv), then an MLP head:
    position (3), log std (3), view logit (1)."""

    def __init__(self, width: int = 128, height: int = 96):
        super().__init__()

        def block(cin, cout, k, s):
            return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.GroupNorm(8, cout), nn.ELU())

        self.conv = nn.Sequential(
            block(6, 32, 5, 2),  # 48 x 64
            block(32, 64, 3, 2),  # 24 x 32
            block(64, 64, 3, 1),
            block(64, 128, 3, 2),  # 12 x 16
            block(128, 128, 3, 2),  # 6 x 8
        )
        ys = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1).expand(1, 1, height, width)
        xs = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width).expand(1, 1, height, width)
        self.register_buffer("coords", torch.cat([xs, ys], dim=1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 6 * 8, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU())
        self.out = nn.Linear(256, 7)

    def forward(self, image: torch.Tensor):
        """image (N, 4, H, W) in [0, 1] -> position (N, 3) [m], std (N, 3) [m], view logit (N,)."""
        x = torch.cat([image, self.coords.expand(image.shape[0], -1, -1, -1)], dim=1)
        y = self.out(self.head(self.conv(x)))
        pos = y[:, :3] / POS_SCALE
        std = torch.exp(y[:, 3:6].clamp(-6.0, 2.0)) / POS_SCALE
        return pos, std, y[:, 6]


def load_estimator(path: str, device) -> DroneImageEstimator:
    model = DroneImageEstimator()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return model.to(device).eval()
