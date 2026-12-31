"""Grasp-candidate memory M for the students (design candidate 10, complete form 10-SQ): candidate tokens with a fixed
and a current quality.

Candidates (SPRY+, waist only, user decision): 9 points on the waist, x in {-8, 0, 8} mm along the drone body and the
TCP height z in {-15, -5, 5} mm relative to the waist middle, all inside the range the quality network Q was trained
on (aim offsets up to 8 mm horizontally, -20..10 mm vertically). Fixed quality q^S: the success rate of the scripted
waist grasps on a still base (``scripts/grasp_candidates.py``, ``spry_waist_v1``, 32 trials per point, drone yaw 0),
averaged over +x and -x because the marker gives the drone yaw only modulo 180 deg. Current quality q^D = Q(features
with the candidate's offset), ``quality.py`` (v2: close moments recorded with option (a) and the held-TCP e(tau)
of the predictor slot, AUC 0.72 on held-out seeds; v1 was recorded without option (a)).

Token per candidate (7): its error e_i = e^B + offset_i in the arm base frame (the offset turned by the estimated
drone yaw), q^S_i, q^D_i, and its place on the waist (x_i, z_i) [m]. Everything is read from the teacher's
realization (the ``policy`` group's marker estimate, base measurement and predictor), as the student sees it.
"""

from __future__ import annotations

import os

import torch

from ..quality import CloseFeatures, load_quality
from .sensors import _SteppedTerm

M_CANDIDATES_MM = [(x, z) for z in (-15.0, -5.0, 5.0) for x in (-8.0, 0.0, 8.0)]
"""(x along the drone body, TCP z) [mm] of the waist candidates."""
M_QUALITY_S = [0.895, 0.94, 0.895, 0.97, 1.0, 0.97, 0.89, 0.94, 0.89]
"""q^S per candidate (spry_waist_v1 at y 0, yaw 0; mean of +x and -x): z -15: 0.88/0.94/0.91, z -5: 0.97/1.00/0.97,
z 5: 0.84/0.94/0.94 for x -8/0/8 mm."""
M_TOKEN_FEATURES = 7
Q_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "grasp_quality_v2.pt")


class candidate_tokens(_SteppedTerm):
    """M tokens, (N, 9 x 7) flattened (candidate-major); see the module docstring."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        dev = env.device
        c = torch.tensor(M_CANDIDATES_MM, device=dev) / 1000.0
        self.cand_x, self.cand_z = c[:, 0], c[:, 1]
        self.q_s = torch.tensor(M_QUALITY_S, device=dev)
        self.k = len(M_CANDIDATES_MM)
        self.q = load_quality(self.p.get("q_path") or Q_PATH, dev)
        self.features: CloseFeatures | None = None  # built at the first call (needs the managers)

    def reset(self, env_ids=None):
        if self.features is not None:
            m = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            m[self._ids(env_ids)] = True
            self.features.reset(m)
        self._invalidate()

    def __call__(self, env, q_path: str = "", probe: str = "none") -> torch.Tensor:
        """``probe`` (evaluation only, review B7, 2026-12-31): ``none``; ``qd_zero`` / ``qs_zero`` set q^D / q^S to 0;
        ``qd_shuffle`` / ``qs_shuffle`` permute them over the candidates, a new permutation every step; ``qd_mean``
        gives every candidate the mean q^D of the nine (the timing kept, which candidate removed)."""
        n, k = env.num_envs, self.k
        if not hasattr(env, "observation_manager"):  # shape probe while the managers are built
            return torch.zeros(n, k * M_TOKEN_FEATURES, device=env.device)
        if not self._fresh(env):
            return self.out
        if self.features is None:
            self.features = CloseFeatures(env)
        self.features.update()
        est = env.stepped_terms["drone_estimate"]
        d = est.out_student if getattr(est, "out_student", None) is not None else est.out  # the student's view
        psi = 0.5 * torch.atan2(d[:, 11], d[:, 12])  # drone yaw in the base frame, modulo 180 deg
        off = torch.stack(
            [
                self.cand_x[None] * torch.cos(psi)[:, None],
                self.cand_x[None] * torch.sin(psi)[:, None],
                self.cand_z[None].expand(n, k),
            ],
            dim=-1,
        )  # (N, K, 3)
        feats = torch.stack([self.features(off[:, i]) for i in range(k)], dim=1)  # (N, K, F)
        with torch.no_grad():
            q_d = self.q.prob(feats.reshape(n * k, -1)).view(n, k)
        e = d[:, None, :3] + off
        q_s = self.q_s[None].expand(n, k)
        if probe != "none":
            perm = torch.rand(n, k, device=env.device).argsort(dim=1)
            if probe == "qd_zero":
                q_d = torch.zeros_like(q_d)
            elif probe == "qs_zero":
                q_s = torch.zeros_like(q_s)
            elif probe == "qd_shuffle":
                q_d = q_d.gather(1, perm)
            elif probe == "qs_shuffle":
                q_s = q_s.gather(1, perm)
            elif probe == "qd_mean":
                q_d = q_d.mean(dim=1, keepdim=True).expand(n, k)
            else:
                raise ValueError(f"unknown memory probe {probe!r}")
        tokens = torch.cat(
            [
                e,
                q_s[..., None],
                q_d[..., None],
                self.cand_x[None, :, None].expand(n, k, 1),
                self.cand_z[None, :, None].expand(n, k, 1),
            ],
            dim=-1,
        )
        self.out = tokens.flatten(1)
        return self.out
