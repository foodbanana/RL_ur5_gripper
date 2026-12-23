# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Turn the propeller visuals while a drone's motors run (on / off only, for watching; no physics).

The rotor joints are locked and the thrust is a body wrench, so the propellers never turn by themselves. This turns
each rotor's visual-only child (``<rotor>/visual``) about the rotor axis at a fixed slow rate while the motors run and
stops it when they are off. The true rate (about 1000 rad/s) would alias at the frame rate. Only the USD transform
of the visual prim changes: the drone poses were bit-identical with and without it (SPRY+, PhysX), about 0.8 ms per
policy step for one drone.

Rotors without a visual-only child are left still (a turning collider would change the physics): the Iris (its
propeller mesh is also its collider) and the local Mavic 3 mesh variant (the propellers are part of the body mesh).
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils

SPIN_RATE = 12.0
"""[rad/s] shown rate while the motors run (about 2 turns a second)."""


class PropellerSpin:
    def __init__(
        self,
        drone_prim_expr: str,
        rotor_names: tuple[str, ...] = ("rotor0", "rotor1", "rotor2", "rotor3"),
        rotor_directions: tuple[float, ...] = (-1.0, -1.0, 1.0, 1.0),
        visual_name: str = "visual",
    ):
        """``drone_prim_expr``: the drone articulation's prim path expression (all environments);
        ``rotor_directions``: reaction torque sign per rotor (the propeller turns the other way)."""
        from pxr import UsdGeom, UsdPhysics

        self._ops = []  # per environment: per rotor the spin op (or None)
        self._angle = []
        self._sign = [-float(d) for d in rotor_directions]
        missing = set()
        for root in sim_utils.find_matching_prim_paths(drone_prim_expr):
            stage = sim_utils.get_current_stage()
            ops = []
            for name in rotor_names:
                prim = stage.GetPrimAtPath(f"{root}/{name}/{visual_name}")
                # inactive in the local Mavic 3 mesh variant (its propellers are part of the body mesh)
                usable = prim.IsValid() and prim.IsActive()
                if not usable or any(p.HasAPI(UsdPhysics.CollisionAPI) for p in _subtree(prim)):
                    missing.add(name)
                    ops.append(None)
                    continue
                x = UsdGeom.Xformable(prim)
                old = x.GetOrderedXformOps()
                op = x.AddRotateZOp(opSuffix="spin")
                x.SetXformOpOrder([op, *old])  # about the rotor link's z axis (the rotor axis) through its origin
                ops.append(op)
            self._ops.append(ops)
            self._angle.append([0.0] * len(rotor_names))
        self.active = any(op is not None for ops in self._ops for op in ops)
        if missing:
            print(
                f"[prop_spin] no visual-only '{visual_name}' under {sorted(missing)} of {drone_prim_expr}: those "
                "propellers stay still",
                flush=True,
            )

    def update(self, running, dt: float):
        """``running``: per environment, whether the motors run (bool sequence or tensor); ``dt``: time step [s]."""
        if not self.active:
            return
        from pxr import Sdf

        running = [bool(r) for r in running]
        with Sdf.ChangeBlock():
            for i, ops in enumerate(self._ops):
                if not running[i]:
                    continue
                for k, op in enumerate(ops):
                    if op is None:
                        continue
                    self._angle[i][k] = (self._angle[i][k] + self._sign[k] * math.degrees(SPIN_RATE * dt)) % 360.0
                    op.Set(self._angle[i][k])


def _subtree(prim):
    from pxr import Usd

    return Usd.PrimRange(prim)
