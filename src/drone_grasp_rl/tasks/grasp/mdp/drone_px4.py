# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PX4 SITL as the drone's flight controller, for evaluation (training keeps :class:`DroneHoverController`).

Upper level (where the drone should be) and lower level (who flies it):

=============  ==========================================  ===================================================
``setpoint``   upper level                                  lower level
=============  ==========================================  ===================================================
``"hover"``    reset target + random hover preset (as in   PX4 position control (offboard setpoints, 20 Hz)
               training), optional base following
``"command"``  the user's target and preset                 the same; ``scripts/drone_cmd.py`` changes them live
               (``scripts/drone_cmd.py``, main mode)
``"rc"``       as ``"hover"``, and one drone is handed to   PX4 position mode flown by the transmitter
               the Radiolink transmitter (deploy            (``scripts/rc_deploy.py``)
               observation mode)
=============  ==========================================  ===================================================

One PX4 process per environment (instance ``instance_offset + env``), so use a few environments. PX4-Autopilot is
built outside the repository (``INSTALL.md``, "PX4 SITL"); the folder comes from ``px4_dir``, ``$PX4_AUTOPILOT_DIR``
or ``~/PX4-Autopilot``.

Each physics step:

- rotor speeds follow PX4's motor commands through a first-order lag (PX4 Gazebo motor model); thrust ``k w^2`` per
  rotor along the body z axis, reaction torque ``c w^2`` with the rotor's spin direction, and the moment of the rotor
  forces about the body's center of mass, applied as one body wrench; body-frame linear drag; the optional
  disturbance force of the hover controller;
- PX4 gets IMU, barometer, magnetometer and motion capture (``drone_grasp_rl.px4.sensors``) built from the body pose;
  velocities come from pose differences (PhysX velocities are wrong while the gripper holds the drone).

Per environment the drone goes through:

1. **held**: after the start (or when PX4 lost the drone), the drone floats with gravity compensation
   ``takeoff_lift`` below its target while PX4 boots, arms in offboard mode and spools up, like a drone standing on
   the ground; released when PX4's thrust reaches the weight;
2. **settling**: PX4 flies to the target; ready after ``ready_time`` within the tolerances;
3. **ready**: the hover target (``hover`` / ``command``) or the transmitter (``rc``) moves the drone.

After the judge's motor stop the sim cuts the thrust (rotors spin down through the lag) and PX4 flies a twin instead
(``drone_grasp_rl.px4.twin``: a rigid body with the drone's mass, inertia, rotors and drag, started from the state PX4
last saw), holding the stop pose. On a reset (stopped or not) PX4 flies the twin alone, without physics steps, until
it hovers steadily; then the PX4 frame origin is shifted so the reset pose is where PX4 sees the twin, and the
simulated drone takes over with the twin's rotor speeds. EKF2 never sees a jump: with a teleport (and an EV reset)
it kept the old velocity and attitude and flew the drone 5-10 cm off in the first steps, or rejected the vision data
and drifted away. Only a new takeoff (or a yaw change) resets the vision frame (EKF2 reset counter). The next episode
starts without a new takeoff; a real drone would be disarmed after the stop, this only shortens the evaluation.

The term replaces ``drone_hover`` with the same name and interface (``reference_pos_w``, ``preset_index``,
``preset_names``, the judge kill), so observations and the evaluation script work unchanged.
"""

from __future__ import annotations

import atexit
import datetime
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass

from drone_grasp_rl.assets.drones import (
    DRONE_MASS,
    MAX_ROTOR_VELOCITY,
    ROLLING_MOMENT_COEFFICIENT,
    ROTOR_CONSTANT,
)

from .actions import _to_index
from .drone_control import HOVER_PRESETS, DroneHoverController, DroneHoverControllerCfg
from .frames import base_pos_w, base_quat_w

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

HELD, SETTLING, READY = 0, 1, 2
_IRIS_HOVER_OMEGA = math.sqrt(DRONE_MASS * 9.81 / (4 * ROTOR_CONSTANT))
"""[rad/s] rotor speed of the 0.75x Iris in hover (the reference of the rate gain scaling)."""
PHASE_NAMES = ("held", "settling", "ready")
REPO_ROOT = Path(__file__).resolve().parents[5]


def _heading(R: np.ndarray) -> float:
    """[rad] yaw of the body x axis (ENU, counterclockwise from east) of rotation matrix ``R``."""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def _log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 0.5 * v if a < 1e-6 else a / (2.0 * math.sin(a)) * v


class DronePX4Controller(DroneHoverController):
    """The drone flown by PX4 SITL (one process per environment). See the module docstring."""

    cfg: DronePX4ControllerCfg

    def __init__(self, cfg: DronePX4ControllerCfg, env: ManagerBasedEnv):
        if cfg.mode != "fly":
            raise ValueError("DronePX4ControllerCfg.mode must be 'fly'")
        if cfg.setpoint not in ("hover", "command", "rc"):
            raise ValueError(f"setpoint must be 'hover', 'command' or 'rc', not {cfg.setpoint!r}")
        super().__init__(cfg, env)
        from drone_grasp_rl.px4.bridge import PX4Bridge
        from drone_grasp_rl.px4.commander import CommandServer, PX4Commander
        from drone_grasp_rl.px4.launcher import check_px4_build
        from drone_grasp_rl.px4.sensors import DEFAULT_SENSORS, MOCAP_EKF2_PARAMS
        from drone_grasp_rl.px4.twin import RigidTwin

        n, dev = self.num_envs, self.device
        if n > cfg.max_envs:
            raise ValueError(f"{n} environments: PX4 runs one process each; use at most {cfg.max_envs} (max_envs)")
        data = self._asset.data
        self._rotors = [self._asset.body_names.index(name) for name in cfg.rotor_body_names]
        self._nr = len(self._rotors)
        self._dir = np.asarray(cfg.rotor_directions, dtype=float)
        if self._dir.shape != (self._nr,):
            raise ValueError(f"rotor_directions has {self._dir.shape[0]} entries for {self._nr} rotors")
        # origin of each PX4 local frame in the world: the env origin, shifted on resets so PX4 sees no teleport
        self._origins = env.scene.env_origins.detach().cpu().numpy().astype(float)
        self._robot = env.scene["robot"]

        # rotor positions in the body link frame and the body's center of mass (fixed: the rotor joints are locked)
        pose = data.body_link_pose_w.torch[0].detach().cpu().numpy()
        Rb = math_utils.matrix_from_quat(data.body_link_pose_w.torch[0, self._body, 3:7]).detach().cpu().numpy()
        pb = pose[self._body, :3]
        self._rotor_b = np.array([Rb.T @ (pose[r, :3] - pb) for r in self._rotors])
        self._com_b = data.body_com_pos_b.torch[0, self._body].detach().cpu().numpy().astype(float)
        self._mass = float(data.body_mass.torch[0].sum())
        self._g = -env.sim.cfg.gravity[2]
        self._env_mass = np.full(n, self._mass)  # per environment, read again on resets (startup randomization)
        inertia, ctot_b = self._total_inertia_b()
        self._twins = [
            RigidTwin(
                self._mass, inertia, self._rotor_b, ctot_b, self._dir, cfg.rotor_constant,
                cfg.rolling_moment_coefficient, np.broadcast_to(np.asarray(cfg.linear_drag, dtype=float), 3),
                cfg.motor_tau_up, cfg.motor_tau_down, self._g,
            )
            for _ in range(n)
        ]  # fmt: skip

        params = {**MOCAP_EKF2_PARAMS, **self._airframe_params(inertia)}
        if cfg.setpoint == "rc":
            from drone_grasp_rl.px4.rc import DEFAULT_RC

            params.update(DEFAULT_RC["px4_params"])
        params.update(cfg.params)
        sensors_cfg = {**DEFAULT_SENSORS, **(cfg.sensors or {})}
        build = check_px4_build(cfg.px4_dir, cfg.airframe)
        stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
        log_root = Path(cfg.log_dir).expanduser() if cfg.log_dir else REPO_ROOT / "outputs" / "px4"
        self.run_dir = log_root / stamp
        motor_map = {
            "input_offset": cfg.input_offset,
            "input_scaling": cfg.input_scaling,
            "zero_position_armed": cfg.zero_position_armed,
        }
        self._bridges, self._cmds = [], []
        for i in range(n):
            inst = cfg.instance_offset + i
            b = PX4Bridge(
                build, cfg.airframe, inst, self.run_dir / f"env{i}", params, sensors_cfg, self._dt,
                cfg.max_rotor_velocity, motor_map, self._nr, cfg.seed + i, cfg.sim_port, cfg.lockstep_timeout,
            )  # fmt: skip
            b.start()
            self._bridges.append(b)
            self._cmds.append(
                PX4Commander(cfg.offboard_port + inst, cfg.setpoint_hz, cfg.retry_sec, target_system=1 + inst)
            )
        atexit.register(self.close)
        self.server = CommandServer(cfg.command_port) if cfg.command_port is not None else None
        self.rc = None
        if cfg.setpoint == "rc":
            from drone_grasp_rl.px4.rc import DEFAULT_RC, DroneRc

            if not 0 <= cfg.rc_env < n:
                raise ValueError(f"rc_env {cfg.rc_env} is not an environment index (0..{n - 1})")
            self.rc = DroneRc(DEFAULT_RC, cfg.rc_port)

        # per-environment state (CPU, the PX4 link is per process anyway)
        self.phase = np.full(n, HELD, dtype=int)
        self._settle = np.zeros(n)
        self._omega = np.zeros((n, self._nr))
        self._omega_cmd = np.zeros((n, self._nr))
        self._prev = [None] * n  # last step's pose seen by PX4 (PX4 frame)
        self._seen_vw = [None] * n  # and its velocity, body rates
        self._frozen = np.zeros(n, dtype=bool)  # after the motor stop: PX4 flies the twin
        self._twin_hold = np.zeros((n, 3))
        self._omega_cmd_twin = np.zeros((n, self._nr))  # PX4's last motor command to the twin
        self._hold = np.zeros((n, 3))  # PX4-local target while held / settling
        self._yaw = np.zeros(n)
        self._lost = np.zeros(n, dtype=bool)  # PX4 left offboard / disarmed while flying (episode not trusted)
        self.not_ready_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.retakeoffs = 0
        self.deployed = torch.full((n,), not cfg.require_deploy, dtype=torch.bool, device=dev)
        """``require_deploy``: the policy may act (set by :meth:`request_deploy`, cleared on reset)."""
        self.settle_steps = 0  # twin-only steps run in resets (_settle_twin)
        self.unsettled = 0  # resets whose twin did not settle in time
        # commanded target (setpoint "command"), robot base frame; NaN = use the reset event's placement
        self._cmd_b = torch.full((n, 3), float("nan"), device=dev)
        if cfg.command_target_b is not None:
            self._cmd_b[:] = torch.tensor(cfg.command_target_b, device=dev)
        self._cmd_preset = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._p0_goal = torch.zeros(n, 3, device=dev)
        self._k = torch.tensor(cfg.rotor_constant, device=dev)
        frd = self._rotor_b[:, :2] * np.array([1.0, -1.0])
        print(
            f"[px4] {n} PX4 SITL ({build['dir']}, {build['version']}, airframe {cfg.airframe}), setpoint "
            f"'{cfg.setpoint}', logs {self.run_dir}\n[px4] mass {self._mass:.3f} kg, inertia diag "
            f"{np.round(np.diag(inertia), 6).tolist()} kg m^2, rotors (FRD x, y) {np.round(frd, 4).tolist()}, "
            f"spin {self._dir.tolist()}\n[px4] parameters from the sim: "
            f"{ {k: v for k, v in params.items() if k.startswith(('CA_', 'MC_'))} }",
            flush=True,
        )  # fmt: skip

    # -- setup --
    def _total_inertia_b(self) -> tuple[np.ndarray, np.ndarray]:
        """Inertia of all drone links about their total center of mass and that center (body link frame, env 0)."""
        d = self._asset.data
        m = d.body_mass.torch[0].detach().cpu().numpy().astype(float)
        com_pose = d.body_com_pose_w.torch[0]
        c = com_pose[:, :3].detach().cpu().numpy().astype(float)
        Rc = math_utils.matrix_from_quat(com_pose[:, 3:7]).detach().cpu().numpy().astype(float)
        Il = d.body_inertia.torch[0].detach().cpu().numpy().astype(float).reshape(-1, 3, 3)
        ctot = (m[:, None] * c).sum(0) / m.sum()
        I_w = np.zeros((3, 3))
        for mi, ci, Ri, Ii in zip(m, c, Rc, Il, strict=True):
            r = ci - ctot
            I_w += Ri @ Ii @ Ri.T + mi * (r @ r * np.eye(3) - np.outer(r, r))
        Rb = math_utils.matrix_from_quat(d.body_link_pose_w.torch[0, self._body, 3:7]).detach().cpu().numpy()
        pb = d.body_link_pose_w.torch[0, self._body, :3].detach().cpu().numpy()
        return Rb.T @ I_w @ Rb, Rb.T @ (ctot - pb)

    def _airframe_params(self, inertia: np.ndarray) -> dict:
        """PX4 parameters for this drone: rotor positions, and the rate gains scaled from the reference drone.

        ``MC_{ROLL,PITCH,YAW}RATE_K = (I / I_ref) / (torque / torque_ref)`` per axis, so that the rate loop has the
        reference drone's gain: angular acceleration = torque / I. The torque is the one a small change of the motor
        commands makes around hover (the loop's small-signal gain): roll / pitch: arm (mean rotor |y| / |x|) x thrust
        slope ``d(k w^2)/du = 2 k w_hover s``; yaw: reaction torque slope ``2 c w_hover s`` (``s`` = motor map
        ``input_scaling``). Without it the Iris gains made the 0.75x drone oscillate at 17 Hz in the data collection
        repo. The slopes are those of the 0.75x Iris, so its gains are unchanged.
        """
        cfg = self.cfg
        out = {}
        frd = self._rotor_b[:, :2] * np.array([1.0, -1.0])
        if cfg.rotor_geometry_from_sim:
            for i, (x, y) in enumerate(frd):
                out[f"CA_ROTOR{i}_PX"] = round(float(x), 4)
                out[f"CA_ROTOR{i}_PY"] = round(float(y), 4)
        if cfg.rate_gain_scaling:
            ratio_i = np.diag(inertia) / np.asarray(cfg.reference_inertia)
            arm = np.abs(frd).mean(axis=0)
            arm_ref = np.asarray(cfg.reference_arm_xy)
            slope = 2.0 * self._omega_hover(self._mass) * float(np.mean(cfg.input_scaling))
            thrust = cfg.rotor_constant * slope / cfg.reference_hover_thrust_slope
            moment = cfg.rolling_moment_coefficient * slope / cfg.reference_hover_moment_slope
            k = ratio_i / np.array([arm[1] / arm_ref[1] * thrust, arm[0] / arm_ref[0] * thrust, moment])
            for name, v in zip(("MC_ROLLRATE_K", "MC_PITCHRATE_K", "MC_YAWRATE_K"), k, strict=True):
                out[name] = round(float(v), 4)
        return out

    def close(self):
        for b in getattr(self, "_bridges", []):
            b.stop()
        for c in getattr(self, "_cmds", []):
            c.close()
        self._bridges, self._cmds = [], []
        if getattr(self, "server", None) is not None:
            self.server.close()
            self.server = None
        if getattr(self, "rc", None) is not None:
            self.rc.close()
            self.rc = None

    # -- state --
    @property
    def ready(self) -> torch.Tensor:
        """Environments whose drone flies on its target under PX4 (takeoff done, PX4 did not lose it)."""
        ok = (self.phase == READY) & ~self._lost
        return torch.as_tensor(ok, device=self.device)

    def status(self) -> list[dict]:
        out = []
        for i, (b, c) in enumerate(zip(self._bridges, self._cmds, strict=True)):
            est = None if c.estimate is None else [round(float(x), 4) for x in c.estimate + self._origins[i]]
            out.append({
                "env": i, "phase": PHASE_NAMES[self.phase[i]], "lost": bool(self._lost[i]),
                "motor_stop": bool(self._frozen[i]), "link": b.status, "mode": c.mode, "armed": c.armed,
                "landed": c.landed, "estimate_w": est,
                "target_w": [round(float(x), 4) for x in self._ref_pos[i].tolist()],
                "preset": self.preset_names[int(self._preset_index[i])] if self._preset_index[i] >= 0 else None,
                "command_b": None if torch.isnan(self._cmd_b[i]).any() else self._cmd_b[i].tolist(),
                "manual": c.want_manual, "pid_t": round(b.t_us * 1e-6, 3),
            })  # fmt: skip
        return out

    # -- user commands (scripts/drone_cmd.py) --
    def _base_to_world(self, ids, pos_b):
        return base_pos_w(self._robot)[ids] + math_utils.quat_apply(base_quat_w(self._robot)[ids], pos_b)

    def request_deploy(self, ids) -> str:
        """Let the policy act in these environments (key Z of ``scripts/rc_deploy.py``)."""
        if not self.cfg.require_deploy:
            return "deploy: the policy already acts (require_deploy is off)"
        self.deployed[ids] = True
        return f"deploy: policy started in env {torch.as_tensor(ids).view(-1).tolist()}"

    def request_kill(self, ids) -> str:
        """Ask the judge to stop the drone motors (key X); needs the judge's ``manual_kill``."""
        term = self.cfg.judge_term
        tm = self._env.termination_manager
        if term is None or term not in tm.active_terms or not tm.get_term_cfg(term).params.get("manual_kill"):
            raise ValueError("motor stop by hand needs the judge's manual_kill (scripts/rc_deploy.py sets it)")
        tm.get_term_cfg(term).func.kill_request[ids] = True
        return f"motor stop requested in env {torch.as_tensor(ids).view(-1).tolist()}"

    def _handle(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "status":
            return {"ok": True, "setpoint": self.cfg.setpoint, "envs": self.status()}
        if cmd in ("deploy", "kill"):
            env = req.get("env")
            ids = torch.arange(self.num_envs, device=self.device) if env is None else torch.tensor([int(env)])
            if ids.numel() == 0 or int(ids.max()) >= self.num_envs or int(ids.min()) < 0:
                return {"ok": False, "error": f"env {env} out of range (0..{self.num_envs - 1})"}
            msg = self.request_deploy(ids) if cmd == "deploy" else self.request_kill(ids.to(self.device))
            print(f"[px4] {msg}", flush=True)
            return {"ok": True, "message": msg}
        if cmd not in ("goto", "nudge", "preset", "clear"):
            return {"ok": False, "error": f"unknown command {cmd!r} (status, goto, nudge, preset, clear, deploy, kill)"}
        if self.cfg.setpoint != "command":
            return {"ok": False, "error": f"setpoint is '{self.cfg.setpoint}'; run with the 'command' setpoint"}
        env = req.get("env")
        ids = torch.arange(self.num_envs, device=self.device) if env is None else torch.tensor([int(env)])
        ids = ids.to(self.device)
        if ids.numel() == 0 or int(ids.max()) >= self.num_envs or int(ids.min()) < 0:
            return {"ok": False, "error": f"env {env} out of range (0..{self.num_envs - 1})"}
        if cmd in ("goto", "nudge"):
            vec = req.get("pos" if cmd == "goto" else "delta")
            if not (isinstance(vec, list) and len(vec) == 3):
                return {"ok": False, "error": f"{cmd} needs 3 numbers [m]"}
            vec = torch.tensor([float(v) for v in vec], device=self.device)
            if cmd == "goto":
                target_b = vec.expand(len(ids), 3).clone()
            else:
                current_b = math_utils.quat_apply_inverse(
                    base_quat_w(self._robot)[ids], self._p0_goal[ids] - base_pos_w(self._robot)[ids]
                )
                target_b = current_b + vec
            self._cmd_b[ids] = target_b
            self._p0_goal[ids] = self._base_to_world(ids, target_b)
        elif cmd == "preset":
            name = req.get("name")
            if name not in HOVER_PRESETS:
                return {"ok": False, "error": f"unknown preset {name!r} ({', '.join(HOVER_PRESETS)})"}
            if name not in self.preset_names:
                return {"ok": False, "error": f"preset {name!r} is not in preset_weights {self.preset_names}"}
            k = self.preset_names.index(name)
            self._cmd_preset[ids] = k
            self._set_preset(ids, torch.full((len(ids),), k, dtype=torch.long, device=self.device))
            # restart the motion at the current target, so the setpoint does not jump
            self._p0[ids] = self._ref_pos[ids]
            self._p0_goal[ids] = self._ref_pos[ids]
            self._time[ids] = 0.0
        elif cmd == "clear":
            self._cmd_b[ids] = float("nan")
            self._cmd_preset[ids] = -1
        return {"ok": True, "envs": [self.status()[i] for i in ids.tolist()]}

    def _set_preset(self, ids, preset):
        amp = self._preset_amp[preset]
        fmin, fmax = self._preset_freq[preset, 0], self._preset_freq[preset, 1]
        self._preset_index[ids] = preset
        self._amp[ids] = amp.unsqueeze(-1).expand(-1, -1, 2)
        u = torch.rand(len(preset), 3, 2, device=self.device)
        self._freq[ids] = fmin.view(-1, 1, 1) + u * (fmax - fmin).view(-1, 1, 1)
        self._phase[ids] = 2.0 * math.pi * torch.rand(len(preset), 3, 2, device=self.device)

    # -- physics step --
    def apply_actions(self):
        cfg, dt, n = self.cfg, self._dt, self.num_envs
        if self.server is not None:
            for req, addr in self.server.poll():
                try:
                    res = self._handle(req)
                except Exception as e:  # noqa: BLE001  (bad request: answer, keep simulating)
                    res = {"ok": False, "error": repr(e)}
                self.server.reply(addr, res)

        # upper level: hover target in the world (the motion only starts once the drone is ready)
        ready_t = torch.as_tensor(self.phase == READY, device=self.device)
        self._time = torch.where(ready_t, self._time + dt, torch.zeros_like(self._time))
        step = cfg.command_speed * dt
        d = self._p0_goal - self._p0
        move = d * (step / d.norm(dim=-1, keepdim=True).clamp(min=step))
        self._p0 = self._p0 + move
        ref_pos, ref_vel, ref_acc = self._reference(self._time)
        ref_vel = ref_vel + move / dt
        if self._follow is not None:
            shift, shift_vel, shift_acc = self._follow_shift()
            ref_pos, ref_vel, ref_acc = ref_pos + shift, ref_vel + shift_vel, ref_acc + shift_acc
        self._ref_pos = ref_pos

        data = self._asset.data
        pose = data.body_link_pose_w.torch[:, self._body]
        rot = math_utils.matrix_from_quat(pose[:, 3:7])
        killed = self._motors_off().detach().cpu().numpy()
        pos_c = pose[:, :3].detach().cpu().numpy().astype(float) - self._origins
        rot_c = rot.detach().cpu().numpy().astype(float)
        vel_c = data.body_link_lin_vel_w.torch[:, self._body].detach().cpu().numpy().astype(float)
        ref_c = ref_pos.detach().cpu().numpy().astype(float) - self._origins
        ff = torch.stack([ref_vel, ref_acc], dim=1).detach().cpu().numpy().astype(float) if cfg.feedforward else None

        # rotor speeds: last step's commands through the motor lag (applied first, then PX4 updates: Pegasus order)
        tau = np.where(self._omega_cmd > self._omega, cfg.motor_tau_up, cfg.motor_tau_down)
        self._omega = self._omega + (self._omega_cmd - self._omega) * (1.0 - np.exp(-dt / tau))
        held = self.phase == HELD

        for i in range(n):
            b, c = self._bridges[i], self._cmds[i]
            p, R = pos_c[i], rot_c[i]
            if self._prev[i] is None:
                v_s, w_s = vel_c[i], np.zeros(3)
            else:
                v_s = (p - self._prev[i][0]) / dt
                w_s = _log_so3(self._prev[i][1].T @ R) / dt
            if killed[i] and not self._frozen[i]:  # motor stop: PX4 flies the twin from here, holding this pose
                self._frozen[i] = True
                hold = p if self._prev[i] is None else self._prev[i][0]
                self._start_twin(i, hold)
                if c.want_manual:
                    self._yaw[i] = _heading(R)  # the pilot may have turned it: hold that yaw, not the reset one
                    c.takeback(hold.copy(), self._yaw[i])
            if self._frozen[i]:
                tw = self._twins[i]
                omega = b.step(tw.p, tw.v, tw.R, tw.w)
                tw.step(omega, dt)
                self._omega_cmd_twin[i] = omega
                self._omega_cmd[i] = 0.0  # sim-side motor stop
                c.goto(self._twin_hold[i], self._yaw[i])
            else:
                self._prev[i] = (p.copy(), R.copy())
                self._seen_vw[i] = (v_s.copy(), w_s.copy())
                omega = b.step(p, v_s, R, w_s)
                self._omega_cmd[i] = 0.0 if held[i] else omega
                self._lower_level(i, p, v_s, ref_c[i], None if ff is None else ff[i], omega)
            c.tick(b.t_us * 1e-6)
            if self.rc is not None and i == cfg.rc_env:
                ok = self.phase[i] == READY and not self._frozen[i] and not self._lost[i]
                was_manual = c.want_manual
                self.rc.update(c, ok, p.copy(), b.t_us * 1e-6)
                if c.want_manual:
                    # where the drone should be (drone_knocked): the position PX4 holds once the sticks are
                    # released, per axis; on an axis the pilot is moving, the drone itself (no knock judged)
                    hold = c.px4_target
                    ref = p if hold is None else np.where(np.isfinite(hold), hold, p)
                    self._ref_pos[i] = torch.as_tensor(ref + self._origins[i], device=self.device)
                elif was_manual and not self._frozen[i]:
                    # taken back (signal lost): hold where the drone is, not back at the reset target, and its yaw:
                    # turning back to the reset yaw (25 deg in check_px4_rc.py) saturated the motors of the drones
                    # with a small rotor reaction torque (SPRY+, Mavic 3) and lifted them 15 cm (drone_knocked)
                    here = torch.as_tensor(p + self._origins[i], dtype=torch.float32, device=self.device)
                    self._p0[i] = self._p0_goal[i] = here
                    self._yaw[i] = _heading(R)
                    c.goto(p.copy(), self._yaw[i])

        self._apply_wrench(rot, data)

    def _lower_level(self, i, p, v, ref, ff, omega):
        """Takeoff state machine and setpoints of environment ``i`` (positions PX4-local ENU)."""
        cfg, b, c = self.cfg, self._bridges[i], self._cmds[i]
        if self.phase[i] == HELD:
            if c.connected and not c.want_armed:
                c.fly_to(self._hold[i], self._yaw[i])
            c.goto(self._hold[i], self._yaw[i])
            thrust = float((self.cfg.rotor_constant * omega**2).sum())
            if b.armed and thrust >= self._env_mass[i] * self._g:
                self.phase[i], self._settle[i] = SETTLING, 0.0
            return
        if not (b.armed and c.mode in ("OFFBOARD", "POSCTL")):
            self._lost[i] = True
        if self.phase[i] == SETTLING:
            c.goto(self._hold[i], self._yaw[i])
            ok = np.linalg.norm(p - self._hold[i]) < cfg.ready_pos_tol and np.linalg.norm(v) < cfg.ready_speed_tol
            self._settle[i] = self._settle[i] + self._dt if ok else 0.0
            if self._settle[i] >= cfg.ready_time:
                self.phase[i] = READY
            return
        if not c.want_manual:
            c.goto(ref, self._yaw[i], *(() if ff is None else (ff[0], ff[1])))

    def _apply_wrench(self, rot, data):
        cfg, dev = self.cfg, self.device
        n, nb = self.num_envs, self._asset.num_bodies
        omega = torch.as_tensor(self._omega, dtype=torch.float32, device=dev)
        thrust = self._k * omega**2  # (N, R)
        rotor_b = torch.as_tensor(self._rotor_b - self._com_b, dtype=torch.float32, device=dev)  # (R, 3)
        f_b = torch.zeros(n, self._nr, 3, device=dev)
        f_b[..., 2] = thrust
        torque_b = torch.linalg.cross(rotor_b.expand(n, -1, -1), f_b, dim=-1).sum(dim=1)
        spin = torch.as_tensor(self._dir, dtype=torch.float32, device=dev)
        torque_b[:, 2] += (cfg.rolling_moment_coefficient * omega**2 * spin).sum(dim=-1)
        b3 = rot[..., 2]
        vel = data.body_link_lin_vel_w.torch[:, self._body]
        vel_b = (rot.transpose(1, 2) @ vel.unsqueeze(-1)).squeeze(-1)
        drag_w = (rot @ (-self._drag * vel_b).unsqueeze(-1)).squeeze(-1)
        if cfg.disturbance_std > 0.0:
            decay = math.exp(-self._dt / cfg.disturbance_time)
            noise = torch.randn_like(self._disturbance) * cfg.disturbance_std * math.sqrt(1.0 - decay * decay)
            self._disturbance = decay * self._disturbance + noise
        on = torch.as_tensor(~self._frozen, device=dev).unsqueeze(-1).float()
        forces = torch.zeros(n, nb, 3, device=dev)
        torques = torch.zeros_like(forces)
        forces[:, self._body] = thrust.sum(dim=-1, keepdim=True) * b3 + drag_w + on * self._disturbance
        torques[:, self._body] = (rot @ torque_b.unsqueeze(-1)).squeeze(-1)
        held = torch.as_tensor(self.phase == HELD, device=dev) & (on.squeeze(-1) > 0)
        if held.any():  # float until PX4 lifts off (the ground of a real takeoff)
            mass = data.body_mass.torch
            g = torch.zeros(n, nb, 3, device=dev)
            g[..., 2] = -self._env.sim.cfg.gravity[2] * mass
            forces = torch.where(held.view(-1, 1, 1), g, forces)
            torques = torch.where(held.view(-1, 1, 1), torch.zeros_like(torques), torques)
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces, torques=torques, is_global=True
        )
        self.not_ready_steps += (~self.ready).long()

    # -- reset --
    def reset(self, env_ids=None) -> None:
        ids = _to_index(env_ids, self.device)
        if self._time[ids].shape[0] == 0:
            return
        if self.cfg.setpoint == "command":
            self._place_at_command(ids)
        super().reset(env_ids)
        idx = torch.arange(self.num_envs, device=self.device)[ids]
        if self.cfg.setpoint == "command":
            k = self._cmd_preset[idx]
            has = k >= 0
            if has.any():
                self._set_preset(idx[has], k[has])
        self._p0_goal[idx] = self._p0[idx]
        self.not_ready_steps[idx] = 0
        self.deployed[idx] = not self.cfg.require_deploy
        self._env_mass = self._asset.data.body_mass.torch.sum(dim=-1).detach().cpu().numpy().astype(float)
        pose = self._asset.data.root_pose_w.torch[idx]
        yaw_axis = self._yaw_axis[idx]
        teleport = []
        for j, i in enumerate(idx.tolist()):
            b, c = self._bridges[i], self._cmds[i]
            self._yaw[i] = math.atan2(float(yaw_axis[j, 1]), float(yaw_axis[j, 0]))
            if self.phase[i] != HELD and (self._lost[i] or not (b.armed and c.mode in ("OFFBOARD", "POSCTL"))):
                self.phase[i] = HELD  # PX4 disarmed or failsafe: take off again
                self.retakeoffs += 1
                print(f"[px4] env {i}: PX4 lost the drone (mode {c.mode}, armed {c.armed}); taking off again")
            pos_w = pose[j, :3].detach().cpu().numpy().astype(float)
            # PX4 keeps flying: the twin takes over (or already flies, after a motor stop) and settles into a hover;
            # then the frame origin moves so the reset pose is where PX4 sees the twin (no jump for EKF2)
            twin = self.phase[i] != HELD and (self._frozen[i] or self._prev[i] is not None)
            if self.rc is not None and i == self.cfg.rc_env and self._prev[i] is not None:
                self.rc.taken_back_by_reset(c, self._prev[i][0])  # offboard before the twin settles
            if twin:
                if not self._frozen[i]:
                    self._start_twin(i, self._prev[i][0])
                # settle at the new episode's yaw: the drone takes over without a yaw jump (a jump needs an EV frame
                # reset; after the pilot had turned the drone 25 deg it then drifted 4-6 cm, check_px4_rc.py R5)
                self._settle_twin(i, self._yaw[i])
                tw = self._twins[i]
                self._origins[i] = pos_w - tw.p
                self._omega[i], self._omega_cmd[i] = tw.omega, self._omega_cmd_twin[i]
            else:
                self._omega[i] = self._omega_cmd[i] = (
                    0.0 if self.phase[i] == HELD else np.asarray(self._omega_cmd_hover(i), dtype=float)
                )
            yaw_jump = twin and abs(math.remainder(self._yaw[i] - self._twins[i].yaw, 2.0 * math.pi)) > 0.05
            b.teleported(new_frame=not twin or yaw_jump)
            self._prev[i] = self._seen_vw[i] = None
            self._frozen[i] = False
            target = pos_w - self._origins[i]
            self._lost[i] = False
            if self.phase[i] == HELD:
                self._hold[i] = target
                teleport.append(j)
                c.want_armed = c.armed  # re-request arming / offboard if needed
            else:
                self._hold[i] = target
                if self.phase[i] == SETTLING:
                    self._settle[i] = 0.0
        if teleport:
            sel = idx[teleport]
            low = pose[teleport].clone()
            low[:, 2] -= self.cfg.takeoff_lift
            self._asset.write_root_pose_to_sim_index(root_pose=low, env_ids=sel)
            self._asset.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(len(teleport), 6, device=self.device), env_ids=sel
            )

    def _start_twin(self, i, p):
        """The twin takes the state PX4 last saw (``p``: that position, PX4 frame) and the rotor speeds."""
        R = self._prev[i][1] if self._prev[i] is not None else np.eye(3)
        v, w = self._seen_vw[i] if self._seen_vw[i] is not None else (np.zeros(3), np.zeros(3))
        self._twins[i].set_mass(self._env_mass[i])
        self._twins[i].start(p, v, R, w, self._omega[i])
        self._twin_hold[i] = p
        self._omega_cmd_twin[i] = self._omega_cmd[i]

    def _settle_twin(self, i, yaw):
        """PX4 flies the twin alone (no physics step) until it hovers steadily at its hold point with ``yaw`` (at
        least / at most ``reset_settle_time``), so the next episode starts from a quiet hover like a real drone brought
        to a stop."""
        cfg, b, c, tw = self.cfg, self._bridges[i], self._cmds[i], self._twins[i]
        need = round(cfg.reset_settle_time[0] / self._dt)
        pos_tol, vel_tol, tilt_tol, rate_tol = cfg.reset_settle_tol
        calm = 0
        for _ in range(round(cfg.reset_settle_time[1] / self._dt)):
            steady = tw.steady(self._twin_hold[i], pos_tol, vel_tol, tilt_tol, rate_tol)
            calm = calm + 1 if steady and abs(math.remainder(tw.yaw - yaw, 2.0 * math.pi)) < 0.05 else 0
            if calm >= need:
                break
            omega = b.step(tw.p, tw.v, tw.R, tw.w)
            tw.step(omega, self._dt)
            self._omega_cmd_twin[i] = omega
            c.goto(self._twin_hold[i], yaw)
            c.tick(b.t_us * 1e-6)
            self.settle_steps += 1
        else:
            self.unsettled += 1

    def _motors_running(self):
        """Rotors faster than 30 % of the hover speed (armed and not stopped; the spin-down after a stop counts as
        off)."""
        hover = np.sqrt(self._env_mass * self._g / (self._nr * self.cfg.rotor_constant))
        return (self._omega.mean(axis=1) > 0.3 * hover).tolist()

    def _omega_cmd_hover(self, i: int) -> float:
        return self._omega_hover(self._env_mass[i])

    def _omega_hover(self, mass: float) -> float:
        """[rad/s] rotor speed that holds ``mass`` (all rotors equal)."""
        return math.sqrt(mass * self._g / (self._nr * self.cfg.rotor_constant))

    def _place_at_command(self, ids):
        """Setpoint ``command``: put the drone at the user's target (robot base frame) instead of the reset event's."""
        idx = torch.arange(self.num_envs, device=self.device)[ids]
        has = ~torch.isnan(self._cmd_b[idx]).any(dim=-1)
        if not has.any():
            return
        sel = idx[has]
        pose = self._asset.data.root_pose_w.torch[sel].clone()
        pose[:, :3] = self._base_to_world(sel, self._cmd_b[sel])
        self._asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=sel)
        self._asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(sel), 6, device=self.device), env_ids=sel
        )


@configclass
class DronePX4ControllerCfg(DroneHoverControllerCfg):
    """Configuration of :class:`DronePX4Controller` (drop-in for :class:`DroneHoverControllerCfg` as ``drone_hover``).

    The geometric gains (``kp`` ... ``max_thrust``) of the parent are not used; the hover presets, base following,
    linear drag, disturbance force and the judge's motor stop are.
    """

    class_type: type = DronePX4Controller

    setpoint: str = "hover"
    """Upper level: ``"hover"`` (reset target + random preset), ``"command"`` (the user's target and preset,
    ``scripts/drone_cmd.py``) or ``"rc"`` (hover, plus the Radiolink transmitter flies ``rc_env``)."""

    command_target_b: tuple[float, float, float] | None = None
    """Setpoint ``command``: starting target in the robot base frame [m]; None = where the reset event puts the drone,
    until a ``goto``."""

    command_speed: float = 0.2
    """[m/s] a ``goto`` / ``nudge`` moves the target toward the new point at this speed (PX4 would fly a position
    step at up to MPC_XY_VEL_MAX)."""

    feedforward: bool = True
    """Send the hover target's velocity and acceleration with the position (PX4 offboard feedforward), as a
    companion computer sending a trajectory would. Off: position only (PX4 lags a moving target)."""

    command_port: int | None = 14600
    """UDP port (localhost) for ``scripts/drone_cmd.py``; None: no command port."""

    px4_dir: str | None = None
    """PX4-Autopilot folder; None: ``$PX4_AUTOPILOT_DIR`` or ``~/PX4-Autopilot``."""

    airframe: str = "gazebo-classic_iris"
    """PX4 SITL airframe (``ROMFS/px4fmu_common/init.d-posix/airframes/10015_gazebo-classic_iris``)."""

    params: dict = {}
    """PX4 parameter overrides (after the motion-capture EKF2 values and the ones computed from the sim)."""

    sensors: dict | None = None
    """Overrides of :data:`drone_grasp_rl.px4.sensors.DEFAULT_SENSORS` (top-level keys)."""

    max_envs: int = 16
    """Guard against starting one PX4 per environment of a training-sized run."""

    instance_offset: int = 0
    """PX4 instance of environment i = ``instance_offset + i`` (ports offset the same way)."""

    sim_port: int = 4560
    offboard_port: int = 14540
    setpoint_hz: float = 20.0
    retry_sec: float = 1.0
    lockstep_timeout: float = 10.0
    log_dir: str | None = None
    """Folder for PX4 working folders and flight logs (``.ulg``); None: ``outputs/px4`` of the repository."""

    seed: int = 0
    """Sensor noise seed (environment i uses ``seed + i``)."""

    rotor_body_names: tuple[str, ...] = ("rotor0", "rotor1", "rotor2", "rotor3")
    """Rotor bodies in PX4 motor order."""

    rotor_directions: tuple[float, ...] = (-1.0, -1.0, 1.0, 1.0)
    """Reaction torque sign per rotor (the Pegasus Iris); must match the airframe's ``CA_ROTORi_KM`` signs
    (KM > 0 <-> -1)."""

    rotor_constant: float = ROTOR_CONSTANT
    rolling_moment_coefficient: float = ROLLING_MOMENT_COEFFICIENT
    max_rotor_velocity: float = MAX_ROTOR_VELOCITY
    motor_tau_up: float = 0.0125
    """Rotor speed-up time constant [s] (PX4 Gazebo motor model default)."""

    motor_tau_down: float = 0.025
    input_offset: tuple[float, ...] = (0.0,)
    input_scaling: tuple[float, ...] = (1000.0,)
    zero_position_armed: tuple[float, ...] = (100.0,)
    """Motor command u in [0, 1] -> rotor speed ``(u + offset) scaling + zero_position_armed`` [rad/s] when armed
    (Pegasus Iris; one value for all rotors or one per rotor)."""

    rotor_geometry_from_sim: bool = True
    """Set ``CA_ROTORi_PX/PY`` from the rotor positions in the USD."""

    rate_gain_scaling: bool = True
    """Scale ``MC_*RATE_K`` by inertia, arm length and rotor strength from the reference drone below."""

    reference_inertia: tuple[float, float, float] = (0.029125, 0.029125, 0.055225)
    """[kg m^2] PX4 Gazebo Iris (sitl_gazebo iris.sdf), whose gains the airframe has."""

    reference_arm_xy: tuple[float, float] = (0.13135, 0.21265)
    """[m] mean rotor |x|, |y| of the 1.0x Pegasus Iris (FRD)."""

    reference_hover_thrust_slope: float = 2.0 * ROTOR_CONSTANT * _IRIS_HOVER_OMEGA * 1000.0
    """[N per unit motor command] thrust change of one rotor per motor command around hover for the 0.75x Iris (8.2),
    with which the scaling was checked; a drone with a smaller slope gets larger roll / pitch gains."""

    reference_hover_moment_slope: float = 2.0 * ROLLING_MOMENT_COEFFICIENT * _IRIS_HOVER_OMEGA * 1000.0
    """[N m per unit motor command] the same for the rotor reaction torque (yaw gain)."""

    takeoff_lift: float = 0.05
    """[m] held this far below the target before takeoff (PX4 takes off when the setpoint is above the drone)."""

    ready_pos_tol: float = 0.03
    ready_speed_tol: float = 0.1
    ready_time: float = 1.0
    """Ready after this long [s] within ``ready_pos_tol`` [m] and ``ready_speed_tol`` [m/s] of the target."""

    reset_settle_time: tuple[float, float] = (0.5, 8.0)
    """[s] On a reset PX4 flies the twin alone (no physics step) until it has hovered within ``reset_settle_tol`` of its
    hold point for the first time span (at most the second); then the simulated drone takes over at the reset pose.
    Handing over earlier, while PX4's integrators still unwind from braking, let the drone drift 4-9 cm."""

    reset_settle_tol: tuple[float, float, float, float] = (0.03, 0.02, math.radians(1.0), 0.05)
    """Twin hover tolerances: distance from the hold point [m], speed [m/s], tilt [rad], body rate [rad/s]. The twin
    can hover calmly 1-2.5 cm off its hold point (PX4's integrators); the frame shift makes that offset harmless."""

    rc_env: int = 0
    """Setpoint ``rc``: the environment the transmitter flies."""

    rc_port: str | None = None
    """Setpoint ``rc``: serial port of the Pico; None: :data:`drone_grasp_rl.px4.rc.DEFAULT_RC` ``port``; ``"script"``:
    sticks set by a test script (:class:`drone_grasp_rl.px4.rc.ScriptedRcInput`)."""

    require_deploy: bool = False
    """The policy only acts after :meth:`DronePX4Controller.request_deploy` (key Z, ``drone_cmd.py deploy``), again
    after each reset; the script running the policy masks its actions with :attr:`DronePX4Controller.deployed`."""


def px4_controller_from(hover_cfg: DroneHoverControllerCfg, **overrides) -> DronePX4ControllerCfg:
    """A :class:`DronePX4ControllerCfg` with the task's hover settings (asset, presets, base following, drag, judge),
    for ``env_cfg.actions.drone_hover = px4_controller_from(env_cfg.actions.drone_hover)``.

    The disturbance force is turned off unless ``disturbance_std`` is given: it stands in for the hover wobble the
    geometric controller lacks, and PX4 already wobbles (static hover RMS about 20 mm). With the training value
    (0.1 N, 0.5 s) PX4 drifted 6-9 cm and the drone_knocked limit (10 cm) ended most episodes.
    """
    shared = {k: getattr(hover_cfg, k) for k in DroneHoverControllerCfg.__dataclass_fields__ if k != "class_type"}
    shared["mode"] = "fly"
    shared["disturbance_std"] = 0.0
    return DronePX4ControllerCfg(**{**shared, **overrides})
