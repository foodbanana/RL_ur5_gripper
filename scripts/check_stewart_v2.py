"""Check the v2 Stewart platform (``assets/stewart_v2.py``) and the base IMU (``assets/base_imu.py``).

Spawns one version of the platform alone (no arm), an IMU on its top plate at the IMU offset, and prints PASS/FAIL:

1. names   joints and the top plate body exist; ``arm_mount`` / ``imu_link`` frames at their poses in the USD
2. rest    pose command zero for 1 s: top plate at the center pose (< 1 mm, < 0.05 deg), IMU reads +g (< 0.02 m/s^2)
           and no rotation (< 1e-3 rad/s)
3. track   (sim, real) v1 sine motion at full amplitude (``stewart.BIG_AMPLITUDE``): top plate pose error to the
           command (sim < 2 mm / 0.2 deg, real < 10 mm / 1 deg: the legs have dynamics)
           (stable) 4 s with the command at zero: drift < 1 mm / 0.05 deg
4. lever   pure rotation (yaw 0.3 rad at 0.5 Hz, roll 0.1 rad at 0.35 Hz): :class:`PoseDerivedImu` equals the
           ideal IMU of the commanded motion (specific force and angular velocity at the IMU point), RMS error < 5 %
           of the lever-arm accel / of the angular rate (real: 167 ms moving averages, < 15 %: the legs add small
           fast motion). The attitude :attr:`PoseDerivedImu.true_attitude` equals the top plate rotation of the
           previous step (< 0.05 deg: the float32 angle from acos resolves about 0.03 deg; the plate's own lag to
           the command is the track check's business, Newton about 0.27 deg here).
           Prints the error of Isaac Lab's ``ImuCfg`` for information. Both versions get velocity feedforward.
5. rate    :class:`BaseImuSampler` on :class:`PoseDerivedImu` gives 100 samples per second at 120 Hz physics;
           noisy minus clean has the model's standard deviation (within 30 %), for the attitude
           :attr:`BaseImuSampler.ahrs_attitude` too (white part, from the sample-to-sample change: the bias and
           drift barely move in 10 ms)

Usage (from the repository root):

    uv run --extra isaacsim python scripts/check_stewart_v2.py --backend isaacsim_physx --version sim
    uv run python scripts/check_stewart_v2.py --backend newton_mjwarp --version real
    # --version stable | sim | real; add --viz kit or --viz newton_gl to watch
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the v2 Stewart platform and the base IMU.")
parser.add_argument("--backend", default="isaacsim_physx", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--version", default="sim", choices=["stable", "sim", "real"])
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.physics = args_cli.backend

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402

from drone_grasp_rl.assets import stewart as st  # noqa: E402
from drone_grasp_rl.assets import stewart_v2 as sv  # noqa: E402
from drone_grasp_rl.assets.base_imu import (  # noqa: E402
    ATTITUDE_NOISE_MODELS,
    IMU_NOISE_MODELS,
    BaseImuSampler,
    PoseDerivedImu,
    base_imu_cfg,
    quat_to_rpy,
)
from drone_grasp_rl.physics import SIM_DT, DroneGraspPhysicsCfg  # noqa: E402

G = 9.81
physics_cfg = getattr(DroneGraspPhysicsCfg(), args_cli.backend)


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    stewart = sv.stewart_v2_cfg(args_cli.version)
    imu = base_imu_cfg("{ENV_REGEX_NS}/Stewart/" + sv.TOP_BODY)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) x, y, z, w -> (N, 3, 3)."""
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def rot_angle(r: torch.Tensor) -> torch.Tensor:
    """Angle [rad] of rotation matrices (N, 3, 3)."""
    c = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1.0, 1.0)
    return torch.acos(c)


def check_frames() -> tuple[bool, str]:
    from pxr import Usd, UsdGeom  # after the app started (Kit's USD, not the pip one)

    path = sv.STEWART_REAL_USD_PATH if args_cli.version == "real" else sv.STEWART_SIM_USD_PATH
    stage = Usd.Stage.Open(str(path))
    root = str(stage.GetDefaultPrim().GetPath())
    cache = UsdGeom.XformCache()
    top = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/{sv.TOP_BODY}"))
    msg, ok = [], True
    for frame, ref in ((sv.ARM_MOUNT_FRAME, sv.ARM_MOUNT_POS), (sv.IMU_FRAME, sv.IMU_POS_TOP)):
        prim = stage.GetPrimAtPath(f"{root}/{frame}")
        if not prim:
            return False, f"{frame} missing"
        local = (cache.GetLocalToWorldTransform(prim) * top.GetInverse()).ExtractTranslation()
        ok &= all(abs(a - b) < 1e-6 for a, b in zip(local, ref, strict=True))
        msg.append(f"{frame.split('/')[-1]}={tuple(round(v, 4) for v in local)}")
    return ok, " ".join(msg)


def main():
    with launch_simulation(cfg=physics_cfg, launcher_args=args_cli):
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device, physics=physics_cfg)
        )
        sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 1.0])
        scene = instantiate(CheckSceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        dev = sim.device
        stewart, imu = scene["stewart"], scene["imu"]
        origin = scene.env_origins[0]
        top_id = stewart.body_names.index(sv.TOP_BODY)
        offset = torch.tensor(sv.IMU_POS_TOP, device=dev)
        pose_imu = PoseDerivedImu(1, dev, SIM_DT)
        results = []

        # 1. names and frames
        joints = st_joints = sv.SIM_JOINTS if args_cli.version != "real" else [f"leg_{i}" for i in range(6)]
        missing = [n for n in joints if n not in stewart.joint_names]
        ok_f, msg_f = check_frames()
        print(f"[check] backend={args_cli.backend} version={args_cli.version} joints={stewart.joint_names}")
        results.append(("names", not missing and ok_f, f"missing={missing} {msg_f}"))
        drive_ids = [stewart.joint_names.index(n) for n in st_joints]

        def command(pose: torch.Tensor, pose_vel: torch.Tensor | None):
            if args_cli.version == "real":
                stewart.set_joint_position_target_index(target=sv.real_leg_targets(pose), joint_ids=drive_ids)
                if pose_vel is not None:  # leg speed feedforward (v2; v1 sends positions only)
                    stewart.set_joint_velocity_target_index(
                        target=sv.real_leg_velocity_targets(pose, pose_vel), joint_ids=drive_ids
                    )
                return
            pos, vel = sv.sim_joint_targets(pose, torch.zeros_like(pose) if pose_vel is None else pose_vel)
            stewart.set_joint_position_target_index(target=pos, joint_ids=drive_ids)
            stewart.set_joint_velocity_target_index(target=vel, joint_ids=drive_ids)

        def step(pose: torch.Tensor, pose_vel: torch.Tensor | None = None):
            command(pose, pose_vel)
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)
            pos_w = stewart.data.body_pos_w.torch[:, top_id].clone()
            quat_w = stewart.data.body_quat_w.torch[:, top_id].clone()
            gyro, acc = pose_imu.step(pos_w, quat_w)
            p, r = pos_w[0] - origin, quat_to_matrix(quat_w)[0]
            isaac = torch.cat([imu.data.ang_vel_b.torch[0], imu.data.lin_acc_b.torch[0]])
            return p, r, gyro[0], acc[0], isaac, pose_imu.true_attitude.clone()

        def pose_error(p, r, pose):
            ref_p = pose[0, :3] + torch.tensor([0.0, 0.0, st.HEIGHT], device=dev)
            ref_r = st.rotation(pose[0, 3:])
            return float((p - ref_p).norm()), math.degrees(float(rot_angle((ref_r.T @ r)[None])[0]))

        zero = torch.zeros(1, 6, device=dev)
        # 2. rest
        for _ in range(120):
            p, r, gyro, acc, *_ = step(zero)
            ep, er = pose_error(p, r, zero)
        acc_err = float((acc - torch.tensor([0.0, 0.0, G], device=dev)).norm())
        results.append(
            ("rest", ep < 1e-3 and er < 0.05 and acc_err < 0.02 and float(gyro.norm()) < 1e-3,
             f"pose err {ep * 1000:.3f} mm {er:.4f} deg, accel {[round(v, 4) for v in acc.tolist()]}, "
             f"|gyro| {float(gyro.norm()):.2e}")
        )  # fmt: skip

        # 3. tracking (sim / real) or holding (stable)
        motion = st.SineMotion(1, dev, generator=torch.Generator(device=dev).manual_seed(0))
        motion.reset(torch.arange(1, device=dev), torch.ones(1, device=dev))
        max_p = max_r = 0.0
        for k in range(int(6.0 / SIM_DT)):
            t = torch.tensor([(k + 1) * SIM_DT], device=dev)
            pose = zero if args_cli.version == "stable" else motion.pose(t)
            p, r, *_ = step(pose, torch.zeros_like(pose) if args_cli.version == "stable" else motion.velocity(t))
            if k * SIM_DT > 1.0:  # after the start transient
                ep, er = pose_error(p, r, pose)
                max_p, max_r = max(max_p, ep), max(max_r, er)
        lim = {"stable": (1e-3, 0.05), "sim": (2e-3, 0.2), "real": (10e-3, 1.0)}[args_cli.version]
        results.append(
            ("track" if args_cli.version != "stable" else "hold", max_p < lim[0] and max_r < lim[1],
             f"max pose err {max_p * 1000:.3f} mm {max_r:.4f} deg (limit {lim[0] * 1000:.0f} mm {lim[1]} deg)")
        )  # fmt: skip

        # 4. lever arm: pure rotation; PoseDerivedImu against the commanded motion, Isaac Lab's IMU for information
        for _ in range(240):  # back to rest
            step(zero)

        def rot_pose(t: float) -> torch.Tensor:
            # leg speeds up to 0.42 m/s, inside the real platform's 0.5 m/s (at 1 Hz the legs saturate)
            yaw = 0.3 * math.sin(2 * math.pi * 0.5 * t)
            roll = 0.1 * math.sin(2 * math.pi * 0.35 * t)
            ramp = float(st.ramp(torch.tensor(t), 1.0))
            return torch.tensor([[0.0, 0.0, 0.0, ramp * roll, 0.0, ramp * yaw]], device=dev)

        gvec = torch.tensor([0.0, 0.0, G], device=dev)

        def ideal(t: float, h: float = 1e-3) -> torch.Tensor:
            """Gyro, accel (6,) of the IMU point for the commanded pose at time t (fine central differences)."""
            rots = [st.rotation(rot_pose(t + d)[0, 3:]) for d in (-h, 0.0, h)]
            xs = [rr @ offset for rr in rots]
            acc_w = (xs[2] - 2 * xs[1] + xs[0]) / h**2 + gvec
            w = rots[2] @ rots[0].T
            om = torch.stack([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]]) / (4 * h)
            return torch.cat([rots[1].T @ om, rots[1].T @ acc_w])

        log, att_err, att_cmd, r_prev = [], [], [], None
        for k in range(int(8.0 / SIM_DT)):
            tk = (k + 1) * SIM_DT
            p, r, gyro, acc, isaac, att = step(rot_pose(tk), (rot_pose(tk + 1e-3) - rot_pose(tk - 1e-3)) / 2e-3)
            # PoseDerivedImu reads at the previous step (one step delay), Isaac Lab's IMU at this step
            log.append((torch.cat([gyro, acc]), ideal(tk - SIM_DT), isaac, ideal(tk)))
            if tk > 1.5:
                att_r = quat_to_matrix(att)[0]
                att_err.append(math.degrees(float(rot_angle((r_prev.T @ att_r)[None])[0])))
                cmd_r = st.rotation(rot_pose(tk - SIM_DT)[0, 3:])
                att_cmd.append(math.degrees(float(rot_angle((cmd_r.T @ att_r)[None])[0])))
            r_prev = r
        att_max, att_lim = max(att_err), 0.05
        keep = slice(int(1.5 / SIM_DT), None)  # after the ramp
        out, ref, isaac, ref_now = (torch.stack([x[i] for x in log])[keep] for i in range(4))
        # real: the legs add small fast motion (raw accel error about 12 % of the signal); compare 167 ms averages
        n = 20 if args_cli.version == "real" else 1

        def smooth(x):
            return torch.nn.functional.avg_pool1d(x.T[None], n, 1)[0].T

        def rms(x):
            return float(x.norm(dim=-1).pow(2).mean().sqrt())

        # lever-arm part of the ideal accel: ideal minus gravity in the plate frame (the plate origin does not move)
        g_plate = torch.stack([st.rotation(rot_pose(t)[0, 3:]).T @ gvec for t in
                               [(k + 1) * SIM_DT - SIM_DT for k in range(int(8.0 / SIM_DT))]])[keep]  # fmt: skip
        lever_rms = rms(smooth(ref[:, 3:] - g_plate))
        acc_err = rms(smooth(out[:, 3:]) - smooth(ref[:, 3:]))
        gyro_rms, gyro_err = rms(ref[:, :3]), rms(smooth(out[:, :3]) - smooth(ref[:, :3]))
        raw_err = rms(out[:, 3:] - ref[:, 3:])
        isaac_acc, isaac_gyro = rms(isaac[:, 3:] - ref_now[:, 3:]), rms(isaac[:, :3] - ref_now[:, :3])
        lim = 0.15 if n > 1 else 0.05
        results.append(
            ("lever",
             lever_rms > 0.2 and acc_err < lim * lever_rms and gyro_err < lim * gyro_rms and att_max < att_lim,
             f"ideal lever-arm accel rms {lever_rms:.3f}; PoseDerivedImu error accel {acc_err:.4f} m/s^2, "
             f"gyro {gyro_err:.4f} rad/s ({n}-step avg; raw accel {raw_err:.4f}), attitude max {att_max:.3f} deg "
             f"(to command {max(att_cmd):.3f}, info) | Isaac Lab ImuCfg error accel {isaac_acc:.3f}, "
             f"gyro {isaac_gyro:.3f} (info)")
        )  # fmt: skip

        # 5. 100 Hz sampling and noise on the live sensor
        sampler = BaseImuSampler(1, dev, SIM_DT, generator=torch.Generator(device=dev).manual_seed(1))
        sampler.reset()
        fresh, diffs, att_diffs = 0, [], []
        for _ in range(int(10.0 / SIM_DT)):
            _, _, gyro, acc, _, att = step(zero)
            out = sampler.step(gyro[None], acc[None], att)
            if bool(sampler.fresh[0]):
                fresh += 1
                diffs.append(out[0] - torch.cat([gyro, acc]))
                att_diffs.append(quat_to_rpy(sampler.ahrs_attitude)[0] - quat_to_rpy(att)[0])
        d = torch.stack(diffs)
        d = d - d.mean(0)  # remove the (slowly varying) bias
        spec = IMU_NOISE_MODELS["gazebo"]
        std_g, std_a = float(d[:, :3].std()), float(d[:, 3:].std())
        ok = fresh == 1000 and abs(std_g / spec["gyro"]["stddev"] - 1) < 0.3
        ok = ok and abs(std_a / spec["accel"]["stddev"] - 1) < 0.3
        a = torch.stack(att_diffs)
        white = (a[1:] - a[:-1]).std(0) / math.sqrt(2)  # rad, roll pitch yaw
        aspec = ATTITUDE_NOISE_MODELS["ahrs"]
        want = torch.tensor([aspec["tilt"]["stddev"]] * 2 + [aspec["yaw"]["stddev"]], device=dev)
        ok = ok and bool(((white / want - 1).abs() < 0.3).all())
        white_deg = [round(math.degrees(v), 3) for v in white.tolist()]
        results.append(("rate", ok, f"{fresh} samples in 10 s, noise std gyro {std_g:.4f} accel {std_a:.4f}, "
                                    f"attitude white {white_deg} deg"))  # fmt: skip

        print("\n[check] ---- results ----")
        for name, passed, msg in results:
            print(f"[check] {'PASS' if passed else 'FAIL'} {name:7s} {msg}")
        print(f"[check] {sum(p for _, p, _ in results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
