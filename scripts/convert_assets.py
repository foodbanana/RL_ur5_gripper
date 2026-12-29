"""Convert the source robot descriptions in ``assets/data/source`` to USD.

The generated USD is committed (Git LFS), so training never converts at run time. Re-run this
script only when the source URDF or the options below change. It produces the same output on any
machine because it reads only files inside this repository.

Options mirror the Isaac Sim 6.1 import used by data_collection_ur5_gripper
(no fixed-joint merging, no collision from visuals, no self collision, no mesh merging,
base not fixed at import time; the scene decides how the base is held).

After the conversion the script stiffens the gripper's mimic coupling for Newton (see ``stiffen_gripper_mimic``) and
filters the colliders of bolted bodies that touch (``filter_bolted_pairs``); ``--fixups_only`` applies only these to
the committed USD, without converting (no simulator needed).

Assets (``--assets``, default ``ur5_rh_p12_d435i`` so that a plain run never rewrites another asset):

- ``ur5_rh_p12_d435i``: v1 robot, UR5 + RH-P12-RN(A) + D435i (``source/ur5_rh_p12_d435i``)
- ``rh_p12_rn_a``: the RH-P12-RN(A) gripper alone (``source/rh_p12_rn_a``), for v2 and gripper tests
- ``rb10_1300e``: the Rainbow Robotics RB10-1300 arm alone (E-series model, ``source/rb10_1300e``), for v2
- ``rb10_1300e_rh_p12_d456``: the v2 arm assembly (RB10 + wrist mount v2 + gripper + D456); its URDF is written by
  ``scripts/build_arm_assembly_urdf.py``
- ``rb10_1300e_rh_p12_d456_v3_demo``: the same with wrist mount v3_demo (D456 upside down, USB-C plug on the camera
  body); ``scripts/build_arm_assembly_urdf.py --mount v3_demo``
- ``rb10_1300e_rh_p12_d456_v2_ra``: the same with wrist mount v2_ra (D456 upright as v2, right-angle USB-C plug head
  on the camera body); ``scripts/build_arm_assembly_urdf.py --mount v2_ra``

Usage (from the repository root):

    uv run --extra isaacsim python scripts/convert_assets.py
    uv run --extra isaacsim python scripts/convert_assets.py --assets rh_p12_rn_a
    uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e
    uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456
    uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v3_demo
    uv run --extra isaacsim python scripts/convert_assets.py --assets rb10_1300e_rh_p12_d456_v2_ra
    uv run python scripts/convert_assets.py --fixups_only --assets ur5_rh_p12_d435i rh_p12_rn_a
"""

import argparse
import re
import shutil
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.version import standalone_importers_available

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "src" / "drone_grasp_rl" / "assets" / "data"
ASSETS = (
    "ur5_rh_p12_d435i",
    "rh_p12_rn_a",
    "rb10_1300e",
    "rb10_1300e_rh_p12_d456",
    "rb10_1300e_rh_p12_d456_v3_demo",
    "rb10_1300e_rh_p12_d456_v2_ra",
)
"""Convertible assets: source ``source/<name>/urdf/<name>.urdf`` -> ``robots/<name>/<name>/<name>.usda``."""
GRIPPER_ASSETS = (
    "ur5_rh_p12_d435i",
    "rh_p12_rn_a",
    "rb10_1300e_rh_p12_d456",
    "rb10_1300e_rh_p12_d456_v3_demo",
    "rb10_1300e_rh_p12_d456_v2_ra",
)
"""Assets that contain the gripper (its mimic fixup)."""
BOLTED_PAIRS = {
    "rb10_1300e_rh_p12_d456": [("link6", "wrist_mount")],
    "rb10_1300e_rh_p12_d456_v3_demo": [("link6", "wrist_mount")],
    "rb10_1300e_rh_p12_d456_v2_ra": [("link6", "wrist_mount")],
}
"""Bodies bolted together whose colliders touch although no joint connects them directly (``link6`` -> ``tool_flange``
-> ``wrist_mount``: the mount sits on the flange face). With self collisions on (``assets/arms.py``) PhysX and Newton
would make permanent contacts between them, so each pair gets ``physics:filteredPairs``."""

parser = argparse.ArgumentParser(description="Convert the project's source assets to USD.")
parser.add_argument("--assets", nargs="+", choices=ASSETS, default=["ur5_rh_p12_d435i"], help="Assets to convert.")
parser.add_argument("--fixups_only", action="store_true", help="Only re-apply the post-conversion fixups.")
add_launcher_args(parser)
args_cli = parser.parse_args()
# The URDF importer runs inside Kit unless the standalone importers extra is installed.
args_cli.require_kit = not standalone_importers_available()
args_cli.physics = "isaacsim_physx" if args_cli.require_kit else "newton_mjwarp"

from isaaclab.physics import PhysicsCfg  # noqa: E402
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402


def make_paths_relative(out_dir: Path) -> None:
    """Replace the absolute repository path the converter writes into text outputs.

    ``config.yaml`` records the input/output paths and USD layers carry a ``doc`` string with the
    composed stage path. Neither is needed at run time, but absolute paths break the rule that the
    repository holds no machine-specific paths.
    """
    root = str(REPO_ROOT) + "/"
    for path in out_dir.rglob("*"):
        if path.is_file() and path.suffix in (".yaml", ".usda"):
            text = path.read_text()
            # Also drop the random suffix of the converter's temp folder so re-runs are byte-identical.
            new_text = re.sub(r"\.asset-transformer-[A-Za-z0-9_]+", ".asset-transformer", text.replace(root, ""))
            if new_text != text:
                path.write_text(new_text)


GRIPPER_FOLLOWERS = ("rh_r2", "rh_l1", "rh_l2")
MIMIC_SOLREF = (0.005, 1.0)
"""MuJoCo equality time constant [s] and damping ratio of the gripper mimic coupling (default 0.02, 1)."""
MIMIC_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
"""MuJoCo equality impedance (default 0.9, 0.95, ...): 0.99 lets the coupling carry the grasp force."""


def stiffen_gripper_mimic(out_dir: Path, name: str) -> None:
    """Author a stiffer MuJoCo equality on the gripper's mimic followers in the ``mujoco`` physics variant.

    Newton turns each ``NewtonMimicAPI`` follower into a MuJoCo joint equality with the default softness. Only the
    leader ``rh_r1_joint`` is driven, so the grasp force reaches the other three fingers through that coupling, and
    with the default the fingers drifted apart while squeezing the drone (joints 42 / 32 / 81 / 72 deg instead of
    16 deg each as on PhysX); the leader then read as nearly closed and the judge never saw a grasp.
    ``MjcEqualityJointAPI`` keeps the same mimic (``newton:mimicJoint``) and adds ``mjc:solref`` / ``mjc:solimp``.
    PhysX uses the ``physx`` variant and is unaffected.
    """
    layer = out_dir / name / "payloads" / "Physics" / "mujoco.usda"
    text = layer.read_text()
    solref = ", ".join(f"{v:g}" for v in MIMIC_SOLREF)
    solimp = ", ".join(f"{v:g}" for v in MIMIC_SOLIMP)
    for joint in GRIPPER_FOLLOWERS:
        # the block the converter writes for a follower joint (re-runs: a block already fixed is rewritten)
        block = re.compile(
            rf'( *)over "{joint}" \(\n( *)delete apiSchemas = (\[[^\]\n]*\])\n *prepend apiSchemas = \[[^\]\n]*\]\n'
            rf" *\)\n *\{{\n(?: *double\[\] mjc:sol(?:ref|imp) = \[[^\]\n]*\]\n)* *\}}"
        )
        match = block.search(text)
        if match is None:
            raise RuntimeError(f"{layer.name}: no over block for {joint}")
        ind, inner = match.group(1), match.group(2)
        new = (
            f'{ind}over "{joint}" (\n'
            f"{inner}delete apiSchemas = {match.group(3)}\n"
            f'{inner}prepend apiSchemas = ["MjcJointAPI", "MjcEqualityJointAPI"]\n'
            f"{ind})\n{ind}{{\n"
            f"{inner}double[] mjc:solref = [{solref}]\n"
            f"{inner}double[] mjc:solimp = [{solimp}]\n"
            f"{ind}}}"
        )
        text = text[: match.start()] + new + text[match.end() :]
    layer.write_text(text)
    print(f"[convert_assets] stiffer gripper mimic (solref {MIMIC_SOLREF}, solimp {MIMIC_SOLIMP}) in {layer.name}")


def filter_bolted_pairs(out_dir: Path, name: str) -> None:
    """Author ``UsdPhysics.FilteredPairsAPI`` for :data:`BOLTED_PAIRS` in the shared physics layer (both variants)."""
    from pxr import Sdf, Usd, UsdPhysics  # after the app started (Kit's USD, not the pip one)

    layer = out_dir / name / "payloads" / "Physics" / "physics.usda"
    stage = Usd.Stage.Open(str(layer))
    paths = {p.GetName(): p.GetPath() for p in stage.TraverseAll() if p.HasAPI(UsdPhysics.RigidBodyAPI)}  # overs
    for a, b in BOLTED_PAIRS[name]:
        rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(paths[a])).CreateFilteredPairsRel()
        rel.SetTargets([Sdf.Path(paths[b])])
    stage.GetRootLayer().Save()
    print(f"[convert_assets] filtered bolted pairs {BOLTED_PAIRS[name]} in {layer.name}")


def convert(name: str) -> None:
    """Convert ``source/<name>`` to ``robots/<name>`` with the options of the old Isaac Sim 6.1 import."""
    urdf = DATA_DIR / "source" / name / "urdf" / f"{name}.urdf"
    out = DATA_DIR / "robots" / name
    if out.exists():
        # The converter writes "<name>_1" next to an existing output instead of replacing it.
        shutil.rmtree(out)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(out),
        force_usd_conversion=True,
        fix_base=False,
        merge_fixed_joints=False,
        collision_from_visuals=False,
        collision_type="Convex Hull",
        self_collision=False,
        merge_mesh=False,
        robot_type="Manipulator",
        # Gains are set by the actuator groups (robots.py, grippers.py); the USD only needs position drives.
        joint_drive=UrdfConverterCfg.JointDriveCfg(target_type="position"),
    )
    converter = UrdfConverter(cfg)
    make_paths_relative(out)
    if name in GRIPPER_ASSETS:
        stiffen_gripper_mimic(out, name)
    if name in BOLTED_PAIRS:
        filter_bolted_pairs(out, name)
    print(f"[convert_assets] {name} USD: {Path(converter.usd_path).relative_to(REPO_ROOT)}")


def main():
    if args_cli.fixups_only:
        for name in args_cli.assets:
            if name in GRIPPER_ASSETS:
                stiffen_gripper_mimic(DATA_DIR / "robots" / name, name)
            if name in BOLTED_PAIRS:
                filter_bolted_pairs(DATA_DIR / "robots" / name, name)
        return
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli):
        # Post-process inside the block: closing the Kit app on exit also ends the process.
        for name in args_cli.assets:
            convert(name)


if __name__ == "__main__":
    main()
