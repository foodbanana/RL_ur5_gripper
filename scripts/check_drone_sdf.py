"""Check the Gazebo drone models (``scripts/build_drone_sdf.py``) in gz-sim: SDF validity and the resting pose.

Needs Gazebo (gz-sim 8, Harmonic) on PATH, e.g. a shell with ROS 2 Jazzy sourced; plain Python 3, no repository
environment (run with ``python3``, not ``uv run``). Nothing outside a temporary folder is written, and the test world
runs in its own transport partition (``GZ_PARTITION``), so a Gazebo already running on the machine is not disturbed.

Per model: ``gz sdf -k``, then the drone (plugins stripped) is dropped from 0.15 m onto a ground plane in a world with
the sim2sim physics (DART + bullet collision detector, 240 Hz, friction 1) and must come to rest like in Isaac
(``scripts/check_drones.py``): SPRY+ origin 49.0 mm above the ground, level; Mavic 3 51.2 mm, 4.4 deg nose up.

    python3 scripts/check_drone_sdf.py              # committed models incl. marker variants (+ local Mavic 3 mesh)
"""

import contextlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "src/drone_grasp_rl/assets/data/drones"
MODELS = {  # model folder -> (origin height [mm], pitch [deg], negative = nose up)
    DATA / "spry_plus/gazebo/spry_plus": (49.0, 0.0),
    DATA / "spry_plus/gazebo/spry_plus_aruco": (49.0, 0.0),
    DATA / "mavic3/gazebo/mavic3": (51.2, -4.4),
    DATA / "mavic3/local/gazebo/mavic3_mesh": (51.2, -4.4),
}
TOL_MM, TOL_DEG, SETTLE_S = 1.0, 0.3, 30

WORLD = """<?xml version="1.0"?>
<sdf version="1.9"><world name="drone_check">
  <physics name="240hz" type="dart"><max_step_size>0.004166666666666667</max_step_size>
    <real_time_factor>0</real_time_factor><dart><collision_detector>bullet</collision_detector></dart></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <model name="ground"><static>true</static><link name="link">
    <collision name="c"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
      <surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision></link></model>
{includes}
</world></sdf>
"""


def run(cmd, env, **kw):
    return subprocess.run(cmd, env=env, capture_output=True, text=True, **kw)


def poses(text: str) -> tuple[float, dict]:
    """``gz topic -e`` of dynamic_pose/info -> (sim time [s], {model: (z [mm], roll, pitch [deg])})."""
    t = re.search(r"\bsec: (\d+)", text)
    out = {}
    for blk in text.split("pose {")[1:]:
        m = re.search(r'name: "([^"]+)"', blk)
        if not m:
            continue

        def g(sec, a, blk=blk):
            b = re.search(sec + r" \{(.*?)\}", blk, re.S)
            if not b:
                return 1.0 if (sec == "orientation" and a == "w") else 0.0
            v = re.search(rf"\b{a}: ([-\d.e]+)", b.group(1))
            return float(v.group(1)) if v else 0.0

        x, y, z, w = (g("orientation", a) for a in "xyzw")
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        out[m.group(1)] = (g("position", "z") * 1000, roll, pitch)
    return (int(t.group(1)) if t else 0), out


def main():
    if shutil.which("gz") is None:
        sys.exit("gz not on PATH: source the Gazebo / ROS 2 environment first")
    models = {p: v for p, v in MODELS.items() if (p / "model.sdf").exists()}
    tmp = Path(tempfile.mkdtemp(prefix="drone_sdf_check_"))
    env = dict(os.environ, GZ_PARTITION=f"drone_sdf_check_{os.getpid()}")
    env["GZ_SIM_RESOURCE_PATH"] = os.pathsep.join([str(tmp), *(str(p.parent) for p in models)])
    results = []
    try:
        includes = []
        for i, p in enumerate(models):
            r = run(["gz", "sdf", "-k", str(p / "model.sdf")], env)
            results.append((f"{p.name}: gz sdf -k", "Valid" in r.stdout, (r.stdout + r.stderr).strip()[-200:]))
            s = (p / "model.sdf").read_text()
            s = re.sub(r"\s*<!--.*?-->", "", s, flags=re.S)
            s = re.sub(r"\s*<plugin .*?</plugin>", "", s, flags=re.S)  # sim2sim plugins need their workspace
            s = s.replace(f'<model name="{p.name}">', f'<model name="{p.name}_check">')
            d = tmp / f"{p.name}_check"
            d.mkdir()
            (d / "model.sdf").write_text(s)
            (d / "model.config").write_text(
                f'<?xml version="1.0"?><model><name>{p.name}_check</name><sdf version="1.9">model.sdf</sdf></model>'
            )
            includes.append(
                f"  <include><uri>model://{p.name}_check</uri><pose>0 {i * 0.9} 0.15 0 0 0</pose></include>"
            )
        (tmp / "world.sdf").write_text(WORLD.format(includes="\n".join(includes)))
        t_sim, rest = 0, {}
        with open(tmp / "server.log", "w") as log:
            server = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "1", str(tmp / "world.sdf")], env=env,
                                      stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
            try:
                t0 = time.time()
                while t_sim < SETTLE_S and time.time() - t0 < 300:
                    cmd = ["gz", "topic", "-e", "-t", "/world/drone_check/dynamic_pose/info", "-n", "1"]
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        t_sim, rest = poses(run(cmd, env, timeout=30).stdout)
            finally:
                server.terminate()
                try:
                    server.wait(10)
                except subprocess.TimeoutExpired:
                    server.kill()
        for p, (z_ref, pitch_ref) in models.items():
            got = rest.get(f"{p.name}_check")
            if got is None:
                results.append((f"{p.name}: rest", False, "no pose from the server"))
                continue
            z, roll, pitch = got
            ok = abs(z - z_ref) < TOL_MM and abs(pitch - pitch_ref) < TOL_DEG and abs(roll) < TOL_DEG
            msg = f"origin {z:.1f} mm (Isaac {z_ref}), roll {roll:.2f}, pitch {pitch:.2f} deg (Isaac {pitch_ref})"
            results.append((f"{p.name}: rest at {t_sim} s", ok, msg))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for name, ok, msg in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    n = sum(ok for _, ok, _ in results)
    print(f"{n}/{len(results)} passed")
    sys.exit(0 if n == len(results) else 1)


if __name__ == "__main__":
    main()
