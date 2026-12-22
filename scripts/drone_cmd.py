"""Command the PX4-flown drones of a running evaluation (``--drone_controller px4``) from another terminal.

The simulator keeps sending PX4 its offboard setpoints; this only changes the target the simulator sends (as a person
gives high-level commands to a companion computer). Positions are in the robot base frame [m] (the frame of the
drone targets in ``tasks/grasp/grasp_env_cfg.py``). ``goto`` / ``nudge`` / ``preset`` / ``clear`` need
``--px4_setpoint command``; the new target and preset also apply to the following episodes (each starts with the
drone hovering there) until ``clear``.

Usage (only the standard library is needed, any Python 3 works):

    python scripts/drone_cmd.py status
    python scripts/drone_cmd.py goto 0.60 0.10 0.80 [--env 0]     # all environments without --env
    python scripts/drone_cmd.py nudge 0 0 0.05                     # 5 cm up from the current target
    python scripts/drone_cmd.py preset small                       # hover motion: static, small, mid, big
    python scripts/drone_cmd.py clear                              # back to the reset targets and random presets
    python scripts/drone_cmd.py deploy                             # rc_deploy.py: start the policy (key Z)
    python scripts/drone_cmd.py kill                               # rc_deploy.py: stop the drone motors (key X)
"""

import argparse
import json
import socket
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=14600, help="Command port of the evaluation (command_port).")
    ap.add_argument("--timeout", type=float, default=3.0, help="Wait this long for the answer [s].")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Phase, PX4 mode, armed, estimate and target of each drone.")
    for name, what in (
        ("goto", "Target position x y z (robot base frame)."),
        ("nudge", "Move the target by dx dy dz."),
    ):
        p = sub.add_parser(name, help=what)
        for axis in "xyz":
            p.add_argument(axis, type=float)
        p.add_argument("--env", type=int, default=None)
    p = sub.add_parser("preset", help="Hover motion preset.")
    p.add_argument("name", choices=("static", "small", "mid", "big"))
    p.add_argument("--env", type=int, default=None)
    p = sub.add_parser("clear", help="Forget the commands (from the next episode).")
    p.add_argument("--env", type=int, default=None)
    p = sub.add_parser("deploy", help="rc_deploy.py: start the policy (key Z).")
    p.add_argument("--env", type=int, default=None)
    p = sub.add_parser("kill", help="rc_deploy.py: stop the drone motors (key X).")
    p.add_argument("--env", type=int, default=None)
    a = ap.parse_args()

    req = {"cmd": a.cmd}
    if a.cmd in ("goto", "nudge"):
        req["pos" if a.cmd == "goto" else "delta"] = [a.x, a.y, a.z]
    if a.cmd == "preset":
        req["name"] = a.name
    if getattr(a, "env", None) is not None:
        req["env"] = a.env
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(a.timeout)
    sock.sendto(json.dumps(req).encode(), ("127.0.0.1", a.port))
    try:
        data, _ = sock.recvfrom(65536)
    except TimeoutError:
        print(f"no answer in {a.timeout} s: is an evaluation with --drone_controller px4 running (port {a.port})?",
              file=sys.stderr)  # fmt: skip
        return 2
    res = json.loads(data.decode())
    print(json.dumps(res, indent=1))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
