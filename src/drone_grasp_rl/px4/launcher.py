# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Find the PX4-Autopilot build (outside the repository) and run PX4 SITL processes.

PX4 is not part of this repository. It is cloned and built once per machine (``INSTALL.md``, "PX4 SITL"):

    git clone --branch v1.16.0 --recursive https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot
    cd ~/PX4-Autopilot && make px4_sitl_default none

The folder is found from, in order: the ``px4_dir`` argument (config / CLI), the ``PX4_AUTOPILOT_DIR`` environment
variable, ``~/PX4-Autopilot``. The tested version is :data:`PX4_VERSION`; another version only gives a warning.

Each drone gets its own PX4 process (``-i <instance>``, ports offset by the instance). Its working folder (parameters,
``.ulg`` flight logs, console log) is a new folder under ``outputs/px4/`` of the repository. The process gets SIGKILL
when the simulator dies (``PR_SET_PDEATHSIG``), so no PX4 is left running after a crash.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import warnings
from pathlib import Path

PX4_VERSION = "v1.16.0"
"""PX4-Autopilot tag that the data collection repo and this port were tested with (Pegasus Simulator's version)."""

PX4_DIR_ENV = "PX4_AUTOPILOT_DIR"
DEFAULT_PX4_DIR = "~/PX4-Autopilot"
SETUP_HINT = (
    "Build PX4 SITL once (INSTALL.md, 'PX4 SITL'): git clone --branch v1.16.0 --recursive "
    "https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot && cd ~/PX4-Autopilot && make px4_sitl_default none. "
    f"Another folder: set {PX4_DIR_ENV} or pass px4_dir."
)


def resolve_px4_dir(px4_dir: str | None = None) -> Path:
    """The PX4-Autopilot folder: argument, else ``$PX4_AUTOPILOT_DIR``, else ``~/PX4-Autopilot``."""
    raw = px4_dir or os.environ.get(PX4_DIR_ENV) or DEFAULT_PX4_DIR
    return Path(raw).expanduser().resolve()


def px4_version(px4_dir: Path) -> str | None:
    """``git describe --tags`` of the PX4 folder, or None when it is not a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(px4_dir), "describe", "--tags"], capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def check_px4_build(px4_dir: str | None = None, airframe: str | None = None) -> dict:
    """Check that PX4 SITL is built and return its paths: ``dir``, ``binary``, ``romfs``, ``rcs``, ``version``.

    Raises:
        FileNotFoundError: The folder, the SITL binary or the start script is missing (with the build command).
        ValueError: ``airframe`` is not one of the PX4 SITL airframes.
    """
    root = resolve_px4_dir(px4_dir)
    binary = root / "build/px4_sitl_default/bin/px4"
    romfs = root / "ROMFS/px4fmu_common"
    rcs = romfs / "init.d-posix/rcS"
    for path in (root, binary, rcs):
        if not path.exists():
            raise FileNotFoundError(f"PX4 SITL not found: {path} is missing. {SETUP_HINT}")
    if airframe is not None:
        names = [p.name.split("_", 1)[-1] for p in (romfs / "init.d-posix/airframes").iterdir()]
        if airframe not in names:
            raise ValueError(f"PX4 airframe '{airframe}' is not in {romfs / 'init.d-posix/airframes'}")
    version = px4_version(root)
    if version is not None and version != PX4_VERSION:
        warnings.warn(
            f"PX4 at {root} is {version}; tested with {PX4_VERSION} (gains and parameters may differ)", stacklevel=2
        )
    return {"dir": root, "binary": binary, "romfs": romfs, "rcs": rcs, "version": version}


def _runpath(binary: Path) -> list[str]:
    """RUNPATH / RPATH folders stored in the binary (``readelf -d``); empty if readelf is missing."""
    try:
        out = subprocess.run(["readelf", "-d", str(binary)], capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    dirs = []
    for line in out.stdout.splitlines():
        if "(RUNPATH)" in line or "(RPATH)" in line:
            dirs += line.split("[", 1)[1].rsplit("]", 1)[0].split(":")
    return [d for d in dirs if d]


def library_env(binary: Path, env: dict | None = None) -> dict:
    """Environment in which the PX4 binary finds all its shared libraries.

    A PX4 build made in a shell where ROS 2 (Jazzy) was sourced links the Gazebo bridge against ROS's ``gz_*_vendor``
    libraries. The binary's RUNPATH lists their folders, but RUNPATH does not apply to the libraries' own
    dependencies (``libgz-transport`` needs ``libgz-utils2``), so PX4 fails to start unless ROS is sourced. The
    folders from the binary's RUNPATH are therefore added to ``LD_LIBRARY_PATH`` of the PX4 process only.

    Raises:
        RuntimeError: Libraries are still missing (``ldd``), with the fix.
    """
    env = dict(os.environ if env is None else env)
    extra = [d for d in _runpath(binary) if os.path.isdir(d)]
    if extra:
        env["LD_LIBRARY_PATH"] = ":".join(extra + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    try:
        out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, timeout=10, env=env).stdout
    except (OSError, subprocess.SubprocessError):
        return env
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    if missing:
        raise RuntimeError(
            f"PX4 SITL cannot load {missing}. The build links libraries that are not on this machine (often the "
            "Gazebo bridge built against a sourced ROS 2). Rebuild PX4 in a shell without ROS sourced "
            "(make distclean && make px4_sitl_default none), or source the environment it was built in."
        )
    return env


def _die_with_parent():
    """In the PX4 child: SIGKILL when the parent (the simulator) dies (Linux ``prctl(PR_SET_PDEATHSIG)``).

    Isaac Sim's fast shutdown can skip ``atexit``; this is the main guard against orphaned PX4 processes. SIGKILL, not
    SIGTERM: a PX4 SITL whose simulator link is gone does not finish on SIGTERM (seen with v1.16.0).
    """
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1


def running_px4(binary: Path, instance: int) -> list[int]:
    """PIDs of processes running ``binary`` with ``-i instance`` (from ``/proc/*/cmdline``)."""
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as fh:
                argv = fh.read().split(b"\0")
        except OSError:
            continue
        if argv and argv[0].decode(errors="ignore") == str(binary) and b"-i" in argv:
            i = argv.index(b"-i")
            if i + 1 < len(argv) and argv[i + 1] == str(instance).encode():
                pids.append(int(d))
    return pids


class PX4Launcher:
    """One PX4 SITL process: ``PX4_SIM_MODEL=<airframe> px4 ROMFS/px4fmu_common -s rcS -i <instance> -d``.

    Parameters are passed as ``PX4_PARAM_<NAME>=<value>`` environment variables, which the PX4 ``rcS`` applies on top
    of the airframe defaults.
    """

    def __init__(self, build: dict, airframe: str, instance: int, run_dir: Path, params: dict | None = None):
        self.build, self.airframe, self.instance = build, airframe, int(instance)
        self.run_dir = Path(run_dir)
        self.params = dict(params or {})
        self.proc = None
        self._log = None

    def launch(self):
        other = running_px4(self.build["binary"], self.instance)
        if other:
            raise RuntimeError(
                f"PX4 instance {self.instance} is already running (pid {other}). "
                f"If no other simulator uses it: kill {' '.join(map(str, other))}"
            )
        self.run_dir.mkdir(parents=True, exist_ok=False)
        env = library_env(self.build["binary"])
        env["PX4_SIM_MODEL"] = self.airframe
        for k, v in self.params.items():
            env[f"PX4_PARAM_{k}"] = str(v)
        with open(self.run_dir / "params.txt", "w") as fh:
            fh.writelines(f"{k} {v}\n" for k, v in sorted(self.params.items()))
        self._log = open(self.run_dir / "px4_console.log", "w")  # noqa: SIM115  (open while PX4 runs)
        cmd = [str(self.build["binary"]), str(self.build["romfs"]), "-s", str(self.build["rcs"])]
        self.proc = subprocess.Popen(
            [*cmd, "-i", str(self.instance), "-d"],
            cwd=self.run_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            preexec_fn=_die_with_parent,
        )
        atexit.register(self.kill)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def kill(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None
