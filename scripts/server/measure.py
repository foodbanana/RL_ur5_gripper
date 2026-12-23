"""Run one command and record which GPUs its processes use and how much memory they take.

    python scripts/server/measure.py --name <name> -- <command ...>

The command's output is shown live and saved to ``outputs/server_bench/<name>.log``. Every
``--interval`` seconds ``nvidia-smi -q -d PIDS`` is read and the rows that belong to the command's
process tree are kept (the server has one shared account, so filtering by user would also catch
other people's jobs). At the end ``<name>.txt`` holds a short summary to paste back: exit code,
wall time, peak memory per GPU of our processes, the GPU Kit's renderer was active on, a warning if
any GPU other than ``CUDA_VISIBLE_DEVICES`` was used, and the Isaac Lab benchmark summary block if
the command printed one. Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def process_tree(root: int) -> set[int]:
    """PIDs of ``root`` and all its descendants (read from /proc)."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        # pid (comm) state ppid ... ; comm may contain spaces, so split after the last ')'
        pid = int(text.split(" ", 1)[0])
        ppid = int(text.rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(pid)
    tree, stack = set(), [root]
    while stack:
        pid = stack.pop()
        if pid not in tree:
            tree.add(pid)
            stack.extend(children.get(pid, []))
    return tree


ENUM_ONLY_MIB = 64
"""Largest graphics-only context on another GPU that counts as Kit's Vulkan device enumeration, not use [MiB].

At startup Kit opens every graphics GPU through Vulkan (which ignores CUDA_VISIBLE_DEVICES) and skips those without
a matching CUDA device. On the server that left a 10 MiB graphics context (type G, no compute) on the other RTX PRO
6000 while Kit's GPU table marked only ours active. Compute, more memory or Kit active there is a warning."""


def kit_active_gpus(lines: list[str], bus_to_index: dict[str, int]) -> list[int]:
    """nvidia-smi indices of the GPUs that Kit's startup GPU table marks active (``Yes: n``), matched by PCI bus.

    An entry is three table rows; the third holds the bus number (hex) in the Vendor-ID column."""
    by_bus = {int(bus.split(":")[1], 16): idx for bus, idx in bus_to_index.items() if bus.count(":") >= 2}
    active = []
    for i, line in enumerate(lines):
        if re.match(r"^\|\s*\d+\s*\|.*\|\s*Yes:\s*\d+\s*\|", line) and i + 2 < len(lines):
            cols = [c.strip() for c in lines[i + 2].split("|")]
            if len(cols) > 6 and re.fullmatch(r"[0-9a-fA-F]{1,4}", cols[6]):
                gpu = by_bus.get(int(cols[6], 16))
                if gpu is not None and gpu not in active:
                    active.append(gpu)
    return active


def gpu_index_by_bus() -> dict[str, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    table = {}
    for line in out.strip().splitlines():
        index, bus = (s.strip() for s in line.split(","))
        table[bus.upper()] = int(index)
    return table


def sample(bus_to_index: dict[str, int]) -> list[tuple[int, int, str, int]]:
    """(gpu index, pid, type C/G/C+G, used MiB) for every process on every GPU."""
    out = subprocess.run(["nvidia-smi", "-q", "-d", "PIDS"], capture_output=True, text=True).stdout
    rows, gpu, pid, kind = [], None, None, None
    for line in out.splitlines():
        if m := re.match(r"^GPU ([0-9A-Fa-f:.]+)\s*$", line):
            gpu = bus_to_index.get(m.group(1).upper())
        elif m := re.match(r"^\s+Process ID\s+:\s+(\d+)", line):
            pid = int(m.group(1))
        elif m := re.match(r"^\s+Type\s+:\s+(\S+)", line):
            kind = m.group(1)
        elif (m := re.match(r"^\s+Used GPU Memory\s+:\s+(\d+)\s+MiB", line)) and gpu is not None and pid is not None:
            rows.append((gpu, pid, kind or "?", int(m.group(1))))
            pid, kind = None, None
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of this measurement (file names)")
    parser.add_argument("--out_dir", default=str(REPO / "outputs" / "server_bench"))
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between nvidia-smi samples")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command after --")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, summary_path = out_dir / f"{args.name}.log", out_dir / f"{args.name}.txt"
    expected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    bus_to_index = gpu_index_by_bus()

    start = time.time()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    peak: dict[int, int] = {}  # gpu index -> peak MiB summed over our processes
    kinds: dict[int, set[str]] = {}
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            tree = process_tree(proc.pid)
            per_gpu: dict[int, int] = {}
            for gpu, pid, kind, mib in sample(bus_to_index):
                if pid in tree:
                    per_gpu[gpu] = per_gpu.get(gpu, 0) + mib
                    kinds.setdefault(gpu, set()).add(kind)
            for gpu, mib in per_gpu.items():
                peak[gpu] = max(peak.get(gpu, 0), mib)
            stop.wait(args.interval)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    lines: list[str] = []
    with open(log_path, "w") as log:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            lines.append(line.rstrip("\n"))
    code = proc.wait()
    stop.set()
    watcher.join()
    wall = time.time() - start

    report = [
        f"name      : {args.name}",
        f"command   : {' '.join(command)}",
        f"exit code : {code}",
        f"wall time : {wall / 60:.1f} min",
        f"GPU (CUDA_VISIBLE_DEVICES={expected})",
    ]
    if not peak:
        report.append("  no GPU process of this command was seen")
    for gpu in sorted(peak):
        report.append(
            f"  GPU {gpu}: peak {peak[gpu] / 1024:.2f} GiB ({peak[gpu]} MiB), types {'/'.join(sorted(kinds[gpu]))}"
        )
    active = kit_active_gpus(lines, bus_to_index)
    if active:
        report.append(f"  Kit renderer active on: GPU {', '.join(map(str, active))}")
    others = sorted(g for g in peak if expected and str(g) not in expected.split(","))
    enum_only = [g for g in others if kinds[g] == {"G"} and peak[g] <= ENUM_ONLY_MIB and active and g not in active]
    used = [g for g in others if g not in enum_only]
    for g in enum_only:
        report.append(
            f"  note: GPU {g} has a {peak[g]} MiB graphics context, no compute: Kit opening every graphics GPU at"
            " startup (expected on this server, not use)"
        )
    if used:
        report.append(f"  WARNING: also used GPU(s) {used}, not only {expected}")
    # Isaac Lab benchmark summary block ("==== / Runtime|Training summary: ... / ====")
    for i, line in enumerate(lines):
        if re.search(r"(Runtime|Training) summary:", line):
            block = []
            for follow in lines[i:]:
                if follow.startswith(" report:") or follow.startswith(" checkpoint:"):
                    break
                block.append(follow)
            report.append("benchmark :")
            for b in block:
                b = b.strip()
                if not b or set(b) <= {"=", "-"}:
                    continue
                # Isaac Lab reads row i of `nvidia-smi --query-gpu`, which ignores CUDA_VISIBLE_DEVICES:
                # with GPU 1 pinned, its row 0 is the other card (someone else's or idle), not ours.
                if b.startswith(("gpu_util", "gpu_mem")) and expected not in ("", "0"):
                    b += "   (not ours: Isaac Lab reads physical GPU 0, see GPU lines above)"
                report.append("  " + b)
            break
    else:
        tail = [ln for ln in lines if ln.strip()][-15:]
        report.append("last lines:")
        report.extend("  " + ln for ln in tail)
    summary_path.write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))
    print(f"\nsaved: {summary_path} (log: {log_path})")
    return code


if __name__ == "__main__":
    sys.exit(main())
