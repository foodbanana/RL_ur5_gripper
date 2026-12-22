"""Run one command and record which GPUs its processes use and how much memory they take.

    python scripts/server/measure.py --name <name> -- <command ...>

The command's output is shown live and saved to ``outputs/server_bench/<name>.log``. Every
``--interval`` seconds ``nvidia-smi -q -d PIDS`` is read and the rows that belong to the command's
process tree are kept (the server has one shared account, so filtering by user would also catch
other people's jobs). At the end ``<name>.txt`` holds a short summary to paste back: exit code,
wall time, peak memory per GPU of our processes, a warning if any GPU other than
``CUDA_VISIBLE_DEVICES`` was touched, and the Isaac Lab benchmark summary block if the command
printed one. Standard library only.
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


def gpu_index_by_bus() -> dict[str, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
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
        report.append(f"  GPU {gpu}: peak {peak[gpu] / 1024:.2f} GiB, types {'/'.join(sorted(kinds[gpu]))}")
    others = [g for g in peak if expected and str(g) not in expected.split(",")]
    if others:
        report.append(f"  WARNING: also used GPU(s) {others}, not only {expected}")
    # Isaac Lab benchmark summary block ("==== / Runtime|Training summary: ... / ====")
    for i, line in enumerate(lines):
        if re.search(r"(Runtime|Training) summary:", line):
            block = []
            for follow in lines[i:]:
                if follow.startswith(" report:") or follow.startswith(" checkpoint:"):
                    break
                block.append(follow)
            report.append("benchmark :")
            report.extend("  " + b.strip() for b in block if b.strip() and not set(b.strip()) <= {"=", "-"})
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
