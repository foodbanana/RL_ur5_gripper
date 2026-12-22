# Installation Guide (Isaac Lab 3.0.0 + Isaac Sim 6.2.0, uv)

How to reproduce this repository's RL environment on a fresh Ubuntu 24.04 machine.
All package versions are pinned in `pyproject.toml` + `uv.lock`, and the environment is installed only into the
project's `.venv` folder (no effect on the system Python or other projects).

## Tested configuration

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.4 LTS (x86_64) |
| GPU / driver | RTX 4070 Ti SUPER 16 GB / NVIDIA 595.x (CUDA 13.2) |
| uv | 0.12.17 |
| Python | 3.12 (downloaded and managed by uv) |
| Isaac Lab | 3.0.0 (wheel from NVIDIA's package index) |
| Isaac Sim | 6.2.0.0 (pip, `isaacsim` extra) |
| PyTorch | 2.11.0+cu130 |
| RL library | rsl-rl-lib 5.5.1 |

## 0. Prerequisites

- Ubuntu 24.04(recommended) or 22.04 , x86_64
- NVIDIA driver **580.65.06 or newer**, Turing or newer GPU (compute capability 7.5+)
- Disk: about 25 GB for the install (Isaac Sim ~17 GB + PyTorch, etc.) plus first-launch caches.
  **At least 50 GB free is recommended.**
- Internet access (pypi.nvidia.com, download.pytorch.org, pypi.org)

```bash
nvidia-smi                 # check the driver version
ldd --version | head -1    # GLIBC must be 2.35 or newer (24.04 ships 2.39)
df -h ~                    # check free disk space
```

## 1. Install basic tools

```bash
sudo apt update && sudo apt install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv into ~/.local/bin
source "$HOME/.local/bin/env"                       # or open a new terminal
uv --version
```

## 2. Clone the repository

```bash
mkdir -p ~/isaaclab_ws && cd ~/isaaclab_ws
git clone https://github.com/foodbanana/RL_ur5_gripper.git drone_grasp_rl
cd drone_grasp_rl
```

## 3. Install the environment (exactly as locked)

> Use a **new terminal where ROS 2 has not been sourced.**
> (`/opt/ros/jazzy/setup.bash` adds Python 3.12 package paths that can mix with `.venv`.)

```bash
uv sync --locked --extra isaacsim
```

- `--locked`: stops if the install would differ from `uv.lock`, so only the exact locked versions are installed.
- `--extra isaacsim`: includes Isaac Sim. **Always add it when running `uv sync`** (without it, Isaac Sim is removed).
- Downloading Isaac Sim and PyTorch takes a while.

## 4. Run the Isaac Sim patch script (required)

```bash
bash scripts/fix_isaacsim_fastfinder.sh
```

This works around an Isaac Sim 6.2 issue: Kit's FastFinder uses whichever of a same-named `.py` file and compiled
`.so` module it finds first. Depending on each machine's directory order, the issue may or may not appear; when it
does, about 40 extensions fail to load (`charset_normalizer.md.MessDetectorPlugin size changed ...`). The script only
renames those `.py` files so Kit loads the same file standard Python would, so it is safe to run on any machine.
To undo: `bash scripts/fix_isaacsim_fastfinder.sh --revert`

**Run the script again after recreating `.venv` or whenever `uv sync` reinstalls Isaac Sim packages.**

## 5. Verify the installation

```bash
# PyTorch + GPU
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.11.0+cu130 True

# Isaac Sim GUI (first launch can take 10+ minutes; EULA accepted automatically)
OMNI_KIT_ACCEPT_EULA=yes uv run --extra isaacsim isaacsim
#   Normal if the only console [Error] is "ROS2 Bridge startup failed" (ROS 2 environment not loaded)

# Registered tasks
uv run isaaclab list_envs --show_presets

# Newton backend: train -> play
uv run isaaclab train --rl_library rsl_rl --task DroneGraspRl-Balance-Cartpole
uv run isaaclab play  --rl_library rsl_rl --task DroneGraspRl-Balance-Cartpole --checkpoint latest --num_envs 16 --viz newton_gl

# PhysX backend (Isaac Sim): train -> play
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task DroneGraspRl-Balance-Cartpole physics=isaacsim_physx
uv run --extra isaacsim isaaclab play  --rl_library rsl_rl --task DroneGraspRl-Balance-Cartpole --checkpoint latest --num_envs 16 physics=isaacsim_physx --viz kit
```

Success: the last training log shows `Mean episode length: 300.00`, and the poles stay upright in the playback window.

## 6. PX4 SITL (optional, evaluation only)

Training always uses the built-in geometric hover controller. PX4 SITL is only needed to **evaluate** a policy with a
real flight stack flying the drone (`scripts/eval_policy.py --drone_controller px4`, `scripts/check_px4.py`, and the
optional Radiolink transmitter). PX4 is **not part of this repository**: it is cloned and built once per machine,
outside the repo. Follow these steps exactly so that it builds and behaves the same on every machine.

| Item | Pinned value |
|---|---|
| PX4-Autopilot | **v1.16.0** (the launcher warns if `git describe` reports another version) |
| Build target | `make px4_sitl_default none` (no Gazebo; Isaac Sim is the simulator) |
| Airframe | `gazebo-classic_iris` (10015); this repo sets rotor positions and rate gains from the drone asset at launch |
| Python link | `pymavlink==2.4.50` (the `px4` extra in `pyproject.toml`, locked in `uv.lock`) |
| Location | `~/PX4-Autopilot`, or any folder given by `PX4_AUTOPILOT_DIR` / `--px4_dir` |

### 6.1 Build PX4 (once per machine)

> Use a **new terminal where ROS 2 has not been sourced.** With `/opt/ros/jazzy/setup.bash` sourced, PX4's CMake
> picks up the Gazebo libraries of the ROS installation and the binary then depends on them at run time.

```bash
# PX4's own dependency script (system packages; needs sudo; outside this repository)
git clone --branch v1.16.0 --recursive https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot
bash ~/PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx --no-sim-tools

cd ~/PX4-Autopilot
make px4_sitl_default none          # builds build/px4_sitl_default/bin/px4, then starts PX4: stop it with Ctrl+C
git describe --tags                 # must print v1.16.0
```

- Clone **without `--depth`**. In a shallow clone the NuttX submodule has no tags and the version header step stops.
  If you already have a shallow clone, add the tag it looks for (it does not change the SITL build):
  `git -C ~/PX4-Autopilot/platforms/nuttx/NuttX/nuttx tag nuttx-11.0.0`
- If PX4 is somewhere else: `export PX4_AUTOPILOT_DIR=/path/to/PX4-Autopilot` (or pass `--px4_dir`).

### 6.2 Python side

```bash
cd ~/isaaclab_ws/drone_grasp_rl
uv sync --locked --extra isaacsim --extra px4     # adds pymavlink to .venv
```

Add **both** extras whenever you run `uv sync` on a PX4 machine: a later `uv sync --extra isaacsim` alone removes
pymavlink again. Run the PX4 scripts with `uv run --extra isaacsim --extra px4 ...`.

### 6.3 Check

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/check_px4.py
```

It starts one PX4 per environment (2 by default) and prints, on the tested machine:

| Check | Expected |
|---|---|
| 1. takeoff | all drones ready after about 19 s (simulated) |
| 2. static hover 30 s | position RMS about 20 mm, max tilt below 0.3 deg |
| 2. moving presets | tracking RMS about 16-23 mm |
| 3. reset | error below about 40 mm in the first 2 s (the hover wobble), no new takeoffs |
| 4. motor stop, then reset | the drone falls, then flies again without a new takeoff (error about 10-25 mm) |
| 5. nudge +5 cm | the drones rise about 5 cm |

Logs (PX4 console, parameters) are written to `outputs/px4/<time>/env<i>/` (git-ignored).

### 6.4 Radiolink transmitter (optional)

`scripts/rc_deploy.py` (deploy observation mode, see README) reads the transmitter through the Raspberry Pi Pico USB
adapter of the data collection setup. Its calibration and serial port are in `src/drone_grasp_rl/px4/rc.py`
(`DEFAULT_RC`); pass another port with `--rc_port`. Reading the serial port needs the `dialout` group (log out and in
again afterwards):

```bash
sudo usermod -aG dialout "$USER"
```

Check without hardware (scripted sticks: handover, stick directions, signal loss, motor stop key, reset), then the
transmitter alone:

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim --extra px4 python scripts/check_px4_rc.py   # expect 10/10 passed
uv run --extra px4 python -m drone_grasp_rl.px4.rc --watch                                   # sticks in [-1, 1]
```

One environment runs faster than real time on the CPU (the `rc_deploy.py` default) but about 3x slower than real
time on the GPU, because a single environment is bound by per-step overhead; with the Isaac Sim window it is slower.
The real-time factor is printed every 10 s; below 1 the drone answers the sticks in slow motion.

### 6.5 What can differ between machines

- **PX4 version or local changes** in the PX4 folder change the flight behavior; the launcher warns when the version
  is not v1.16.0. Keep the PX4 folder clean (`git -C ~/PX4-Autopilot status`).
- **Ports**: each environment uses TCP `4560+i` (simulator link) and UDP `14540+i` (offboard link); the evaluation
  listens for `scripts/drone_cmd.py` on UDP `14600`. Another running PX4 or Gazebo SITL on these ports blocks the
  start (the launcher stops if a PX4 with the same instance number is already running).
- **One PX4 process per environment**: at most 16 environments (`max_envs`); 4 are enough for an evaluation.
- **ROS-sourced build**: see the table below.

## Common commands

```bash
uv sync --extra isaacsim                     # match the environment to uv.lock
uv add <package>                             # add a package (updates pyproject.toml + uv.lock)
uv run python my_script.py                   # run with the .venv Python (no activation needed)
rm -rf .venv && uv sync --locked --extra isaacsim && bash scripts/fix_isaacsim_fastfinder.sh   # recreate the environment
```

## Troubleshooting

| Symptom | Cause / action |
|---|---|
| `ROS2 Bridge startup failed` | Appears when running without a ROS 2 environment. Does not affect RL training |
| `PX4 SITL not found ... Build PX4 SITL once` | PX4 is not built, or not at `~/PX4-Autopilot`: section 6.1, or set `PX4_AUTOPILOT_DIR` |
| `PX4 at ... is v1.xx; tested with v1.16.0` (warning) | Another PX4 version: `git -C ~/PX4-Autopilot checkout v1.16.0 && git submodule update --init --recursive`, then rebuild |
| `PX4 SITL cannot load ['libgz-...']` | PX4 was built with ROS 2 sourced. The launcher already adds the build's library folders; if it still fails, rebuild in a terminal without ROS: `make distclean && make px4_sitl_default none` |
| `No module named 'pymavlink'` | `uv sync --locked --extra isaacsim --extra px4` |
| `PX4 instance N is already running` | A PX4 from a crashed run or another simulator is still running; stop only your own process (`kill <pid>` from the message) |
| Transmitter: `Permission denied: /dev/ttyACM0` | Add yourself to `dialout` (section 6.4) and log in again |
