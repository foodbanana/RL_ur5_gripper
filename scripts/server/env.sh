# shellcheck shell=bash
# Settings for one shell on the shared GPU server (no sudo, one shared account).
#
#   source scripts/server/env.sh <gpu>      # gpu = 0 or 1 (an RTX PRO 6000 Max-Q)
#
# Everything this project writes stays inside the workspace folder that holds this repo:
#   <ws>/bin       uv binary (setup.sh)          <ws>/python  Python 3.12 managed by uv
#   <ws>/cache/uv  uv package cache              <ws>/home    HOME for this shell only: Kit, Warp,
#                                                             torch caches and Kit logs land here
#   <ws>/tmp       TMPDIR (Isaac Lab's downloaded asset cache goes to the temp folder)
# Nothing outside <ws> is changed (no ~/.bashrc, ~/.local/bin, ~/.cache, ~/.gitconfig), and the
# settings end when the shell closes. Source it again in every new shell or tmux window.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source this file instead: source scripts/server/env.sh <0|1>" >&2
  exit 1
fi

_dgr_gpu="${1:-}"
if [[ "$_dgr_gpu" != 0 && "$_dgr_gpu" != 1 ]]; then
  echo "usage: source scripts/server/env.sh <0|1>   (GPU 0/1 = RTX PRO 6000 Max-Q; 2/3 are A100s, not used)" >&2
  unset _dgr_gpu
  return 1
fi
# nvidia-smi numbers GPUs in PCI bus order; CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA use the same numbers.
_dgr_name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$_dgr_gpu" 2>/dev/null)"
case "$_dgr_name" in
  *"RTX PRO 6000"*) ;;
  *) echo "GPU $_dgr_gpu is '${_dgr_name:-not found}', expected an RTX PRO 6000 Max-Q" >&2
     unset _dgr_gpu _dgr_name; return 1 ;;
esac
# Other people's projects run on this server: never start on a GPU that already runs someone's job. Compute
# processes on the GPU -> refuse; memory in use without one (a desktop, a renderer) -> warn. Our own earlier job
# counts too (one job per GPU); DGR_ALLOW_BUSY_GPU=1 overrides after checking nvidia-smi that it is ours.
_dgr_uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$_dgr_gpu" 2>/dev/null)"
_dgr_apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
  | grep -F "$_dgr_uuid" || true)"
_dgr_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$_dgr_gpu" 2>/dev/null)"
if [[ -n "$_dgr_apps" && "${DGR_ALLOW_BUSY_GPU:-0}" != 1 ]]; then
  echo "GPU $_dgr_gpu already runs a job (maybe someone else's); pick the other GPU or wait:" >&2
  echo "$_dgr_apps" | sed 's/^/  /' >&2
  unset _dgr_gpu _dgr_name _dgr_uuid _dgr_apps _dgr_used
  return 1
fi
if [[ "${_dgr_used:-0}" =~ ^[0-9]+$ && "$_dgr_used" -gt 2048 ]]; then
  echo "warning: GPU $_dgr_gpu already has ${_dgr_used} MiB in use without a compute job; check nvidia-smi" >&2
fi

export DGR_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DGR_WS="$(dirname "$DGR_REPO")"
export DGR_GPU="$_dgr_gpu"
export DGR_REAL_HOME="${DGR_REAL_HOME:-$HOME}"

export HOME="$DGR_WS/home"
export XDG_CACHE_HOME="$HOME/.cache" XDG_DATA_HOME="$HOME/.local/share" XDG_CONFIG_HOME="$HOME/.config"
export TMPDIR="$DGR_WS/tmp"
mkdir -p "$HOME" "$DGR_WS/bin" "$TMPDIR"
case ":$PATH:" in
  *":$DGR_WS/bin:"*) ;;
  *) export PATH="$DGR_WS/bin:$PATH" ;;
esac
export UV_CACHE_DIR="$DGR_WS/cache/uv"
export UV_PYTHON_INSTALL_DIR="$DGR_WS/python"
export UV_LINK_MODE=hardlink   # .venv and the cache share files (same disk): the 25 GB is stored once

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$_dgr_gpu"

# Kit's renderer picks its GPUs through Vulkan, which ignores CUDA_VISIBLE_DEVICES ("[omni.rtx] CUDA_VISIBLE_DEVICES
# environment variable is set"), so it must be kept off other people's GPUs explicitly:
#   activeCudaGpus=0,   render on CUDA index 0 = the one visible GPU
#   multiGpu off, 1 GPU SimulationApp turns multi-GPU rendering on by default (its multi_gpu=True overrides the Isaac
#                       Lab kit file); with only the line above, the first server check still opened a 10 MiB
#                       graphics context on the other RTX PRO 6000 (someone else's busy GPU 0)
# Every isaaclab / Kit command on the server takes it: --kit_args "$DGR_KIT_ARGS" (Kit reads it after
# SimulationApp's own arguments, so it wins).
export DGR_KIT_ARGS="--/renderer/multiGpu/activeCudaGpus=0, --/renderer/multiGpu/enabled=false --/renderer/multiGpu/maxGpuCount=1"

# Headless only. The desktop this shell runs in (AnyDesk) has an X display whose GLX cannot give Kit the frame
# buffer config it asks for; the first run died with "X Error of failed request: GLXBadFBConfig". Without DISPLAY,
# Kit never touches X (cameras still render, off screen). DGR_KEEP_DISPLAY=1 keeps it.
if [[ "${DGR_KEEP_DISPLAY:-0}" != 1 ]]; then unset DISPLAY; fi

# Kit opens many files; the soft limit here is 1024 (hard limit is much higher). This shell only.
_dgr_hard="$(ulimit -Hn)"
if [[ "$_dgr_hard" == unlimited || "$_dgr_hard" -ge 65536 ]]; then ulimit -Sn 65536; fi

# The CPUs and the disk are shared: our jobs (children of this shell) yield to other people's under load (CPU nice
# 10, disk I/O the lowest best-effort level; checkpoints and logs are small). GPU-bound training barely notices. Only
# lowers this shell's own priority; it ends with the shell.
renice -n 10 -p $$ >/dev/null 2>&1 || true
ionice -c 2 -n 7 -p $$ >/dev/null 2>&1 || true

# Paths from other people's setups must not leak into the project's .venv.
unset PYTHONPATH PYTHONHOME
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "warning: a conda environment is active ($CONDA_PREFIX); run 'conda deactivate' and source this file again" >&2
fi

cd "$DGR_REPO" || return 1
echo "workspace : $DGR_WS"
echo "repo      : $DGR_REPO ($(git rev-parse --abbrev-ref HEAD 2>/dev/null) $(git rev-parse --short HEAD 2>/dev/null))"
echo "uv        : $(command -v uv || echo 'not installed yet (run scripts/server/setup.sh)')"
echo "GPU $DGR_GPU     : $(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader -i "$DGR_GPU")"
echo "open files: $(ulimit -Sn)"
echo "display   : ${DISPLAY:-none (headless)}"
echo "disk free : $(df -h --output=avail "$DGR_WS" | tail -1 | tr -d ' ') (shared with other projects)"
unset _dgr_gpu _dgr_name _dgr_hard _dgr_uuid _dgr_apps _dgr_used
