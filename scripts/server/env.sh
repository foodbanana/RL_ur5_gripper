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
  return 1
fi
# nvidia-smi numbers GPUs in PCI bus order; CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA use the same numbers.
_dgr_name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$_dgr_gpu" 2>/dev/null)"
case "$_dgr_name" in
  *"RTX PRO 6000"*) ;;
  *) echo "GPU $_dgr_gpu is '${_dgr_name:-not found}', expected an RTX PRO 6000 Max-Q" >&2; return 1 ;;
esac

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

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$_dgr_gpu"

# Kit opens many files; the soft limit here is 1024 (hard limit is much higher). This shell only.
_dgr_hard="$(ulimit -Hn)"
if [[ "$_dgr_hard" == unlimited || "$_dgr_hard" -ge 65536 ]]; then ulimit -Sn 65536; fi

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
unset _dgr_gpu _dgr_name _dgr_hard
