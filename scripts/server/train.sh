#!/usr/bin/env bash
# Long training runs on the server without tmux: the run starts in the background, in its own session, so closing
# the terminal (or AnyDesk) does not stop it.
#
#   source scripts/server/env.sh <gpu>
#   bash scripts/server/train.sh start <name> <task> [isaaclab train arguments ...]
#   bash scripts/server/train.sh status <name>
#   bash scripts/server/train.sh stop <name>
#
# Example:
#   bash scripts/server/train.sh start v2_teacher_a DroneGraspRl-V2-Grasp-RB10 --num_envs 4096 --max_iterations 3000
#
# Weights & Biases: add `--logger wandb --log_project_name drone_grasp_v2` (needs `setup.sh` with the wandb extra).
# Give the API key to this shell only, typed without echo, before `start` (not `wandb login`, which writes it to a
# file; the server account is shared, so prefer a key you can revoke):
#   read -rs WANDB_API_KEY && export WANDB_API_KEY
# Run files go to outputs/wandb/; the checkpoints are uploaded to the W&B run as well.
#
# Watch the run:  tail -f outputs/server_runs/<name>.log     (Ctrl+C stops only the watching, not the run)
# Files: outputs/server_runs/<name>.log (all output), <name>.pid (our process group), <name>.txt (GPU use summary
# at the end, written by measure.py), checkpoints under logs/rsl_rl/<experiment>/<date>_<name>/.
# "stop" signals only the process group recorded in <name>.pid, and only if it is still this run.
set -euo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_KIT_ARGS:?source scripts/server/env.sh <gpu> again (this shell has an older version)}"
cd "$DGR_REPO"
OUT=outputs/server_runs
mkdir -p "$OUT"

usage() { sed -n '5,7p' "$0" | sed 's/^# //' >&2; exit 2; }
cmd="${1:-}"; name="${2:-}"
[[ -n "$cmd" && -n "$name" ]] || usage
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "name: letters, digits, _ . - only" >&2; exit 2; }
pidfile="$OUT/$name.pid"

running() {  # the recorded process group still runs this run's measure.py
  [[ -f "$pidfile" ]] || return 1
  local pgid; pgid="$(cat "$pidfile")"
  [[ -r "/proc/$pgid/cmdline" ]] && tr '\0' ' ' < "/proc/$pgid/cmdline" | grep -q -- "--name $name "
}

case "$cmd" in
  start)
    task="${3:?task name needed}"; shift 3
    if running; then echo "$name is already running (process group $(cat "$pidfile"))" >&2; exit 1; fi
    if [[ " $* " == *" --logger wandb "* ]]; then
      # in the background nobody could answer wandb's key prompt: refuse instead of hanging
      if [[ -z "${WANDB_API_KEY:-}" && "${WANDB_MODE:-}" != offline ]]; then
        echo "--logger wandb needs the API key in this shell: read -rs WANDB_API_KEY && export WANDB_API_KEY" >&2
        exit 1
      fi
      .venv/bin/python -c "import wandb" 2> /dev/null \
        || { echo "wandb is not installed: bash scripts/server/setup.sh (adds the wandb extra)" >&2; exit 1; }
      export WANDB_DIR="$DGR_REPO/outputs"
      mkdir -p "$WANDB_DIR"
      # Isaac Lab 3.0 makes the run id with wandb.util.generate_id(), which the locked wandb 0.31 no longer has
      # (moved to wandb.sdk.lib.runid); it skips that when the id is given
      export WANDB_RUN_ID="${WANDB_RUN_ID:-${name}-$(date +%Y%m%d-%H%M%S)}"
    fi
    [[ "${DGR_KEEP_DISPLAY:-0}" == 1 ]] || unset DISPLAY   # headless (see env.sh)
    # OPENBLAS_NUM_THREADS=1: scipy's OpenBLAS thread pool can crash or hang Kit's startup fork (seen on the desktop)
    OPENBLAS_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES setsid nohup .venv/bin/python -I scripts/server/measure.py --name "$name" \
      --out_dir "$OUT" --interval 10 -- \
      uv run --no-sync --extra isaacsim isaaclab train --rl_library rsl_rl --task "$task" \
      --run_name "$name" --kit_args "$DGR_KIT_ARGS" "$@" > /dev/null 2>&1 < /dev/null &
    echo $! > "$pidfile"
    sleep 2
    if running; then
      echo "started $name on GPU $DGR_GPU (process group $(cat "$pidfile"))"
      echo "watch : tail -f $OUT/$name.log"
      echo "status: bash scripts/server/train.sh status $name"
      echo "stop  : bash scripts/server/train.sh stop $name"
    else
      echo "$name did not start; see $OUT/$name.log" >&2; exit 1
    fi
    ;;
  status)
    if running; then echo "$name: running (process group $(cat "$pidfile"))"; else echo "$name: not running"; fi
    # the last complete iteration block (the one being written is cut off; ETA is its last line): speed, reward per
    # term, curriculum, terminations, ETA (ANSI colors removed)
    if [[ -f "$OUT/$name.log" ]]; then
      awk '/Learning iteration/{buf=""} {buf=buf $0 "\n"} /ETA/{done=buf} END{printf "%s", done}' "$OUT/$name.log" \
        | sed 's/\x1b\[[0-9;]*m//g' \
        | grep -E "Learning iteration|Steps per second|Mean reward|Mean episode length|Mean action std|Episode_Reward/|Curriculum/|Episode_Termination/|Time elapsed|ETA" \
        || true
    fi
    [[ -f "$OUT/$name.txt" ]] && { echo "--- summary"; cat "$OUT/$name.txt"; }
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i "$DGR_GPU"
    ;;
  stop)
    if running; then
      kill -INT -- "-$(cat "$pidfile")"   # like Ctrl+C; the checkpoints saved so far (every save_interval) stay
      echo "sent stop to $name (process group $(cat "$pidfile")); it ends within a few seconds"
    else
      echo "$name: not running"
    fi
    ;;
  *) usage ;;
esac
