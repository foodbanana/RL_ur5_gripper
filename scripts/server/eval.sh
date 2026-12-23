#!/usr/bin/env bash
# Evaluate a finished training run on the condition grid (scripts/eval_v2.py), in the foreground.
#
#   source scripts/server/env.sh <gpu>
#   bash scripts/server/eval.sh <run name> [eval_v2.py arguments ...]
#
# <run name> is the name given to train.sh: the newest logs/rsl_rl/*/<date>_<name>/ and its last model_*.pt are used
# (pick another one with --checkpoint <path>). Runs started before the measurement models (v2_teacher_b) need the
# true-input variant:
#   bash scripts/server/eval.sh v2_teacher_b --task DroneGraspRl-V2-Grasp-RB10-TrueObs
# 16 cells x 256 envs in one batch: a few minutes after Isaac Sim starts. Uses the GPU of this shell; run it when
# no training of ours is on that GPU (env.sh refuses a busy GPU anyway). Paste back the table printed at the end.
# Files: outputs/eval/<name>/cells.csv, summary.json; all output in outputs/eval/<name>.log.
set -euo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_KIT_ARGS:?source scripts/server/env.sh <gpu> again (this shell has an older version)}"
[[ "${DGR_KEEP_DISPLAY:-0}" == 1 ]] || unset DISPLAY   # headless (see env.sh)
cd "$DGR_REPO"

name="${1:?run name needed (the train.sh name)}"; shift
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "name: letters, digits, _ . - only" >&2; exit 2; }
ckpt=()
if [[ " $* " != *" --checkpoint "* ]]; then
  run_dir="$(ls -d logs/rsl_rl/*/*_"$name" 2>/dev/null | sort | tail -1 || true)"
  [[ -n "$run_dir" ]] || { echo "no run folder logs/rsl_rl/*/*_$name" >&2; exit 1; }
  last="$(ls "$run_dir"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)"
  [[ -n "$last" ]] || { echo "no model_*.pt in $run_dir" >&2; exit 1; }
  ckpt=(--checkpoint "$last")
  echo "checkpoint: $last"
fi
mkdir -p outputs/eval
log="outputs/eval/$name.log"
echo "running on GPU $DGR_GPU (watch: tail -f $log) ..."
status=0
OPENBLAS_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES uv run --no-sync --extra isaacsim python scripts/eval_v2.py \
  --name "$name" "${ckpt[@]}" --kit_args "$DGR_KIT_ARGS" "$@" > "$log" 2>&1 < /dev/null || status=$?
if grep -q "==== eval_v2" "$log"; then
  sed -n '/==== eval_v2/,/^saved /p' "$log"
else
  echo "eval failed (exit $status); last lines of $log:" >&2
  tail -20 "$log" >&2
  exit 1
fi
