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
# 16 cells x 256 envs in one batch: a few minutes after Isaac Sim starts. Uses the GPU of this shell (env.sh refuses a
# GPU with someone else's job); it may share the GPU with our own training started from the same shell, which only
# slows that run for those minutes. Paste back the table printed at the end.
# Split a measured-input run's gap (evaluation-time changes of the drone estimate, see eval_v2.py):
#   for v in no_view no_delay no_noise no_calib perfect; do bash scripts/server/eval.sh v2_teacher_c --drone_meas $v; done
# Runs trained before the predictor slot (up to v2_teacher_d) need --no_future and --grasp_point waist (their grasp
# point, 7.8 mm above the current one); --ramp_start starts the episodes from rest as those runs were trained
# (default: the warm start):
#   bash scripts/server/eval.sh v2_teacher_d --task DroneGraspRl-V2-Grasp-RB10-Stab --no_future --grasp_point waist --ramp_start
# Gate 0 baselines (no run name needed, the name is the folder): bash scripts/server/eval.sh baseline_pid --controller pid
# From v2_teacher_e on drone_pushed_gripped only logs (one more line at the end: how the episodes it would cut end).
# The runs up to v2_teacher_d were trained with it ending the episode; their numbers with that end:
#   bash scripts/server/eval.sh v2_teacher_d --task DroneGraspRl-V2-Grasp-RB10-Stab --no_future --grasp_point waist --ramp_start --gripped_push_end
# Files: outputs/eval/<name>/cells.csv, summary.json; all output in outputs/eval/<name>.log.
set -euo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_KIT_ARGS:?source scripts/server/env.sh <gpu> again (this shell has an older version)}"
[[ "${DGR_KEEP_DISPLAY:-0}" == 1 ]] || unset DISPLAY   # headless (see env.sh)
cd "$DGR_REPO"

name="${1:?run name needed (the train.sh name)}"; shift
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "name: letters, digits, _ . - only" >&2; exit 2; }
ckpt=()
if [[ " $* " != *" --checkpoint "* && " $* " != *" --controller "* ]]; then
  run_dir="$(ls -d logs/rsl_rl/*/*_"$name" 2>/dev/null | sort | tail -1 || true)"
  [[ -n "$run_dir" ]] || { echo "no run folder logs/rsl_rl/*/*_$name" >&2; exit 1; }
  last="$(ls "$run_dir"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)"
  [[ -n "$last" ]] || { echo "no model_*.pt in $run_dir" >&2; exit 1; }
  ckpt=(--checkpoint "$last")
  echo "checkpoint: $last"
fi
mkdir -p outputs/eval
tag=""; prev=""   # --drone_meas <variant>, --ramp_start -> their own log, as eval_v2 names its output folder
for a in "$@"; do [[ "$prev" == --drone_meas && "$a" != default ]] && tag="_$a"; prev="$a"; done
[[ " $* " == *" --ramp_start "* ]] && tag="${tag}_ramp"
[[ " $* " == *" --gripped_push_end "* ]] && tag="${tag}_gpend"
[[ " $* " == *" --grasp_point waist "* ]] && tag="${tag}_waistgp"
log="outputs/eval/$name$tag.log"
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
