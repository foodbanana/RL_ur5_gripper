#!/usr/bin/env bash
# Measure server speed and GPU memory with the v1 tasks, to size the v2 runs.
#
#   source scripts/server/env.sh <gpu>
#   bash scripts/server/bench_v1.sh            # all four runs (about 20-40 min)
#   bash scripts/server/bench_v1.sh teacher    # only the teacher runs
#   bash scripts/server/bench_v1.sh image      # only the camera runs
#
#   teacher_<n>: PPO training of the v1 Stewart teacher (no camera), n envs, 30 iterations
#   image_<n>  : v1 image student env stepping with random actions (camera rendering), n envs
# Env counts can be changed: TEACHER_ENVS="1024 4096" IMAGE_ENVS="256 1024" bash scripts/server/bench_v1.sh
# No checkpoints or predictor files are needed. Results: outputs/server_bench/<name>.txt and
# outputs/server_bench/bench_v1_summary.txt (paste that file back).
set -euo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_KIT_ARGS:?source scripts/server/env.sh <gpu> again (this shell has an older version)}"
[[ "${DGR_KEEP_DISPLAY:-0}" == 1 ]] || unset DISPLAY   # headless (see env.sh)
cd "$DGR_REPO"
PY=(.venv/bin/python -I)
WHICH="${1:-all}"
OUT=outputs/server_bench
mkdir -p "$OUT"
names=()

teacher() {  # <num_envs>
  names+=("teacher_$1")
  OMNI_KIT_ACCEPT_EULA=YES "${PY[@]}" scripts/server/measure.py --name "teacher_$1" -- \
    uv run --no-sync --extra isaacsim isaaclab benchmark training --rl_library rsl_rl \
    --task DroneGraspRl-Grasp-UR5-Stewart --num_envs "$1" --max_iterations 30 \
    --benchmark_formatter summary --output_path "$OUT" --kit_args "$DGR_KIT_ARGS" || true
}

image() {  # <num_envs>
  names+=("image_$1")
  OMNI_KIT_ACCEPT_EULA=YES "${PY[@]}" scripts/server/measure.py --name "image_$1" -- \
    uv run --no-sync --extra isaacsim isaaclab benchmark runtime \
    --task DroneGraspRl-Grasp-UR5-Stewart-ImageStudent --num_envs "$1" --num_steps 300 --warmup_steps 50 \
    --benchmark_formatter summary --output_path "$OUT" --kit_args "$DGR_KIT_ARGS" || true
}

TEACHER_ENVS="${TEACHER_ENVS:-1024 4096}"
IMAGE_ENVS="${IMAGE_ENVS:-256 1024}"
case "$WHICH" in
  all|teacher|image) ;;
  *) echo "usage: $0 [all|teacher|image]" >&2; exit 2 ;;
esac
if [[ "$WHICH" != image ]]; then for n in $TEACHER_ENVS; do teacher "$n"; done; fi
if [[ "$WHICH" != teacher ]]; then for n in $IMAGE_ENVS; do image "$n"; done; fi

{
  echo "bench_v1 $(date -Is)  commit $(git rev-parse --short HEAD)  GPU $DGR_GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader -i "$DGR_GPU")"
  for n in "${names[@]}"; do
    echo
    grep -v '^command' "$OUT/$n.txt" 2>/dev/null || echo "$n: no summary (see $OUT/$n.log)"
  done
} > "$OUT/bench_v1_summary.txt"
echo
cat "$OUT/bench_v1_summary.txt"
echo
echo "paste back: $DGR_REPO/$OUT/bench_v1_summary.txt"
