#!/usr/bin/env bash
# Check the server install: one GPU visible, tasks registered, Isaac Sim (PhysX) trains headless,
# and Kit stays on the chosen GPU.
#
#   source scripts/server/env.sh <gpu>
#   bash scripts/server/check.sh
#
# The first Isaac Sim launch builds shader caches and can take 10+ minutes.
# Paste back: outputs/server_bench/check_cartpole.txt and the lines printed under "== torch" and "== tasks".
set -euo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_KIT_ARGS:?source scripts/server/env.sh <gpu> again (this shell has an older version)}"
[[ "${DGR_KEEP_DISPLAY:-0}" == 1 ]] || unset DISPLAY   # headless (see env.sh)
cd "$DGR_REPO"
PY=(.venv/bin/python -I)

echo "== GPUs (all)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "== torch"
uv run --no-sync python -c "import torch; n = torch.cuda.device_count(); \
print('visible GPUs:', n, [torch.cuda.get_device_name(i) for i in range(n)]); assert n == 1, 'expected exactly one GPU'"

echo "== tasks"
uv run --no-sync isaaclab list_envs 2>/dev/null | grep -o 'DroneGraspRl-[A-Za-z0-9-]*' | sort -u | tr '\n' ' '
echo

echo "== cartpole, PhysX, headless, 20 iterations"
OMNI_KIT_ACCEPT_EULA=YES "${PY[@]}" scripts/server/measure.py --name check_cartpole -- \
  uv run --no-sync --extra isaacsim isaaclab benchmark training --rl_library rsl_rl \
  --task DroneGraspRl-Balance-Cartpole --max_iterations 20 --benchmark_formatter summary \
  --output_path outputs/server_bench --kit_args "$DGR_KIT_ARGS" physics=isaacsim_physx
