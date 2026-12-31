#!/bin/bash
# 12/30 22:40 desktop: retune the three baselines under the realistic marker view (realistic=all) with the evaluation judge
# without the stall condition; same budget and draws as *_stab-yaw_a9_imu_rv. (The server copy failed: EULA env missing.)
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
H="env.observations.policy.base.params.l2_imu=true env.observations.policy.drone.params.realistic=all env.terminations.grasp_success.params.stall_speed=1000.0"
for c in mpc_grasp mpc pid; do
  n=${c}_stab-yaw_a9_imu_rv_hold
  echo "== $n tune $(date +%H:%M)"
  uv run --no-sync --extra isaacsim python scripts/tune_baselines.py --controller $c --name $n --arm_extra joint_acc_limit=9.0 --hydra_extra $H 2>&1 | grep -aE "trials ran|^  trial|failed" | head -6
  echo "== $n confirm $(date +%H:%M)"
  uv run --no-sync --extra isaacsim python scripts/tune_baselines.py --controller $c --name $n --arm_extra joint_acc_limit=9.0 --hydra_extra $H --confirm 2>&1 | grep -aE "seen|failed" | tail -4
done
echo "ALL DONE $(date +%H:%M)"
