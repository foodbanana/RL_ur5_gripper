#!/bin/bash
# 12/31 afternoon, review item C2: the true-future split (v2_o9ft_base = base part only, v2_o9ft_drone = drone part
# only; t9 + zero-weight oracle columns, 400 iterations, 1024 envs as oracle9_ft) on the grid at L1 and L2 separately,
# seed 2, 128 per cell, evaluation judge (as the desktop o9hold_ft_t9_{plusoracle,cont}_{L1,L2}).
# Waits for both training runs (started by the queue) to end.
set -f
cd "$(dirname "$0")/../../.."  # repo root
for r in v2_o9ft_base v2_o9ft_drone; do
  until [[ -f outputs/server_runs/$r.pid ]]; do sleep 120; done
  pg=$(cat outputs/server_runs/$r.pid)
  while pgrep -g "$pg" > /dev/null 2>&1; do sleep 120; done
done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
TF=env.observations.policy.true_future.params
for spec in "v2_o9ft_base $TF.drone_future=false" "v2_o9ft_drone $TF.base_future=false"; do
  set -- $spec; r=$1; shift
  for lv in L1 L2; do
    echo "== ${r}_hold_$lv $(date +%H:%M)"
    bash scripts/server/eval.sh $r --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Oracle --seed 2 --envs_per_cell 128 --level $lv --name ${r}_hold_$lv $O "$@" 2>&1 | grep -aE "^checkpoint|^A80|mean success|Traceback|Error"
  done
done
echo "DONE eval_hold11 $(date +%H:%M)"
