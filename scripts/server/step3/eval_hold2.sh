#!/bin/bash
# 12/30 23:40: evaluation judge without the stall condition for the two late (ii)-style runs, realistic view, seed 2, 128 per cell:
# 7-R (ii) now; (3R)-RV once its training (and eval_rv3r.sh) are finished.  usage: bash scripts/server/step3/eval_hold2.sh
set -f
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
D=env.observations.policy.drone.params
echo "== v2_rvii7r_augmd rv $(date +%H:%M)"
bash scripts/server/eval.sh v2_rvii7r_augmd --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco --agent rsl_rl_cnn_gru_cfg_entry_point --seed 2 --envs_per_cell 128 --name v2_rvii7r_augmd_hold_rvall $D.realistic=all env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J 2>&1 | grep -aE "^A80|mean success|Traceback|Error"
run=v2_3r_a9_rv
# (the original waited for the training run and its old-judge eval script; here only for the training, if it runs)
if [[ -f outputs/server_runs/$run.pid ]]; then
  pg=$(cat outputs/server_runs/$run.pid)
  while pgrep -g "$pg" > /dev/null 2>&1; do sleep 60; done
fi
echo "== $run rv $(date +%H:%M)"
bash scripts/server/eval.sh $run --task DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule-RV --seed 2 --envs_per_cell 128 --name ${run}_hold_rvall env.observations.policy.base.params.l2_imu=true $J 2>&1 | grep -aE "^A80|mean success|Traceback|Error"
echo "DONE eval_hold2 $(date +%H:%M)"
