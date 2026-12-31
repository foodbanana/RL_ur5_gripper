#!/bin/bash
# 12/31 evening: GRU-state probe on the grid (eval_v2 --gru_probe none / zero / shuffle) for Ours (v2_s2rm9_augmd,
# ideal view) and Ours (ii) (v2_rvii_augmd, realistic view), seed 2, 128 per cell, evaluation judge.  The loss sweeps
# of the same probe ran on the desktop; its 16 GB GPU cannot hold the grid.  Runs next to the eval_hold chain on GPU 1.
# usage: setsid nohup bash scripts/server/step3/eval_hold15.sh > outputs/server_runs/evals/eval_hold15.log 2>&1 &
set -f
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
GM=rsl_rl_gru_m_cfg_entry_point
F="^checkpoint|^A80|mean success|gru_probe|Traceback|Error"
for p in none zero shuffle; do
  echo "== v2_rvii_augmd gru $p $(date +%H:%M)"
  bash scripts/server/eval.sh v2_rvii_augmd --task $TFA --agent $GM --seed 2 --envs_per_cell 128 --gru_probe $p --name v2_rvii_augmd_hold_rvall_gru$p $O env.observations.policy.drone.params.realistic=all 2>&1 | grep -aE "$F"
  echo "== v2_s2rm9_augmd gru $p $(date +%H:%M)"
  bash scripts/server/eval.sh v2_s2rm9_augmd --task $TF --agent $GM --seed 2 --envs_per_cell 128 --gru_probe $p --name v2_s2rm9_augmd_hold_gru$p $O 2>&1 | grep -aE "$F"
done
echo "DONE eval_hold15 $(date +%H:%M)"
