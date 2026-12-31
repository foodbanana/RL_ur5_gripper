#!/bin/bash
# 12/31 evening: the (ii) ablation students 8+M (no image) and 6 (fixed query) on narrow-band motion and under forced
# marker loss, realistic view, evaluation judge, seed 2, 128 per cell (the Unseen and Dropout columns of the ablation
# table; Ours (ii) itself in eval_hold10).  Starts after eval_hold12.sh.
# usage: setsid nohup bash scripts/server/step3/eval_hold13.sh > outputs/server_runs/evals/eval_hold13.log 2>&1 &
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold12" outputs/server_runs/evals/eval_hold12.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
RV="env.observations.policy.drone.params.realistic=all"
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
F="^checkpoint|^A80|^sweep|mean success|Traceback|Error"
for spec in "v2_rvii8m_augmd rsl_rl_gru_m_noimg_cfg_entry_point" "v2_rvii6_augmd rsl_rl_gru_m_fixq_cfg_entry_point"; do
  set -- $spec; r=$1; a=$2
  for X in "nb --motion narrowband" "loss --sweep loss --ref_cell mid:0.5"; do
    set -- $X; s=$1; shift
    echo "== ${r}_hold_rvall_$s $(date +%H:%M)"
    bash scripts/server/eval.sh $r --task $TFA --agent $a --seed 2 --envs_per_cell 128 --name ${r}_hold_rvall_$s "$@" $O $RV 2>&1 | grep -aE "$F"
  done
done
echo "DONE eval_hold13 $(date +%H:%M)"
