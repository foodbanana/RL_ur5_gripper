#!/bin/bash
# 12/31 afternoon: the (ii) ablation students 8+M (no image) and 6 (fixed query), evaluation judge without the stall condition,
# seed 2, 128 per cell: realistic view (main), ideal view, and for 6 the image blanked beyond / within 15 cm.
# Waits until both training runs have ended.  usage: setsid nohup bash scripts/server/step3/eval_hold8.sh > outputs/server_runs/evals/eval_hold8.log 2>&1 &
set -f
cd "$(dirname "$0")/../../.."  # repo root
for run in v2_rvii8m_augmd v2_rvii6_augmd; do
  pg=$(cat outputs/server_runs/$run.pid)
  while pgrep -g "$pg" > /dev/null 2>&1; do sleep 60; done
done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
D=env.observations.policy.drone.params
I=env.observations.student_image.image.params
RV="$D.realistic=all"
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
go() {  # run agent name overrides...
  local run=$1 agent=$2 name=$3; shift 3
  echo "== $name $(date +%H:%M)"
  bash scripts/server/eval.sh $run --task $TFA --agent $agent --seed 2 --envs_per_cell 128 --name $name $O "$@" 2>&1 | grep -aE "^A80|mean success|Traceback|Error"
}
go v2_rvii8m_augmd rsl_rl_gru_m_noimg_cfg_entry_point v2_rvii8m_augmd_hold_rvall $RV
go v2_rvii6_augmd rsl_rl_gru_m_fixq_cfg_entry_point v2_rvii6_augmd_hold_rvall $RV
go v2_rvii8m_augmd rsl_rl_gru_m_noimg_cfg_entry_point v2_rvii8m_augmd_hold_ideal
go v2_rvii6_augmd rsl_rl_gru_m_fixq_cfg_entry_point v2_rvii6_augmd_hold_ideal
go v2_rvii6_augmd rsl_rl_gru_m_fixq_cfg_entry_point v2_rvii6_augmd_hold_rvall_blankfar $RV $I.mode=blank $I.blank_where=far
go v2_rvii6_augmd rsl_rl_gru_m_fixq_cfg_entry_point v2_rvii6_augmd_hold_rvall_blanknear $RV $I.mode=blank $I.blank_where=near
echo "DONE eval_hold8 $(date +%H:%M)"
