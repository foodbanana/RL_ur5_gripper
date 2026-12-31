#!/bin/bash
# 12/30 night: re-evaluate the learned rows of Tables 1 and 'realistic' with the evaluation judge without the stall
# condition (stall_speed 1000). Seed 2; 256 per cell for teacher / (3R) / (S), 128 for students (as before).
# Output names: <run>_hold[_<set>].
# usage: bash scripts/server/step3/eval_hold.sh
set -f
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
D=env.observations.policy.drone.params
go() {  # run task agent(- for default) envs sets... -- overrides...
  local run=$1 task=$2 agent=$3 envs=$4 setlist=$5; shift 5
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  local s
  for s in $setlist; do
    case $s in
      grid) X=(--name ${run}_hold) ;;
      L1) X=(--level L1 --name ${run}_hold_L1) ;;
      L2) X=(--level L2 --name ${run}_hold_L2) ;;
      nb) X=(--motion narrowband --name ${run}_hold_nb) ;;
      replay) X=(--motion replay --name ${run}_hold_replay) ;;
      loss) X=(--sweep loss --ref_cell mid:0.5 --name ${run}_hold_loss) ;;
      rv) X=(--name ${run}_hold_rvall $D.realistic=all) ;;
    esac
    echo "== $run $s $(date +%H:%M)"
    bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell $envs "${X[@]}" "$@" 2>&1 | grep -aE "^A80|^sweep|mean success|Traceback|Error"
  done
}
ALL="grid L1 L2 nb replay loss"
go v2_teacher_t9 DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture - 256 "$ALL" $O
go v2_s2rm9_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher rsl_rl_gru_m_cfg_entry_point 128 "$ALL" $O
go v2_rvii_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco rsl_rl_gru_m_cfg_entry_point 128 "rv" $O
go v2_3r_a9_zinit DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule - 256 "$ALL" env.observations.policy.base.params.l2_imu=true $J
go v2_s9_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher rsl_rl_frames_cfg_entry_point 128 "grid nb loss" $O
go v2_s7r_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher rsl_rl_cnn_gru_cfg_entry_point 128 "grid nb loss" $O
go v2_rvii9_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco rsl_rl_frames_cfg_entry_point 128 "rv" $O
go v2_rvi_teacher DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture - 128 "rv" $O
go v2_rvi_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco rsl_rl_gru_m_cfg_entry_point 128 "rv" $O
go v2_t9_s_still DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture - 256 "grid nb replay loss" $O
echo "DONE eval_hold $(date +%H:%M)"
