#!/bin/bash
# 12/31 early morning: the remaining paper numbers under the evaluation judge without the stall condition (seed 2;
# teachers 256 per cell, students 128). Same probes and overrides as the original scripts (eval_t1 ref, eval_black,
# eval_blacknear, eval_blackheld, eval_aug1/1b, eval_phase blankfar, eval_robust, eval_blur), names <run>_hold_*.
# usage: bash scripts/server/step3/eval_hold6.sh
set -f
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
D=env.observations.policy.drone.params
I=env.observations.student_image.image.params
TS=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TT=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture
GM=rsl_rl_gru_m_cfg_entry_point
L=logs/rsl_rl/drone_grasp_v2_rb10
go() {  # run task agent(-) envs name extra...
  local run=$1 task=$2 agent=$3 envs=$4 name=$5; shift 5
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  echo "== $name $(date +%H:%M)"
  bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell $envs --name $name $O "$@" 2>&1 | grep -aE "^checkpoint|^A80|^sweep|mean success|Traceback|Error"
}
BLK="$D.student_blackout_prob=1.0 $D.student_drop_min_dist=0.15"
black() {  # run task agent: marker hidden beyond 15 cm, image clean / blank
  go $1 $2 $3 128 ${1}_hold_black $BLK $I.mode=off
  go $1 $2 $3 128 ${1}_hold_black_blank $BLK $I.mode=blank
}
blacknear() {
  go $1 $2 $3 128 ${1}_hold_blacknear $BLK $D.student_blackout_where=near $I.mode=off
  go $1 $2 $3 128 ${1}_hold_blacknear_blank $BLK $D.student_blackout_where=near $I.mode=blank
}
blackH() { go $1 $2 $3 128 ${1}_hold_blackH $BLK $I.mode=heldout; }
blankfar() { go $1 $2 $3 128 ${1}_hold_blankfar $I.mode=blank $I.blank_dist=0.15 $I.blank_where=far; }
# 1) teachers: reward-ablation reference at 1500 iterations (three seeds), no-velocity teacher, history teacher
go v2_teacher_t9 $TT - 256 v2_teacher_t9_it1500_hold --checkpoint $L/2026-12-26_02-44-10_v2_teacher_t9/model_1500.pt
go v2_teacher_t9_s2 $TT - 256 v2_teacher_t9_s2_it1500_hold --checkpoint $L/2026-12-30_00-19-57_v2_teacher_t9_s2/model_1500.pt
go v2_teacher_t9_s3 $TT - 256 v2_teacher_t9_s3_it1500_hold --checkpoint $L/2026-12-30_03-51-07_v2_teacher_t9_s3/model_1500.pt
go v2_t9_novel DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoVel - 256 v2_t9_novel_hold env.observations.policy.future=null env.observations.critic.true_future=null
HC=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture-HistCnn
go v2_teacher_t9_hc $HC - 256 v2_teacher_t9_hc_hold
go v2_teacher_t9_hc $HC - 256 v2_teacher_t9_hc_hold_nb --motion narrowband
go v2_teacher_t9_hc $HC - 256 v2_teacher_t9_hc_hold_replay --motion replay
go v2_teacher_t9_hc $HC - 256 v2_teacher_t9_hc_hold_loss --sweep loss --ref_cell mid:0.5
# 2) image probes of the final recipe (augmentation + student-only marker losses) and its variants
black v2_s2rm9_augmd $TF $GM
blackH v2_s2rm9_augmd $TF $GM
blankfar v2_s2rm9_augmd $TF $GM
blacknear v2_s2rm9_augmd $TF $GM
black v2_s2rm9_augmdx $TF rsl_rl_gru_m_aux_cfg_entry_point
blackH v2_s2rm9_augmdx $TF rsl_rl_gru_m_aux_cfg_entry_point
black v2_s2rm9_md $TF $GM
blackH v2_s2rm9_md $TF $GM
for spec in "v2_s9_augmd rsl_rl_frames_cfg_entry_point" "v2_s7r_augmd rsl_rl_cnn_gru_cfg_entry_point"; do
  set -- $spec
  black $1 $TS $2; blackH $1 $TS $2; blankfar $1 $TS $2
done
# 3) image probes of the clean students (Ours-C, candidate 7)
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_augH $I.mode=heldout
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_augH_loss --sweep loss --ref_cell mid:0.5 $I.mode=heldout
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_blank $I.mode=blank
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_blank_loss --sweep loss --ref_cell mid:0.5 $I.mode=blank
black v2_s2rm9 $TF $GM
blacknear v2_s2rm9 $TF $GM
go v2_s7_9 $TS rsl_rl_cfg_entry_point 128 v2_s7_9_hold_augH $I.mode=heldout
go v2_s7_9 $TS rsl_rl_cfg_entry_point 128 v2_s7_9_hold_blank $I.mode=blank
black v2_s7_9 $TS rsl_rl_cfg_entry_point
blacknear v2_s7_9 $TS rsl_rl_cfg_entry_point
# 4) student sweeps and levels quoted in the structure / ablation paragraphs
for spec in "v2_s2rm9 $TF $GM" "v2_s2r9 $TF rsl_rl_gru_cfg_entry_point" "v2_s3m9 $TF rsl_rl_m_cfg_entry_point"; do
  set -- $spec
  go $1 $2 $3 128 ${1}_hold_delay --sweep delay --ref_cell mid:0.5
  go $1 $2 $3 128 ${1}_hold_drift --sweep drift --ref_cell mid:0.5
done
for spec in "v2_s2r9 $TF rsl_rl_gru_cfg_entry_point" "v2_s3m9 $TF rsl_rl_m_cfg_entry_point" "v2_s1m9 $TS rsl_rl_attn_m_cfg_entry_point"; do
  set -- $spec
  go $1 $2 $3 128 ${1}_hold_ps --sweep pred_scale --ref_cell mid:1.0
  go $1 $2 $3 128 ${1}_hold_pb --sweep pred_bias --ref_cell mid:1.0
  go $1 $2 $3 128 ${1}_hold_pd --sweep pred_delay --ref_cell mid:1.0
done
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_replay --motion replay
for spec in "v2_s9_9 rsl_rl_frames_cfg_entry_point" "v2_s7r_9 rsl_rl_cnn_gru_cfg_entry_point"; do
  set -- $spec
  go $1 $TS $2 128 ${1}_hold_replay --motion replay
  go $1 $TS $2 128 ${1}_hold_L1 --level L1
  go $1 $TS $2 128 ${1}_hold_L2 --level L2
done
go v2_s3m9 $TF rsl_rl_m_cfg_entry_point 128 v2_s3m9_hold_L1 --level L1
go v2_s3m9 $TF rsl_rl_m_cfg_entry_point 128 v2_s3m9_hold_L2 --level L2
# 5) realistic view: blur probe of Ours (ii), clean Ours-C under the realistic view
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
for x in 1.0 2.0; do go v2_rvii_augmd $TFA $GM 128 v2_rvii_augmd_hold_blur$x $D.realistic=all $D.view_blur=d456 $D.view_blur_exposure=$x; done
go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_rvall $D.realistic=all
echo "DONE eval_hold6 $(date +%H:%M)"
