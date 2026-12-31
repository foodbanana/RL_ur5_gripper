#!/bin/bash
# 12/31 afternoon, review items B4-B6 under the evaluation judge (seed 2; learned 128 per cell, baselines 256):
# B4 marker removed within 15 cm for Ours (ii) under the realistic view; B5 candidate 1 under the realistic view with
# motion blur / unseen backgrounds (and Ours (ii) unseen backgrounds); B6 narrowband, marker loss, ship replay for
# every row of the realistic table, and ship replay for 9 / 7-R of the system table.  Starts after eval_hold9.sh.
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold9" outputs/server_runs/evals/eval_hold9.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
D=env.observations.policy.drone.params
I=env.observations.student_image.image.params
RV="$D.realistic=all"
BLK="$D.student_blackout_prob=1.0 $D.student_drop_min_dist=0.15"
TS=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
TSA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco
TNM=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher
TT=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture
T3R=DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule-RV
GM=rsl_rl_gru_m_cfg_entry_point
F="^checkpoint|^A80|^sweep|mean success|Traceback|Error"
go() {  # run task agent(-) name extra...
  local run=$1 task=$2 agent=$3 name=$4; shift 4
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  echo "== $name $(date +%H:%M)"
  bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell 128 --name $name $O "$@" 2>&1 | grep -aE "$F"
}
three() {  # run task agent prefix extra...: narrowband, marker loss, ship replay
  local run=$1 task=$2 agent=$3 pre=$4; shift 4
  go $run $task $agent ${pre}_nb --motion narrowband "$@"
  go $run $task $agent ${pre}_loss --sweep loss --ref_cell mid:0.5 "$@"
  go $run $task $agent ${pre}_replay --motion replay "$@"
}
bl() {  # controller prefix: narrowband, marker loss, ship replay with the realistic-view params
  local c=$1 pre=$2
  local B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_rv_hold/best.json
  local BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  local ST=$(uv run --no-sync python -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  local X
  for X in "nb --motion narrowband" "loss --sweep loss --ref_cell mid:0.5" "replay --motion replay"; do
    set -- $X; local s=$1; shift
    echo "== ${pre}_$s $(date +%H:%M)"
    uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed 2 --envs_per_cell 256 --name ${pre}_$s "$@" $O $RV --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "$F"
  done
}
# B4: Ours (ii), marker estimate removed within 15 cm (student only), realistic view
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rvall_blacknear $RV $BLK $D.student_blackout_where=near $I.mode=off
# B5: candidate 1 (no marker estimate) under the realistic view: motion blur on the marker (its yaw rule), unseen backgrounds
for x in 1.0 2.0; do go v2_s1nm9 $TNM rsl_rl_attn_cfg_entry_point v2_s1nm9_hold_rvall_blur$x $RV $D.view_blur=d456 $D.view_blur_exposure=$x; done
go v2_s1nm9 $TNM rsl_rl_attn_cfg_entry_point v2_s1nm9_hold_rvall_augH $RV $I.mode=heldout
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rvall_augH $RV $I.mode=heldout
# B6: the empty columns of the realistic table
three v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rvall $RV
three v2_rvii9_augmd $TSA rsl_rl_frames_cfg_entry_point v2_rvii9_augmd_hold_rvall $RV
three v2_rvii7r_augmd $TSA rsl_rl_cnn_gru_cfg_entry_point v2_rvii7r_augmd_hold_rvall $RV
three v2_rvi_augmd $TFA $GM v2_rvi_augmd_hold_rvall $RV
three v2_rvi_teacher $TT - v2_rvi_teacher_hold_rvall $RV
three v2_s1nm9 $TNM rsl_rl_attn_cfg_entry_point v2_s1nm9_hold_rvall $RV
for spec in "v2_3r_a9_rv_hold_rvall_nb --motion narrowband" "v2_3r_a9_rv_hold_rvall_loss --sweep loss --ref_cell mid:0.5" "v2_3r_a9_rv_hold_rvall_replay --motion replay"; do
  set -- $spec; n=$1; shift
  echo "== $n $(date +%H:%M)"
  bash scripts/server/eval.sh v2_3r_a9_rv --task $T3R --seed 2 --envs_per_cell 128 --name $n "$@" env.observations.policy.base.params.l2_imu=true $J 2>&1 | grep -aE "$F"
done
for c in pid mpc mpc_grasp; do bl $c t1hold_${c}_rv; done
# B6: ship replay for 9 and 7-R of the system table (ideal view)
go v2_s9_augmd $TS rsl_rl_frames_cfg_entry_point v2_s9_augmd_hold_replay --motion replay
go v2_s7r_augmd $TS rsl_rl_cnn_gru_cfg_entry_point v2_s7r_augmd_hold_replay --motion replay
echo "DONE eval_hold10 $(date +%H:%M)"
