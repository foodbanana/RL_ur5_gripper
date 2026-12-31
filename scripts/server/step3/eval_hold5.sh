#!/bin/bash
# 12/31 night: realistic-view diagnostics under the evaluation judge without the stall condition (seed 2; 128 per cell,
# baselines 256): ideal-view evaluation and image blanking of the realistic-view runs, the visibility-part probes, and the
# ideal-view policies evaluated under the realistic view. Starts after eval_hold3.sh, runs beside eval_hold4.sh.
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold3" outputs/server_runs/evals/eval_hold3.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
D=env.observations.policy.drone.params
I=env.observations.student_image.image.params
RV="$D.realistic=all"
FM=$PWD/outputs/server_runs/finger_none.npz
DET="$D.view_detect=[[0.0,1.0],[2.0,1.0]]"
BIAS="$D.view_bias=[[0.0,0.0],[1.0,0.0]]"
FIN="$D.view_finger_mask=$FM"
go() {  # run task agent(-) name overrides...
  local run=$1 task=$2 agent=$3 name=$4; shift 4
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  echo "== $name $(date +%H:%M)"
  bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell 128 --name $name $O "$@" 2>&1 | grep -aE "^A80|mean success|Traceback|Error"
}
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
TSA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco
GM=rsl_rl_gru_m_cfg_entry_point
# realistic-view runs: ideal view, image blanked beyond / within 15 cm
for spec in "v2_rvii_augmd $TFA $GM" "v2_rvii9_augmd $TSA rsl_rl_frames_cfg_entry_point" "v2_rvii7r_augmd $TSA rsl_rl_cnn_gru_cfg_entry_point" "v2_rvi_augmd $TFA $GM"; do
  set -- $spec; r=$1; t=$2; a=$3
  go $r $t $a ${r}_hold_ideal
  go $r $t $a ${r}_hold_rvall_blankfar $RV $I.mode=blank $I.blank_where=far
  go $r $t $a ${r}_hold_rvall_blanknear $RV $I.mode=blank $I.blank_where=near
done
go v2_rvi_teacher DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture - v2_rvi_teacher_hold_ideal
# visibility-part probes
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rv_detfull_nobias $RV $DET $BIAS
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rv_detfull $RV $DET
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rv_nobias $RV $BIAS
go v2_rvii_augmd $TFA $GM v2_rvii_augmd_hold_rv_nofinger $RV $FIN
go v2_rvii9_augmd $TSA rsl_rl_frames_cfg_entry_point v2_rvii9_augmd_hold_rv_detfull_nobias $RV $DET $BIAS
# ideal-view policies under the realistic view
go v2_teacher_t9 DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture - v2_teacher_t9_hold_rvall $RV
go v2_s2rm9_augmd DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher $GM v2_s2rm9_augmd_hold_rvall $RV
go v2_s1nm9 DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher rsl_rl_attn_cfg_entry_point v2_s1nm9_hold_rvall $RV
B=outputs/tune_baselines/mpc_grasp_stab-yaw_a9_imu_hold/best.json
BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
echo "== t1hold_mpc_grasp_idealparams_rvall $(date +%H:%M)"
uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller mpc_grasp --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed 2 --envs_per_cell 256 --name t1hold_mpc_grasp_idealparams_rvall $O $RV --baseline_params $BP --arm stabilize=False joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "mean success|Traceback|Error" | tail -2
echo "DONE eval_hold5 $(date +%H:%M)"
