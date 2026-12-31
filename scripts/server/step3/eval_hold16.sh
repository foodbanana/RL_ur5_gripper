#!/bin/bash
# 12/31 night, review item B10: every row of the system table, the L1/L2 table and the realistic-view table once more
# with evaluation seed 3, which no decision has used (baselines were tuned on seed 1 and confirmed on seed 2; every
# other choice was made on seed 2). Same models, settings and episode counts as the seed-2 rows: evaluation judge
# without the stall condition, 256 per cell for teacher / baselines / (3R) / (S), 128 for students and the realistic
# (3R). Output names end in _s3. Two parts that can run next to each other on GPU 1 (no run name in both):
#   ideal: system table + L1/L2 table (56 evaluations)    rv: realistic-view table (40 evaluations)
# usage: setsid nohup bash scripts/server/step3/eval_hold16.sh ideal > outputs/server_runs/evals/eval_hold16_ideal.log 2>&1 &
#        setsid nohup bash scripts/server/step3/eval_hold16.sh rv > outputs/server_runs/evals/eval_hold16_rv.log 2>&1 &
set -f
part=${1:?part: ideal or rv}
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SEED=3
J="env.terminations.grasp_success.params.stall_speed=1000.0"
H="env.observations.policy.base.params.l2_imu=true $J"
O="env.actions.arm_action.joint_acc_limit=9.0 $H"
D=env.observations.policy.drone.params
RV="$D.realistic=all"
TT=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture
TS=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TFA=$TF-Aruco
TSA=$TS-Aruco
TNM=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher
T3R=DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule
GM=rsl_rl_gru_m_cfg_entry_point
F="^checkpoint|^A80|^sweep|mean success|Traceback|Error"
setx() {  # set name -> X (eval options of one column set)
  case $1 in
    grid) X=(--name ${2}_s3) ;;
    L1) X=(--level L1 --name ${2}_L1_s3) ;;
    L2) X=(--level L2 --name ${2}_L2_s3) ;;
    nb) X=(--motion narrowband --name ${2}_nb_s3) ;;
    replay) X=(--motion replay --name ${2}_replay_s3) ;;
    loss) X=(--sweep loss --ref_cell mid:0.5 --name ${2}_loss_s3) ;;
  esac
}
go() {  # run task agent(-) envs prefix "sets" overrides...
  local run=$1 task=$2 agent=$3 envs=$4 pre=$5 sets=$6; shift 6
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  local s
  for s in $sets; do
    setx $s $pre
    echo "== $run $s $(date +%H:%M)"
    bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed $SEED --envs_per_cell $envs "${X[@]}" "$@" 2>&1 | grep -aE "$F"
  done
}
bl() {  # controller tune-folder prefix "sets" overrides...: retuned baselines (best.json), 256 per cell
  local c=$1 tune=$2 pre=$3 sets=$4; shift 4
  local B=outputs/tune_baselines/$tune/best.json
  local BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  local ST=$(uv run --no-sync python -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  local s
  for s in $sets; do
    setx $s $pre
    echo "== $c $tune $s $(date +%H:%M)"
    uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed $SEED --envs_per_cell 256 "${X[@]}" "$@" $H --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "$F"
  done
}
ALL="grid L1 L2 nb replay loss"
if [[ $part == ideal ]]; then
  for c in mpc_grasp mpc pid; do bl $c ${c}_stab-yaw_a9_imu_hold t1hold_$c "$ALL"; done
  go v2_teacher_t9 $TT - 256 v2_teacher_t9_hold "$ALL" $O
  go v2_s2rm9_augmd $TF $GM 128 v2_s2rm9_augmd_hold "$ALL" $O
  go v2_3r_a9_zinit $T3R - 256 v2_3r_a9_zinit_hold "$ALL" $H
  go v2_s9_augmd $TS rsl_rl_frames_cfg_entry_point 128 v2_s9_augmd_hold "grid nb loss replay" $O
  go v2_s7r_augmd $TS rsl_rl_cnn_gru_cfg_entry_point 128 v2_s7r_augmd_hold "grid nb loss replay" $O
  go v2_t9_s_still $TT - 256 v2_t9_s_still_hold "grid nb replay loss" $O
  for r in v2_teacher_t9_s2 v2_teacher_t9_s3; do go $r $TT - 256 ${r}_hold "grid nb replay loss" $O; done
elif [[ $part == rv ]]; then
  for c in mpc_grasp mpc pid; do bl $c ${c}_stab-yaw_a9_imu_rv_hold t1hold_${c}_rv "grid nb loss replay" $RV; done
  go v2_rvii_augmd $TFA $GM 128 v2_rvii_augmd_hold_rvall "grid nb loss replay" $O $RV
  go v2_rvii9_augmd $TSA rsl_rl_frames_cfg_entry_point 128 v2_rvii9_augmd_hold_rvall "grid nb loss replay" $O $RV
  go v2_rvii7r_augmd $TSA rsl_rl_cnn_gru_cfg_entry_point 128 v2_rvii7r_augmd_hold_rvall "grid nb loss replay" $O $RV
  go v2_rvi_teacher $TT - 128 v2_rvi_teacher_hold_rvall "grid nb loss replay" $O $RV
  go v2_rvi_augmd $TFA $GM 128 v2_rvi_augmd_hold_rvall "grid nb loss replay" $O $RV
  go v2_s1nm9 $TNM rsl_rl_attn_cfg_entry_point 128 v2_s1nm9_hold_rvall "grid nb loss replay" $O $RV
  go v2_3r_a9_rv $T3R-RV - 128 v2_3r_a9_rv_hold_rvall "grid nb loss replay" $H
else
  echo "part: ideal or rv" >&2; exit 2
fi
echo "DONE eval_hold16 $part $(date +%H:%M)"
