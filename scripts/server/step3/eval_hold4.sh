#!/bin/bash
# 12/31 night: the rest of the paper under the evaluation judge without the stall condition (seed 2; students 128 per cell /
# level, teachers and baselines 256): first the learned-vs-MPC sweeps (forecast error at mid 1.0 Hz, marker delay and drone
# drift at mid 0.5 Hz), then the student-structure runs (grid, narrowband, marker loss), then the teacher variants.
# Starts after eval_hold3.sh.  usage: bash scripts/server/step3/eval_hold4.sh
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold3" outputs/server_runs/evals/eval_hold3.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
TS=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TT=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture
ev() {  # run task agent(-) envs set...  (sets: grid nb loss L1 L2 ps pb pd delay drift)
  local run=$1 task=$2 agent=$3 envs=$4; shift 4
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  local s; for s in "$@"; do
    case $s in
      grid) X=(--name ${run}_hold) ;;
      nb) X=(--motion narrowband --name ${run}_hold_nb) ;;
      loss) X=(--sweep loss --ref_cell mid:0.5 --name ${run}_hold_loss) ;;
      L1) X=(--level L1 --name ${run}_hold_L1) ;;
      L2) X=(--level L2 --name ${run}_hold_L2) ;;
      ps) X=(--sweep pred_scale --ref_cell mid:1.0 --name ${run}_hold_ps) ;;
      pb) X=(--sweep pred_bias --ref_cell mid:1.0 --name ${run}_hold_pb) ;;
      pd) X=(--sweep pred_delay --ref_cell mid:1.0 --name ${run}_hold_pd) ;;
      delay) X=(--sweep delay --ref_cell mid:0.5 --name ${run}_hold_delay) ;;
      drift) X=(--sweep drift --ref_cell mid:0.5 --name ${run}_hold_drift) ;;
    esac
    echo "== $run $s $(date +%H:%M)"
    bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell $envs "${X[@]}" $O 2>&1 | grep -aE "^A80|^sweep|mean success|Traceback|Error"
  done
}
bl() {  # controller set...  (baselines with the *_stab-yaw_a9_imu_hold params)
  local c=$1; shift
  local B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_hold/best.json
  local BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  local ST=$(uv run --no-sync python -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  local s; for s in "$@"; do
    echo "== $c $s $(date +%H:%M)"
    uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed 2 --envs_per_cell 256 --name t1hold_${c}_$s --sweep $s --ref_cell mid:0.5 $O --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "^sweep|Traceback|Error" | tail -2
  done
}
# 1) learned vs MPC: forecast-error sweeps (MPCs done in bl_hold.sh), marker delay / drone drift
ev v2_s2rm9_augmd $TF rsl_rl_gru_m_cfg_entry_point 128 ps pb pd delay drift
ev v2_s2rm9 $TF rsl_rl_gru_m_cfg_entry_point 128 ps pb pd
ev v2_3r_a9_zinit DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule - 256 ps pb pd
ev v2_teacher_t9 $TT - 256 delay drift
for c in mpc_grasp mpc pid; do bl $c delay drift; done
# 2) student structures (clean renderings) and the augmentation variants
ev v2_s2rm9 $TF rsl_rl_gru_m_cfg_entry_point 128 grid nb loss L1 L2
ev v2_s2r9 $TF rsl_rl_gru_cfg_entry_point 128 grid nb loss
ev v2_s3m9 $TF rsl_rl_m_cfg_entry_point 128 grid nb loss
ev v2_s1m9 $TS rsl_rl_attn_m_cfg_entry_point 128 grid nb loss
ev v2_s9_9 $TS rsl_rl_frames_cfg_entry_point 128 grid nb loss
ev v2_s7r_9 $TS rsl_rl_cnn_gru_cfg_entry_point 128 grid nb loss
ev v2_s7_9 $TS rsl_rl_cfg_entry_point 128 grid nb loss
ev v2_s1nm9 DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher rsl_rl_attn_cfg_entry_point 128 grid
ev v2_s2rm9_md $TF rsl_rl_gru_m_cfg_entry_point 128 grid loss
ev v2_s2rm9_augmdx $TF rsl_rl_gru_m_aux_cfg_entry_point 128 grid loss
# 3) teacher variants
ev v2_teacher_oracle9 DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Oracle - 256 grid L1 L2 nb loss
ev v2_t9_novel DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoVel - 256 grid
for r in noquality noalign nospeed noactchg nofilter notime; do ev v2_t9_rew_$r $TT - 256 grid; done
echo "DONE eval_hold4 $(date +%H:%M)"
