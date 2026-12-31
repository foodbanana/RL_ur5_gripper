#!/bin/bash
# 12/31 afternoon, review follow-ups under the evaluation judge (seed 2; students 128 per cell / level, the rest 256):
# forecast rotation bias (pred_rbias, reaches e(tau) also with the target holding) in the mid 1.0 Hz cell;
# B7 candidate-memory probes (q^D / q^S zeroed, shuffled, q^D averaged) for Ours-clean and Ours (ii);
# B8 forecast scale / bias / delay sweeps in the small 1.5 Hz cell.  Starts after eval_hold10.sh.
# usage: setsid nohup bash scripts/server/step3/eval_hold12.sh > outputs/server_runs/evals/eval_hold12.log 2>&1 &
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold10" outputs/server_runs/evals/eval_hold10.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
RV="env.observations.policy.drone.params.realistic=all"
PR=env.observations.student_memory.tokens.params.probe
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
T3=DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule
GM=rsl_rl_gru_m_cfg_entry_point
F="^checkpoint|^A80|^sweep|mean success|Traceback|Error"
go() {  # run task agent(-) envs name extra...
  local run=$1 task=$2 agent=$3 envs=$4 name=$5; shift 5
  local A=(); [[ "$agent" != "-" ]] && A=(--agent $agent)
  echo "== $name $(date +%H:%M)"
  bash scripts/server/eval.sh $run --task $task "${A[@]}" --seed 2 --envs_per_cell $envs --name $name $O "$@" 2>&1 | grep -aE "$F"
}
bl() {  # controller name extra...: the baselines with the *_stab-yaw_a9_imu_hold params
  local c=$1 name=$2; shift 2
  local B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_hold/best.json
  local BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  local ST=$(uv run --no-sync python -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  echo "== $name $(date +%H:%M)"
  uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed 2 --envs_per_cell 256 --name $name "$@" $O --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "$F"
}
# 1) forecast rotation bias, mid 1.0 Hz
RB="--sweep pred_rbias --ref_cell mid:1.0"
go v2_s2rm9_augmd $TF $GM 128 v2_s2rm9_augmd_hold_prb $RB
go v2_rvii_augmd $TFA $GM 128 v2_rvii_augmd_hold_rvall_prb $RB $RV
go v2_3r_a9_zinit $T3 - 256 v2_3r_a9_zinit_hold_prb $RB
for c in mpc_grasp mpc; do bl $c t1hold_${c}_pred_rbias $RB; done
# 2) B7 memory probes
for p in qd_zero qd_shuffle qd_mean qs_zero qs_shuffle; do go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_mem_$p $PR=$p; done
for p in qd_zero qd_mean; do go v2_s2rm9 $TF $GM 128 v2_s2rm9_hold_mem_${p}_loss --sweep loss --ref_cell mid:0.5 $PR=$p; done
for p in qd_zero qd_shuffle qd_mean; do go v2_rvii_augmd $TFA $GM 128 v2_rvii_augmd_hold_rvall_mem_$p $RV $PR=$p; done
# 3) B8 forecast sweeps in the small 1.5 Hz cell
for s in pred_scale pred_bias pred_delay; do
  X="--sweep $s --ref_cell small:1.5"
  go v2_s2rm9_augmd $TF $GM 128 v2_s2rm9_augmd_hold_s15_$s $X
  go v2_3r_a9_zinit $T3 - 256 v2_3r_a9_zinit_hold_s15_$s $X
  for c in mpc_grasp mpc; do bl $c t1hold_${c}_s15_$s $X; done
done
echo "DONE eval_hold12 $(date +%H:%M)"
