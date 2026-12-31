#!/bin/bash
# 12/31 afternoon, review item B2: forecast off (pred_hold: scale 0 = the base pose of now at every tau, and 1) in the
# mid 1.0 Hz cell, 256 per level, seed 2, evaluation judge, for the methods of the forecast-error sweeps.
# Starts after eval_hold8.sh.  usage: setsid nohup bash scripts/server/step3/eval_hold9.sh > outputs/server_runs/evals/eval_hold9.log 2>&1 &
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold8" outputs/server_runs/evals/eval_hold8.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
X="--sweep pred_hold --ref_cell mid:1.0 --seed 2 --envs_per_cell 256"
TF=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher
TFA=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco
GM=rsl_rl_gru_m_cfg_entry_point
F="^A80|^sweep|mean success|Traceback|Error"
echo "== v2_s2rm9_augmd ph $(date +%H:%M)"
bash scripts/server/eval.sh v2_s2rm9_augmd --task $TF --agent $GM $X --name v2_s2rm9_augmd_hold_ph $O 2>&1 | grep -aE "$F"
echo "== v2_rvii_augmd ph rv $(date +%H:%M)"
bash scripts/server/eval.sh v2_rvii_augmd --task $TFA --agent $GM $X --name v2_rvii_augmd_hold_rvall_ph $O env.observations.policy.drone.params.realistic=all 2>&1 | grep -aE "$F"
echo "== v2_3r_a9_zinit ph $(date +%H:%M)"
bash scripts/server/eval.sh v2_3r_a9_zinit --task DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule $X --name v2_3r_a9_zinit_hold_ph $O 2>&1 | grep -aE "$F"
for c in mpc_grasp mpc; do
  B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_hold/best.json
  BP=$(uv run --no-sync python -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  ST=$(uv run --no-sync python -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  echo "== $c ph $(date +%H:%M)"
  uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw $X --name t1hold_${c}_pred_hold $O --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "$F"
done
echo "DONE eval_hold9 $(date +%H:%M)"
