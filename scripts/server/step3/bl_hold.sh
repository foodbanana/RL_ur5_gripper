#!/bin/bash
# 12/30 night: Table 1 extras for the baselines retuned with the evaluation judge without the stall condition
# (best.json of *_stab-yaw_a9_imu_hold, tuned on the desktop): narrowband, marker loss, replay, L1, L2, then the forecast sweeps.
# Seed 2, 256 per cell, ideal marker view. usage: bash scripts/server/step3/bl_hold.sh
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
H="env.observations.policy.base.params.l2_imu=true env.terminations.grasp_success.params.stall_speed=1000.0"
bp() { uv run --no-sync python -c "import json; p=json.load(open('$1'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))"; }
st() { uv run --no-sync python -c "import json; print(json.load(open('$1'))['params'].get('stabilize', False))"; }
for pass in 1 2; do
  for c in mpc_grasp mpc pid; do
    B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_hold/best.json
    BP=$(bp $B); ST=$(st $B)
    run() { echo "== $c $1 $(date +%H:%M)"; uv run --no-sync --extra isaacsim python scripts/eval_v2.py --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --seed 2 --envs_per_cell 256 --name t1hold_${c}_$1 "${@:2}" $H --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0 --kit_args "$DGR_KIT_ARGS" 2>&1 | grep -aE "^A80|^sweep|mean success|Traceback|Error" | tail -3; }
    if [ $pass = 1 ]; then
      run nb --motion narrowband
      run loss --sweep loss --ref_cell mid:0.5
      run replay --motion replay
      run L1 --level L1
      run L2 --level L2
    elif [ $c != pid ]; then
      for s in pred_scale pred_bias pred_delay; do run $s --sweep $s --ref_cell mid:1.0; done
    fi
  done
done
echo "DONE bl_hold $(date +%H:%M)"
