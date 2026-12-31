#!/bin/bash
# 12/31 0시 50분: t9 (ideal view) on MuJoCo/Newton at 4-128 substeps with the evaluation judge without the stall condition,
# seed 2, 64 per cell (PhysX at the same judge: physx_t9_nostall_64 = 72.7)
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SP=${STEP3_WORK:-outputs/step3}  # checkpoints in $SP/ckpt/<run>/, logs in $SP/newton/
mkdir -p "$SP/newton"
J="env.terminations.grasp_success.params.stall_speed=1000.0"
for n in 4 8 16 32 64 128; do
  name=newton_hold_t9_sub${n}_64
  echo "== $name $(date +%H:%M:%S)"
  timeout 5400 uv run --no-sync --extra isaacsim python scripts/eval_v2.py --checkpoint $SP/ckpt/t9/model_2999.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture --seed 2 --envs_per_cell 64 --name $name env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J physics=newton_mjwarp env.sim.physics.num_substeps=$n > $SP/newton/$name.log 2>&1
  echo "rc=$? $(grep -a 'mean success' $SP/newton/$name.log | sed 's/.*mean success/mean success/')"
  python3 -c "import json,glob; d=json.load(open(glob.glob('outputs/eval/$name*/summary.json')[0])); print(d['judge_failures_after_close'], {k:v for k,v in d['failure_ends'].items() if v>30})"
done
echo "BATCH5 DONE $(date +%H:%M:%S)"
