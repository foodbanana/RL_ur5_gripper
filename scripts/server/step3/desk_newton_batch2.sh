#!/bin/bash
# paired PhysX vs Newton (64 substeps), seed 2, 64 per cell, realistic view: candidate 9 (ii)
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SP=${STEP3_WORK:-outputs/step3}  # checkpoints in $SP/ckpt/<run>/, logs in $SP/newton/
mkdir -p "$SP/newton"
run() { local name=$1; shift; echo "== $name $(date +%H:%M:%S)"; timeout 5400 uv run --no-sync --extra isaacsim python scripts/eval_v2.py --seed 2 --envs_per_cell 64 --name $name "$@" > $SP/newton/$name.log 2>&1; echo "rc=$? $(date +%H:%M:%S)"; grep -a "mean success\|Error\|out of memory" $SP/newton/$name.log | head -3; }
R="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true env.observations.policy.drone.params.realistic=all agent.num_steps_per_env=2"
S="--checkpoint logs/rsl_rl/server_copies/v2_rvii9_augmd/model_1499.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco --agent rsl_rl_frames_cfg_entry_point"
run physx_rvii9_64 $S $R physics=isaacsim_physx
run newton_rvii9_64 $S $R physics=newton_mjwarp env.sim.physics.num_substeps=64
echo "BATCH2 DONE $(date +%H:%M:%S)"
