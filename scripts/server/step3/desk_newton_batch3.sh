#!/bin/bash
# paired PhysX vs Newton (64 substeps) evals, seed 2, 64 per cell, realistic marker view
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SP=${STEP3_WORK:-outputs/step3}  # checkpoints in $SP/ckpt/<run>/, logs in $SP/newton/
mkdir -p "$SP/newton"
run() { local name=$1; shift; echo "== $name $(date +%H:%M:%S)"; timeout 5400 uv run --no-sync --extra isaacsim python scripts/eval_v2.py --seed 2 --envs_per_cell 64 --name $name "$@" > $SP/newton/$name.log 2>&1; echo "rc=$? $(date +%H:%M:%S)"; grep -a "mean success\|Error\|out of memory" $SP/newton/$name.log | head -3; }
R="env.observations.policy.base.params.l2_imu=true env.observations.policy.drone.params.realistic=all"
N="physics=newton_mjwarp env.sim.physics.num_substeps=64"
S="--checkpoint $SP/ckpt/rvii_augmd/model_1499.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco --agent rsl_rl_gru_m_cfg_entry_point"

run physx_rvii_st15_64 $S env.actions.arm_action.joint_acc_limit=9.0 $R agent.num_steps_per_env=2 physics=isaacsim_physx env.terminations.grasp_success.params.stall_speed=0.15
run newton_rvii_st15_64 $S env.actions.arm_action.joint_acc_limit=9.0 $R agent.num_steps_per_env=2 $N env.terminations.grasp_success.params.stall_speed=0.15
run physx_mpc_grasp_rv_st15_64 --controller mpc_grasp --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw $R physics=isaacsim_physx env.terminations.grasp_success.params.stall_speed=0.15 --baseline_params below=0.117658 r_xy=0.00843705 r_z=0.0371636 rise_time=0.48427 r_c=0.0109474 k_steps=3 v_max=0.0345469 horizon=0.944993 w_u=0.0316548 w_du=0.0104035 window_weight=14.4013 window=0.465034 w_v=0.224867 t_star_max=0.750507 --arm stabilize=False joint_acc_limit=9.0
run newton_mpc_grasp_rv_st15_64 --controller mpc_grasp --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw $R $N env.terminations.grasp_success.params.stall_speed=0.15 --baseline_params below=0.117658 r_xy=0.00843705 r_z=0.0371636 rise_time=0.48427 r_c=0.0109474 k_steps=3 v_max=0.0345469 horizon=0.944993 w_u=0.0316548 w_du=0.0104035 window_weight=14.4013 window=0.465034 w_v=0.224867 t_star_max=0.750507 --arm stabilize=False joint_acc_limit=9.0
echo "BATCH3 DONE $(date +%H:%M:%S)"
