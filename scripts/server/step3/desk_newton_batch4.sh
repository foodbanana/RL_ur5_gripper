#!/bin/bash
# 12/30 night: paired PhysX vs MuJoCo (Newton, 64 substeps) evals with the evaluation judge without the stall condition,
# seed 2, 64 per cell, realistic marker view; the MPCs with the params retuned under that judge (*_stab-yaw_a9_imu_rv_hold).
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SP=${STEP3_WORK:-outputs/step3}  # checkpoints in $SP/ckpt/<run>/, logs in $SP/newton/
mkdir -p "$SP/newton"
until grep -q "ALL DONE" $SP/desk_tune_hold_rv.log; do sleep 60; done
run() { local name=$1; shift; echo "== $name $(date +%H:%M:%S)"; timeout 5400 uv run --no-sync --extra isaacsim python scripts/eval_v2.py --seed 2 --envs_per_cell 64 --name $name "$@" > $SP/newton/$name.log 2>&1; echo "rc=$? $(date +%H:%M:%S)"; grep -a "mean success\|Error\|out of memory" $SP/newton/$name.log | head -3; }
J="env.terminations.grasp_success.params.stall_speed=1000.0"
R="env.observations.policy.base.params.l2_imu=true env.observations.policy.drone.params.realistic=all $J"
N="physics=newton_mjwarp env.sim.physics.num_substeps=64"
P="physics=isaacsim_physx"
A="env.actions.arm_action.joint_acc_limit=9.0 agent.num_steps_per_env=2"
for c in mpc_grasp mpc pid; do
  B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_rv_hold/best.json
  BP=$(python3 -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  ST=$(python3 -c "import json; print(json.load(open('$B'))['params'].get('stabilize', False))")
  for e in physx newton; do
    E=$P; [ $e = newton ] && E=$N
    run ${e}_hold_${c}_rv_64 --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw $R $E --baseline_params $BP --arm stabilize=$ST joint_acc_limit=9.0
  done
done
S1="--checkpoint $SP/ckpt/rvii_augmd/model_1499.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentF-NoFutTeacher-Aruco --agent rsl_rl_gru_m_cfg_entry_point"
S2="--checkpoint logs/rsl_rl/server_copies/v2_rvii9_augmd/model_1499.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco --agent rsl_rl_frames_cfg_entry_point"
S3="--checkpoint logs/rsl_rl/server_copies/v2_rvii7r_augmd/model_1499.pt --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Student-NoFutTeacher-Aruco --agent rsl_rl_cnn_gru_cfg_entry_point"
for e in physx newton; do
  E=$P; [ $e = newton ] && E=$N
  run ${e}_hold_rvii_64 $S1 $A $R $E
  run ${e}_hold_rvii9_64 $S2 $A $R $E
  run ${e}_hold_rvii7r_64 $S3 $A $R $E
done
echo "BATCH4 DONE $(date +%H:%M:%S)"
