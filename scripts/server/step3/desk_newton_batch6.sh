#!/bin/bash
# 12/31 early morning, desktop, evaluation judge without the stall condition, seed 2:
# (1) (3R)-RV paired PhysX vs MuJoCo (64 substeps), realistic view, 64 per cell (as batch4);
# (2) MPCs retuned under the new judge chose no target holding: their forecast scale / bias sweeps with the holding
#     switched on (same params), 256 per level, to check that the holding is not what makes the forecast redundant;
# (3) the 400-iteration true-future continuation (ft_t9_plusoracle) and its control (ft_t9_cont) at L1 / L2, 128 per cell.
cd "$(dirname "$0")/../../.."  # repo root
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
SP=${STEP3_WORK:-outputs/step3}  # checkpoints in $SP/ckpt/<run>/, logs in $SP/newton/
mkdir -p "$SP/newton"
run() { local name=$1; shift; echo "== $name $(date +%H:%M:%S)"; timeout 5400 uv run --no-sync --extra isaacsim python scripts/eval_v2.py --seed 2 --name $name "$@" > $SP/newton/$name.log 2>&1; echo "rc=$? $(date +%H:%M:%S)"; grep -a "mean success\|^sweep\|Error\|out of memory" $SP/newton/$name.log | head -4; }
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
N="physics=newton_mjwarp env.sim.physics.num_substeps=64"
P="physics=isaacsim_physx"
R3="--checkpoint $SP/ckpt/3r_rv/model_2999.pt --task DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule-RV"
run physx_hold_3rrv_64 $R3 --envs_per_cell 64 $O $P
run newton_hold_3rrv_64 $R3 --envs_per_cell 64 $O $N
for c in mpc_grasp mpc; do
  B=outputs/tune_baselines/${c}_stab-yaw_a9_imu_hold/best.json
  BP=$(python3 -c "import json; p=json.load(open('$B'))['params']; print(' '.join(f'{k}={v:.6g}' if isinstance(v,float) else f'{k}={v}' for k,v in p.items() if k!='stabilize'))")
  for k in pred_scale pred_bias; do
    run t1hold_${c}_${k}_holdon --controller $c --task DroneGraspRl-V2-Grasp-RB10-Stab-Yaw --envs_per_cell 256 --sweep $k --ref_cell mid:1.0 $O --baseline_params $BP --arm stabilize=True joint_acc_limit=9.0
  done
done
for pair in "ft_t9_plusoracle:DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-Oracle" "ft_t9_cont:DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture"; do
  r=${pair%%:*}; task=${pair#*:}
  C=$(ls -t logs/rsl_rl/drone_grasp_v2_rb10/*_${r}/model_*.pt | head -1)
  for lv in L1 L2; do run o9hold_${r}_${lv} --checkpoint $C --task $task --envs_per_cell 128 --level $lv $O; done
done
echo "BATCH6 DONE $(date +%H:%M:%S)"
