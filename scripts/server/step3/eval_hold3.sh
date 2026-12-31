#!/bin/bash
# 12/30 23:50: evaluation judge without the stall condition for the teacher's other two training seeds (all Table 1 sets)
# and for (3R) at its start (zero residual, model_0). Seed 2, 256 per cell.  usage: bash scripts/server/step3/eval_hold3.sh
set -f
cd "$(dirname "$0")/../../.."  # repo root
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
J="env.terminations.grasp_success.params.stall_speed=1000.0"
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true $J"
T=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-NoFuture
for run in v2_teacher_t9_s2 v2_teacher_t9_s3; do
  for s in grid L1 L2 nb replay loss; do
    case $s in
      grid) X=(--name ${run}_hold) ;;
      L1) X=(--level L1 --name ${run}_hold_L1) ;;
      L2) X=(--level L2 --name ${run}_hold_L2) ;;
      nb) X=(--motion narrowband --name ${run}_hold_nb) ;;
      replay) X=(--motion replay --name ${run}_hold_replay) ;;
      loss) X=(--sweep loss --ref_cell mid:0.5 --name ${run}_hold_loss) ;;
    esac
    echo "== $run $s $(date +%H:%M)"
    bash scripts/server/eval.sh $run --task $T --seed 2 --envs_per_cell 256 "${X[@]}" $O 2>&1 | grep -aE "^A80|^sweep|mean success|Traceback|Error"
  done
done
echo "== v2_3r_a9_zinit model_0 $(date +%H:%M)"
bash scripts/server/eval.sh v2_3r_a9_zinit --checkpoint logs/rsl_rl/drone_grasp_v2_rb10/2026-12-27_03-22-55_v2_3r_a9_zinit/model_0.pt --task DroneGraspRl-V2-Grasp-RB10-Yaw-ResidualMPC-A9-Rule --seed 2 --envs_per_cell 256 --name v2_3r_a9_zinit_m0_hold env.observations.policy.base.params.l2_imu=true $J 2>&1 | grep -aE "^A80|mean success|Traceback|Error"
echo "DONE eval_hold3 $(date +%H:%M)"
