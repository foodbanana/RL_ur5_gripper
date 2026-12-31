#!/bin/bash
# 12/31: no-marker candidate 1 (v2_s1nm9) probes under the evaluation judge (as eval_phase.sh / eval_aug1b.sh): marker-loss
# sweep, image blanked everywhere / beyond 15 cm / within 15 cm; seed 2, 128 per cell. Starts after eval_hold6.sh.
set -f
cd "$(dirname "$0")/../../.."  # repo root
until grep -q "^DONE eval_hold6" outputs/server_runs/evals/eval_hold6.log 2>/dev/null; do sleep 60; done
export DGR_ALLOW_BUSY_GPU=1
source scripts/server/env.sh 1 > /dev/null 2>&1
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
O="env.actions.arm_action.joint_acc_limit=9.0 env.observations.policy.base.params.l2_imu=true env.terminations.grasp_success.params.stall_speed=1000.0"
I=env.observations.student_image.image.params
T=DroneGraspRl-V2-Grasp-RB10-Stab-Yaw-StudentNoMarker-NoFutTeacher
go() { local name=$1; shift; echo "== $name $(date +%H:%M)"; bash scripts/server/eval.sh v2_s1nm9 --task $T --agent rsl_rl_attn_cfg_entry_point --seed 2 --envs_per_cell 128 --name $name $O "$@" 2>&1 | grep -aE "^A80|^sweep|mean success|Traceback|Error"; }
go v2_s1nm9_hold_loss --sweep loss --ref_cell mid:0.5
go v2_s1nm9_hold_blank $I.mode=blank
go v2_s1nm9_hold_blankfar $I.mode=blank $I.blank_dist=0.15 $I.blank_where=far
go v2_s1nm9_hold_blanknear $I.mode=blank $I.blank_dist=0.15 $I.blank_where=near
echo "DONE eval_hold7 $(date +%H:%M)"
