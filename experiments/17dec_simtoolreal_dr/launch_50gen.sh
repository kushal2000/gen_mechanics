#!/bin/bash
# The 50-generation SimToolReal-DR co-evolution run (17 Dec 2026; approved by the user).
# v16 "ours" (evo_shell_motor) from scratch, with: no object_vel in the actor; SimToolReal's randomisation at full strength
# from step 0 (action delay 0-2, actor obs delay 0-2, pen-pose delay 0-9 + 1 cm / 5 deg noise, joint-vel noise 0.1);
# full 6-DoF repose: the pen's 4 keypoints are its bounding-box corners (env.pen.keypoints=corners, SimToolReal / P2P;
# v16's on-axis keypoints cannot see roll), goals uniform over SO(3) as before, no symmetry reduction;
# the per-finger transformer central-value critic (CRITIC=clean: the actor's fields, clean, plus object_vel; CRITIC=privileged:
# v16's full state_list), with rl_games' SAPG off-policy value fix (cv_offpolicy_coef_fix: the leader's off-policy values
# read the right block's coefficient in 'states'; see experiments/17dec_simtoolreal_dr/diag_compare.py); 4 GPUs x 12,288 = 49,152 envs (the critic
# at 2 x 24,576 fills the 48 GB RTX 6000 Ada and one quick-test arm hit a PhysX CUDA OOM).
#   bash experiments/17dec_simtoolreal_dr/launch_50gen.sh [--dry-run]
set -e
cd "$(dirname "$0")/../.."
RUN=${RUN:-debug_outputs/coevolve/17dec_simtoolreal_dr/evo_dr_asym}
OBS=joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,palm_extents,task_onehot
DR="env.action.use_action_delay=True env.action.action_delay_max=2 env.dr.use_obs_delay=True env.dr.obs_delay_max=3 env.dr.use_object_pose_delay_noise=True env.dr.object_pose_delay_max=10 env.dr.object_pose_xyz_noise_std=0.01 env.dr.object_pose_rotation_noise_deg=5.0 env.dr.joint_vel_noise_std=0.1"
KP="env.pen.keypoints=corners"
CRITIC=${CRITIC:-clean}
STATE=""
[ "$CRITIC" = clean ] && STATE="--state-list joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot"
D=".venv_isaacsim/bin/python -m coevolution.coevolve.driver"
[ -f "$RUN/config.json" ] || nice $D init --run "$RUN" --agent rl_games_joint_transformer_asym_cfg_entry_point \
    --obs-list "$OBS" $STATE --env-extra "$KP $DR" \
    --agent-extra "+agent.params.config.cv_offpolicy_coef_fix=True" --gpus 4 --total-envs 49152 --epochs-per-gen 1302 --max-gen 50 \
    --mem-gb 240 --job-name T1_evo_dr_asym --wandb-project coevolve_17dec_simtoolreal_dr
$D submit --run "$RUN" "$@"
