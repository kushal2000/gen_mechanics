#!/bin/bash
# Quick trial (28 Nov 2026): v11's gen-17 policy fine-tuned 600 epochs on v11's gen-18 training hands, wrist 0.1 m/s,
# four arms in parallel on this node's GPU, the whole-finger windowed gate (allfingers_env.py): A off, B within 2 cm in
# the last 1 s, C within 2 cm in the last 2 s, D within 5 cm in the last 1 s.
set -uo pipefail
cd /share/portal/kk837/gen_mechanics
R=debug_outputs/coevolve/v11/k5_margin
CKPT=$R/gen_0017/policy.pth
MAN=$R/gen_0018/manifest.json
OBS="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]"
STATE="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,closest_fingertip_dist,progress,successes,reward]"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.wrist_max_speed_lin=0.1 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=False env.log.design_stats=True env.obs.fixed_joint_range_deg=[-30.0,90.0] env.action.fixed_finger_range_deg=[-30.0,90.0]"
NET="agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] agent.params.network.compile_net=true agent.params.network.affine_norm=false agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true agent.params.network.masked_arm_dims=[3,4,5]"
LEARN="agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=16384 agent.params.config.mini_epochs=2 agent.params.config.expl_reward_coef_scale=0.001"
run() {   # name ALLF_ON ALLF_DIST ALLF_WINDOW
  rm -rf debug_outputs/train_logs/28nov_all_fingers/$1
  env ALLF_ON=$2 ALLF_GUIDE=0 ALLF_DIST=$3 ALLF_WINDOW=$4 TASKS=pen_repose PEN_SHAPE=box ARCH=transformer NUM_ENVS=12288 SEED=100 GAMMA=0.99 \
      FINGER_RESET=1.0 KEYPOINT=best_so_far HAND="multi:template:$MAN" HAND_TAG=evo RUN_TAG="allf_$1" \
      LOG_GROUP="28nov_all_fingers/$1" EPOCHS="${EPOCHS:-600}" EXTRA_HYDRA="$ENV $NET $LEARN" WANDB=0 VIEWER_INTERVAL=100000000 VIEWER_LEN=10 \
      CHECKPOINT="$CKPT" CHECKPOINT_MODE=weights \
      bash experiments/28nov_all_fingers/olympics_allfingers.sub > experiments/28nov_all_fingers/train_$1.log 2>&1
  echo "[trial] $1 exit $? $(grep -c 'MAX EPOCHS' experiments/28nov_all_fingers/train_$1.log)"
}
run A_off 0 0.02 1 &
sleep 90; run B_whole2cm_1s 1 0.02 1 &
sleep 90; run C_whole2cm_2s 1 0.02 2 &
sleep 90; run D_whole5cm_1s 1 0.05 1 &
wait
echo "[trial] all done"
