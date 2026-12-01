#!/bin/bash
# v13 memory env, single GPU, 3 epochs (29 Nov 2026): shapes, token layout and training start.
set -uo pipefail
cd /share/portal/kk837/gen_mechanics
source <(sed -n '/^OBS=/,/^LEARN=/p' experiments/28nov_all_fingers/run_trial.sh)
H=",joint_pos_hist,action_target_hist,keypoints_rel_ee_hist]"
OBS="${OBS%]}$H"; STATE="${STATE%]}$H"
ENV="${ENV//env.obs.obs_list=*env.obs.state_list=/XX}"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.wrist_max_speed_lin=0.1 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=False env.log.design_stats=True env.obs.fixed_joint_range_deg=[-30.0,90.0] env.action.fixed_finger_range_deg=[-30.0,90.0]"
rm -rf debug_outputs/train_logs/29nov_v13_smoke
env ALLF_ON=1 ALLF_DIST=0.02 ALLF_WINDOW=1 ALLF_GUIDE=0 TASKS=pen_repose PEN_SHAPE=box ARCH=transformer NUM_ENVS=12288 SEED=100 GAMMA=0.99 \
    FINGER_RESET=1.0 KEYPOINT=best_so_far HAND="multi:template:debug_outputs/coevolve/v12/k5_allf/gen_0000/manifest.json" HAND_TAG=evo \
    RUN_TAG=mem_smoke LOG_GROUP=29nov_v13_smoke EPOCHS=3 EXTRA_HYDRA="$ENV $NET $LEARN" WANDB=0 VIEWER_INTERVAL=100000000 VIEWER_LEN=10 \
    bash experiments/29nov_v13/olympics_mem.sub
