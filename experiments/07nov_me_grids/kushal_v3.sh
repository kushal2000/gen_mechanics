#!/bin/bash
# Kushal's v3 co-evolution unchanged (experiments/07nov_v3/coevolve_v3.py: one task, pen_repose; each cell keeps its
# top 16 by the design value net's predicted goals; K = 5 rounds; 4,096 trained per iteration, stratified by cell), from
# the same v3 seed population as the ME-grid arms (debug_outputs/me_grids/seeds). Its training block is
# experiments/07nov_v3/coevolve_v3.sub's, run here in a restartable loop (a requeued job retrains its current iteration).
# RUN (default debug_outputs/me_grids/kushal_v3/k5), K (5), MAX_GEN (12).
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
C=experiments/07nov_v3/coevolve_v3.py
RUN="${RUN:-debug_outputs/me_grids/kushal_v3/k5}"
MAX_GEN="${MAX_GEN:-12}"
[[ -s "$RUN/state.json" ]] || $P $C init --run "$RUN" --seeds debug_outputs/me_grids/seeds --k "${K:-5}" --expl-scale 0.001

OBS="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]"
STATE="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,closest_fingertip_dist,progress,successes,reward]"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=True env.log.design_stats=True"
NET="agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] agent.params.network.compile_net=true agent.params.network.affine_norm=false agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true agent.params.network.masked_arm_dims=[3,4,5]"
LEARN="agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=16384 agent.params.config.mini_epochs=2 agent.params.config.expl_reward_coef_scale=0.001"

while :; do
    read -r G TRAINED CKPT < <($P -c "import json; s = json.load(open('$RUN/state.json')); print(s['generation'], int(s['trained']), s['checkpoint'] or '-')")
    (( G >= MAX_GEN )) && { echo "[kushal_v3] reached MAX_GEN $MAX_GEN"; break; }
    GD=$RUN/$(printf gen_%04d "$G")
    if [[ "$TRAINED" == 0 ]]; then
        echo "[kushal_v3] gen $G training on $(hostname) from $CKPT, $(date)"
        LOG_GROUP="me_grids/kushal_v3/$(basename "$RUN")/$(basename "$GD")"
        OLD=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ 2>/dev/null | head -1 || true)
        OLD_CK=$( [[ -n "$OLD" ]] && ls "$OLD"*/nn/last_*_ep_2500_*.pth 2>/dev/null | head -1 || true)
        if [[ -n "$OLD_CK" ]] && (( $(ls "$OLD"design_stats/step_*.npz 2>/dev/null | wc -l) >= 26 )); then
            echo "[kushal_v3] gen $G: finishing from the interrupted run's epoch-2500 checkpoint, $(date)"   # a late preemption
            cp "$OLD_CK" "$GD/policy.pth"
            echo "finished from $OLD_CK after an interruption, $(date)" > "$GD/RECOVERED.txt"
            $P $C trained --run "$RUN" --train-run "$OLD" --checkpoint "$GM_ROOT/$GD/policy.pth"
            continue
        fi
        rm -rf "debug_outputs/train_logs/$LOG_GROUP"
        CK_VARS=()
        [[ "$CKPT" != "-" ]] && CK_VARS=(CHECKPOINT="$GM_ROOT/$CKPT" CHECKPOINT_MODE=weights)
        env TASKS=pen_repose PEN_SHAPE=box ARCH=transformer NUM_ENVS=24576 SEED=$((100 + G)) GAMMA=0.99 FINGER_RESET=1.0 \
            KEYPOINT=best_so_far HAND="multi:template:$GD/manifest.json" HAND_TAG=v3 RUN_TAG="kushal_g$G" \
            LOG_GROUP="$LOG_GROUP" EPOCHS="${EPOCHS_PER_GEN:-2604}" EXTRA_HYDRA="$ENV $NET $LEARN" \
            WANDB="${WANDB:-1}" WANDB_MODE=offline WANDB_PROJECT=gen_mechanics_me_grids WANDB_ENTITY=ryanboldi \
            WANDB_NAME="kushal_v3_g$G" WANDB_GROUP=kushal_v3 VIEWER_INTERVAL=1000000000 \
            ${CK_VARS[@]+"${CK_VARS[@]}"} \
            bash experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub > "$GD/train.log" 2>&1 || true
        grep -q "MAX EPOCHS" "$GD/train.log" || { echo "[kushal_v3] training did not finish; see $GD/train.log"; tail -20 "$GD/train.log"; exit 1; }
        TRAIN_RUN=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ | head -1)
        cp "$(ls -t "$TRAIN_RUN"*/nn/last_*_ep_*.pth | head -1)" "$GD/policy.pth"
        $P $C trained --run "$RUN" --train-run "$TRAIN_RUN" --checkpoint "$GD/policy.pth"
    fi
    $P $C next --run "$RUN"
done
echo "[kushal_v3] done $(date)"
