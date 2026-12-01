#!/bin/bash
# One co-evolution arm (RULE: mean, mtme, mome or lexicase; ARM names its run dir, default RULE; CAP: at most this many of
# a cell's members replaced per search round; LABEL: return (default) or progress), iterations in a loop until MAX_GEN or the job's time runs out;
# restartable (a requeued job retrains its current iteration). The first arm to start builds the shared gen 0 from
# conflict.sh's run (debug_outputs/me_grids/conflict); every arm forks it. Training as conflict.sh: four tasks, 1B steps
# an iteration (EPOCHS 2604), 24,576 envs, the v3 recipe.
# TRAIN_SUB: the training script (default olympics_sapg_mlp.sub; experiments/29nov_all_fingers/olympics_allfingers.sub for
# the all-fingers gate, whose ALLF_* settings pass through the environment).
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"   # some nodes default to an unwritable /data/pulkitag/misc
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
C=experiments/07nov_me_grids/coevolve_mo.py
CAMP=debug_outputs/me_grids/campaign_ptn
CONF=debug_outputs/me_grids/conflict_ptn
ARM="${ARM:-$RULE}"
RUN=$CAMP/$ARM
MAX_GEN="${MAX_GEN:-12}"
mkdir -p "$CAMP"
(
    flock 9
    if [[ ! -s "$CAMP/gen0/state.json" ]]; then
        $P $C gen0 --run "$CAMP/gen0" --tasks "$CONF/tasks.json" --train-run "$(cat $CONF/train_run.txt)" \
            --checkpoint "$GM_ROOT/$CONF/policy.pth"
    fi
) 9> "$CAMP/.gen0.lock"
[[ -s "$RUN/state.json" ]] || $P $C fork --run "$RUN" --from "$CAMP/gen0" --rule "$RULE" --k "${K:-5}" --seed "${SEED_IDX:-0}" \
    ${CAP:+--cap "$CAP"} --label "${LABEL:-return}" ${TRAIN_LABEL:+--train-label "$TRAIN_LABEL"}
TASKS=$($P -c "import json; print(','.join(json.load(open('$RUN/tasks.json'))))")

OBS="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]"
STATE="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,closest_fingertip_dist,progress,successes,reward]"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=True env.log.design_stats=True env.reward.per_task_norm=True"
NET="agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] agent.params.network.compile_net=true agent.params.network.affine_norm=false agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true agent.params.network.masked_arm_dims=[3,4,5]"
LEARN="agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=16384 agent.params.config.mini_epochs=2 agent.params.config.expl_reward_coef_scale=0.001"

while :; do
    read -r G TRAINED CKPT < <($P -c "import json; s = json.load(open('$RUN/state.json')); print(s['generation'], int(s['trained']), s['checkpoint'] or '-')")
    (( G >= MAX_GEN )) && { echo "[arm] $ARM reached MAX_GEN $MAX_GEN"; break; }
    GD=$RUN/$(printf gen_%04d "$G")
    if [[ "$TRAINED" == 0 ]]; then
        echo "[arm] $ARM gen $G training on $(hostname) from $CKPT, $(date)"
        LOG_GROUP="me_grids/campaign_ptn/$ARM/$(basename "$GD")"
        OLD=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ 2>/dev/null | head -1 || true)
        OLD_CK=$( [[ -n "$OLD" ]] && ls "$OLD"*/nn/last_*_ep_2500_*.pth 2>/dev/null | head -1 || true)
        if [[ -n "$OLD_CK" ]] && (( $(ls "$OLD"design_stats/step_*.npz 2>/dev/null | wc -l) >= 26 )); then
            echo "[arm] gen $G: finishing from the interrupted run's epoch-2500 checkpoint, $(date)"   # a late preemption
            cp "$OLD_CK" "$GD/policy.pth"
            echo "finished from $OLD_CK after an interruption, $(date)" > "$GD/RECOVERED.txt"
            $P $C trained --run "$RUN" --train-run "$OLD" --checkpoint "$GM_ROOT/$GD/policy.pth"
            continue
        fi
        rm -rf "debug_outputs/train_logs/$LOG_GROUP"
        env TASKS="$TASKS" PEN_SHAPE=box ARCH=transformer NUM_ENVS=24576 SEED=$((100 + G)) GAMMA=0.99 FINGER_RESET=1.0 \
            KEYPOINT=best_so_far HAND="multi:template:$GD/manifest.json" HAND_TAG=v3 RUN_TAG="${ARM}_g$G" \
            LOG_GROUP="$LOG_GROUP" EPOCHS="${EPOCHS_PER_GEN:-2604}" EXTRA_HYDRA="$ENV $NET $LEARN" \
            WANDB="${WANDB:-1}" WANDB_MODE=offline WANDB_PROJECT=gen_mechanics_me_grids WANDB_ENTITY=ryanboldi \
            WANDB_NAME="${ARM}_g$G" WANDB_GROUP="campaign_$ARM" VIEWER_INTERVAL=1000000000 \
            CHECKPOINT="$CKPT" CHECKPOINT_MODE=weights \
            bash "${TRAIN_SUB:-experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub}" > "$GD/train.log" 2>&1 || true
        grep -q "MAX EPOCHS" "$GD/train.log" || { echo "[arm] training did not finish; see $GD/train.log"; tail -20 "$GD/train.log"; exit 1; }
        TRAIN_RUN=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ | head -1)
        cp "$(ls -t "$TRAIN_RUN"*/nn/last_*_ep_*.pth | head -1)" "$GD/policy.pth"
        $P $C trained --run "$RUN" --train-run "$TRAIN_RUN" --checkpoint "$GM_ROOT/$GD/policy.pth"
    fi
    $P $C next --run "$RUN"
done
echo "[arm] $ARM done $(date)"
