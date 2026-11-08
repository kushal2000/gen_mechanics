#!/bin/bash
# Do tasks trade off across hands? One no-evolution iteration of the v3 seed population (16 designs per feasible v3
# cell, the stratified 4,096 trained) on four tasks at once, the v3 recipe otherwise (experiments/07nov_v3/coevolve_v3.sub),
# with per-episode records that carry the task (env.py, "task"), so conflict.py can read per-hand per-task labels.
#   TASKS (default pen_repose,pen_spin,pen_lift,pen_flip_air), EPOCHS (2604 = 1B steps), SMOKE=1: 128 hands, 768 envs,
#   40 epochs, records every 160 steps, into debug_outputs/me_grids/conflict_smoke.
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache"
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
SEEDS=debug_outputs/me_grids/seeds
TASKS="${TASKS:-pen_repose,pen_spin,pen_lift,pen_flip_air}"
if [[ ! -s "$SEEDS/train_manifest.json" ]]; then
    $P experiments/07nov_v3/make_seed_v3.py --cells "" --out "$SEEDS" --workers "${SLURM_CPUS_PER_TASK:-8}" 2>&1 | grep -v Gimbal
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    RUN=debug_outputs/me_grids/conflict_smoke; NUM_ENVS=768; EPOCHS=40; MINI=3072; SMOKE_ENV="env.log.design_interval_steps=160"
else
    RUN=debug_outputs/me_grids/conflict_ptn; NUM_ENVS=24576; EPOCHS="${EPOCHS:-2604}"; MINI=16384; SMOKE_ENV=""
fi
mkdir -p "$RUN"
$P - "$SEEDS/train_manifest.json" "$RUN/manifest.json" "${SMOKE:-0}" <<'MK'
import json, sys
m = json.load(open(sys.argv[1]))
if sys.argv[3] == "1":
    m["hands"] = m["hands"][:128]
json.dump(m, open(sys.argv[2], "w"))
print(f"[conflict] {len(m['hands'])} hands, grid {m['grid']}")
MK
$P -c "
import ast, json, re
src = open('isaacsimenvs/inhand_olympics/tasks/__init__.py').read()
TASK_NAMES = ast.literal_eval(re.search(r'^TASK_NAMES = (\(.*?\))', src, re.M).group(1))
names = '$TASKS'.split(',')
json.dump([n for n in TASK_NAMES if n in names], open('$RUN/tasks.json', 'w'))"   # the env's task_id order
OBS="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]"
STATE="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,closest_fingertip_dist,progress,successes,reward]"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=True env.log.design_stats=True env.reward.per_task_norm=True $SMOKE_ENV"
NET="agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] agent.params.network.compile_net=true agent.params.network.affine_norm=false agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true agent.params.network.masked_arm_dims=[3,4,5]"
LEARN="agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=$MINI agent.params.config.mini_epochs=2 agent.params.config.expl_reward_coef_scale=0.001"
LOG_GROUP="me_grids/$(basename "$RUN")"
rm -rf "debug_outputs/train_logs/$LOG_GROUP"
env TASKS="$TASKS" PEN_SHAPE=box ARCH=transformer NUM_ENVS=$NUM_ENVS SEED="${SEED:-100}" GAMMA=0.99 FINGER_RESET=1.0 \
    KEYPOINT=best_so_far HAND="multi:template:$RUN/manifest.json" HAND_TAG=v3seed RUN_TAG=conflict \
    LOG_GROUP="$LOG_GROUP" EPOCHS="$EPOCHS" EXTRA_HYDRA="$ENV $NET $LEARN" \
    WANDB="${WANDB:-1}" WANDB_MODE=offline WANDB_PROJECT=gen_mechanics_me_grids WANDB_ENTITY=ryanboldi \
    WANDB_NAME="conflict_$(basename "$RUN")" WANDB_GROUP=conflict VIEWER_INTERVAL=1000000000 \
    bash experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub > "$RUN/train.log" 2>&1 || true
grep -q "MAX EPOCHS" "$RUN/train.log" || { echo "[conflict] training did not finish"; tail -30 "$RUN/train.log"; exit 1; }
TRAIN_RUN=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ | head -1)
cp "$(ls -t "$TRAIN_RUN"*/nn/last_*_ep_*.pth | head -1)" "$RUN/policy.pth"
echo "$TRAIN_RUN" > "$RUN/train_run.txt"
ls "$TRAIN_RUN"design_stats | head -3
echo "[conflict] done $(date)"
