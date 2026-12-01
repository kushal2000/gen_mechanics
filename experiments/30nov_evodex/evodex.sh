#!/bin/bash
# EvoDex-style baseline (evodex.py): every generation trains each design's own controller alone on its hand (ENVS envs,
# EPOCHS epochs, PAR training processes at once on this job's GPU), then evodex.py next selects and mutates. Loops to
# MAX_GEN; restartable (members with a policy.pth are skipped). Same networks, observations and env as arm.sh.
#   RUN=debug_outputs/me_grids/evodex/evodex bash experiments/30nov_evodex/evodex.sh
#   Several jobs with the same RUN share each generation (claim files; stale after 15 min without log writes).
#   pilot: EPOCHS=100 MAX_GEN=1 PILOT=1 RUN=debug_outputs/me_grids/evodex/pilot bash experiments/30nov_evodex/evodex.sh
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
E=experiments/30nov_evodex/evodex.py
RUN="${RUN:-debug_outputs/me_grids/evodex/evodex}"
MAX_GEN="${MAX_GEN:-12}" ENVS="${ENVS:-1008}" EPOCHS="${EPOCHS:-2604}" PAR="${PAR:-6}"
[[ -s "$RUN/state.json" ]] || $P $E init --run "$RUN" --pop "${POP:-24}" --keep "${KEEP:-12}"
TASKS=$($P -c "import json; print(','.join(json.load(open('$RUN/config.json'))['tasks']))")

OBS="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot]"
STATE="[joint_pos,joint_vel,prev_joint_pos,prev_joint_vel,prev_action_targets,joint_origin,joint_axis,joint_link_vec,joint_lower,joint_upper,joint_enabled,keypoints_rel_ee,keypoints_rel_goal,object_vel,palm_extents,task_onehot,object_keypoints_rel_joint,palm_keypoints,ee_pos,ee_rot,ee_vel,object_rot,fingertip_pos_rel_palm,closest_keypoint_max_dist,closest_fingertip_dist,progress,successes,reward]"
ENV="env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform env.action.wrist_max_speed_ang=0.0 env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True env.obs.obs_list=$OBS env.obs.state_list=$STATE env.log.group_stats=True env.log.design_stats=True env.reward.per_task_norm=True"
NET="agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] agent.params.network.compile_net=true agent.params.network.affine_norm=false agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true agent.params.network.masked_arm_dims=[3,4,5]"
LEARN="agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=$((ENVS * 16 / 4)) agent.params.config.mini_epochs=2 agent.params.config.expl_reward_coef_scale=0.001"

train_one() {   # $1 generation dir, $2 member id, $3 init checkpoint or "-", $4 generation
    local D="$1/d_$2" LG="me_grids/evodex/$(basename "$RUN")/$(basename "$1")/$2"
    [[ -s "$D/policy.pth" ]] && return 0
    rm -rf "debug_outputs/train_logs/$LG"
    local CK=(); [[ "$3" != - ]] && CK=(CHECKPOINT="$3" CHECKPOINT_MODE=weights)
    env "${CK[@]}" TASKS="$TASKS" PEN_SHAPE=box ARCH=transformer NUM_ENVS="$ENVS" SEED=$((100 + $4)) GAMMA=0.99 FINGER_RESET=1.0 \
        KEYPOINT=best_so_far HAND="multi:template:$D/manifest.json" HAND_TAG=v3 RUN_TAG="evodex_g$4_$2" \
        LOG_GROUP="$LG" EPOCHS="$EPOCHS" EXTRA_HYDRA="$ENV $NET $LEARN" WANDB=0 VIEWER_INTERVAL=1000000000 \
        bash experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub > "$D/train.log" 2>&1 || true
    grep -q "MAX EPOCHS" "$D/train.log" || { echo "[evodex] $2 did not finish; see $D/train.log"; tail -5 "$D/train.log"; return 1; }
    local TR; TR=$(ls -d "debug_outputs/train_logs/$LG"/*/ | head -1)
    cp "$(ls -t "$TR"*/nn/last_*_ep_*.pth | head -1)" "$D/policy.pth"
    echo "$TR" > "$D/train_run.txt"
}

ME="${SLURM_JOB_ID:-local$$}"
claim() {   # $1 member dir: take it if unclaimed, already ours (requeue), or stale (no claim/log write for 15 min)
    local L="$1/.claim" O
    mkdir -p "$1"
    if mkdir "$L" 2>/dev/null; then echo "$ME" > "$L/owner"; return 0; fi
    O=$(cat "$L/owner" 2>/dev/null || true)
    [[ "$O" == "$ME" ]] && { touch "$L/owner"; return 0; }
    local NEWEST; NEWEST=$(stat -c %Y "$L/owner" "$1/train.log" 2>/dev/null | sort -n | tail -1)
    if [[ -n "$NEWEST" ]] && (( $(date +%s) - NEWEST > 900 )); then
        echo "[evodex] $ME takes stale claim on $(basename "$1") from ${O:-?}"; echo "$ME" > "$L/owner"; return 0; fi
    return 1
}

while :; do
    G=$($P -c "import json; print(json.load(open('$RUN/state.json'))['generation'])")
    (( G >= MAX_GEN )) && { echo "[evodex] reached MAX_GEN $MAX_GEN"; break; }
    GD=$RUN/$(printf gen_%04d "$G")
    echo "[evodex] gen $G: training on $(hostname) as $ME, $PAR at a time, $(date)"
    T0=$SECONDS
    mapfile -t MEM < <($P -c "import json; [print(m['id'], m['init'] or '-') for m in json.load(open('$GD/pop.json'))]")
    fail=0
    while :; do                        # several jobs can share a generation; each trains the members it claims
        for line in "${MEM[@]}"; do
            read -r ID INIT <<< "$line"
            [[ -s "$GD/d_$ID/policy.pth" ]] && continue
            while (( $(jobs -rp | wc -l) >= PAR )); do wait -n || fail=1; done
            [[ -s "$GD/d_$ID/policy.pth" ]] && continue
            claim "$GD/d_$ID" || continue
            train_one "$GD" "$ID" "$INIT" "$G" &
            sleep 20                  # stagger Kit boots
        done
        while (( $(jobs -rp | wc -l) > 0 )); do wait -n || fail=1; done
        (( fail )) && { echo "[evodex] a member failed; stopping"; exit 1; }
        DONE=$(ls "$GD"/d_*/policy.pth 2>/dev/null | wc -l)
        (( DONE >= ${#MEM[@]} )) && break
        sleep 60                      # others still training; recheck for stale claims
    done
    echo "[evodex] gen $G trained ($ME: $(( (SECONDS - T0) / 60 )) min), $(date)"
    [[ -n "${PILOT:-}" ]] && break
    NL="$RUN/.next_$G"
    if mkdir "$NL" 2>/dev/null || [[ "$(cat "$NL/owner" 2>/dev/null)" == "$ME" ]]; then
        echo "$ME" > "$NL/owner"; $P $E next --run "$RUN"
    else
        until (( $($P -c "import json; print(json.load(open('$RUN/state.json'))['generation'])") > G )); do sleep 30; done
    fi
done
echo "[evodex] done $(date)"
