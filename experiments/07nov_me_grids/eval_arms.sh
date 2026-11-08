#!/bin/bash
# Score policies on the held-out v3 hands (debug_outputs/me_grids/heldout: one fresh hand per cell, none in the seed
# population), each task alone, 8 envs per hand, first episodes. One line of $LIST ("<rule> <gen>") per array task;
# out: debug_outputs/me_grids/eval/<rule>_g<gen>/<task>.json.
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"   # some nodes default to an unwritable /data/pulkitag/misc
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
read -r RULE G <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")"
RUN=debug_outputs/me_grids/campaign_ptn/$RULE
GD=$RUN/$(printf gen_%04d "$G")
TRAIN_RUN=$($P -c "import json; print(json.load(open('$RUN/state.json'))['train_runs']['$G'])")
OUT=debug_outputs/me_grids/eval/${RULE}_g$G
mkdir -p "$OUT"
for task in $($P -c "import json; print(' '.join(json.load(open('$RUN/tasks.json'))))"); do
    [[ -s "$OUT/$task.json" ]] && continue
    $P coevolution/eval/eval_hands.py --manifest debug_outputs/me_grids/heldout/train_manifest.json \
        --checkpoint "$GD/policy.pth" --train-run "$TRAIN_RUN" --out "$OUT/$task.json" --envs-per-hand 8 \
        --task "$task" > "$OUT/$task.log" 2>&1 || true
    [[ -s "$OUT/$task.json" ]] || { echo "[eval] $RULE g$G $task wrote nothing"; tail -20 "$OUT/$task.log"; exit 1; }
    grep "eval_hands\] first" "$OUT/$task.log"
done
echo "[eval] $RULE g$G done"
