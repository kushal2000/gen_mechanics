#!/bin/bash
# One blog-video recording per array task: entry $SLURM_ARRAY_TASK_ID of debug_outputs/me_grids/videos_blog/plan.json
# (video_plan.py), its task, STEPS sim steps (default 900 = 15 s). Out: debug_outputs/me_grids/videos_blog/rollouts/.
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
PLAN=debug_outputs/me_grids/videos_blog/plan.json
K=${SLURM_ARRAY_TASK_ID:-0}
TASK=$($P -c "import json; print(json.load(open('$PLAN'))[$K]['task'])")
$P experiments/07nov_me_grids/record_rollouts.py --plan "$PLAN" --out debug_outputs/me_grids/videos_blog/rollouts \
    --entry "$K" --task "$TASK" --steps "${STEPS:-900}"
