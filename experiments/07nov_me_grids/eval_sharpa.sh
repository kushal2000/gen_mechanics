#!/bin/bash
# Score policies on SHARPA (left, uniform dynamics: debug_outputs/me_grids/sharpa/manifest.json, spec
# sharpa_left_uniform_handonly), each task alone, $ENVS envs (default 512), first episodes. A production hand outside
# the v3 grammar (5 fingers, 22 joints, vendor meshes). MANIFEST / OUTROOT override the hand set and output root
# (debug_outputs/me_grids/sharpa_canon/manifest.json: the corrected SHARPA, canon and canonclip, 24 Nov). One line of $LIST ("<rule> <gen>") per array task;
# out: debug_outputs/me_grids/eval_sharpa/<rule>_g<gen>/<task>.json. TASKS overrides the task list (a smoke test).
set -euo pipefail
export GM_ROOT=/data/pulkitag/users/ryanbb/worktrees/gen_mechanics/me_grids
cd "$GM_ROOT"
export PYTHONPATH="$GM_ROOT:$GM_ROOT/third_party/rl_games"
export OMNI_KIT_ACCEPT_EULA=YES HOME="/tmp/ryanbb_home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
export OMNI_KIT_CACHE_PATH="$HOME/ov_cache" WARP_CACHE_PATH="$HOME/warp_cache" XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$OMNI_KIT_CACHE_PATH"
trap 'rm -rf "$HOME"' EXIT
P=.venv_isaacsim/bin/python
read -r RULE G <<< "$(sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p" "$LIST")"
RUN=debug_outputs/me_grids/campaign_ptn/$RULE
GD=$RUN/$(printf gen_%04d "$G")
TRAIN_RUN=$($P -c "import json; print(json.load(open('$RUN/state.json'))['train_runs']['$G'])")
OUT=${OUTROOT:-debug_outputs/me_grids/eval_sharpa}/${RULE}_g$G
mkdir -p "$OUT"
for task in ${TASKS:-$($P -c "import json; print(' '.join(json.load(open('$RUN/tasks.json'))))")}; do
    [[ -s "$OUT/$task.json" ]] && continue
    $P coevolution/eval/eval_hands.py --manifest "${MANIFEST:-debug_outputs/me_grids/sharpa/manifest.json}" \
        --checkpoint "$GD/policy.pth" --train-run "$TRAIN_RUN" --out "$OUT/$task.json" --envs-per-hand "${ENVS:-512}" \
        --task "$task" > "$OUT/$task.log" 2>&1 || true
    [[ -s "$OUT/$task.json" ]] || { echo "[sharpa] $RULE g$G $task wrote nothing"; tail -20 "$OUT/$task.log"; exit 1; }
    grep "eval_hands\] first" "$OUT/$task.log"
done
echo "[sharpa] $RULE g$G done"
