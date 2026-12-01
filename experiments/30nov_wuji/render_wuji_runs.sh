# Render the Wuji-only runs' final policies (1 Dec 2026, the user: "render the wuji finetune and scratch policies latest")
# on the calibrated Wuji, coloured, sampled actions, like the v14 generation videos. render_episodes.py loads a policy
# from <run>/gen_0000/policy.pth and its env config from state.json's train_runs["0"], so each mode gets a small run
# folder pointing at its training run and newest checkpoint. Waits for both training jobs to finish (final epoch).
set -u
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
PY=.venv_isaacsim/bin/python
MODES="${MODES:-finetune scratch}"
for m in $MODES; do while squeue -h -j $([ $m = finetune ] && echo 346697 || echo 346699) 2>/dev/null | grep -q .; do sleep 60; done; done
for m in $MODES; do
  TR=$(ls -d debug_outputs/train_logs/wuji_single/*wuji_${m}_*/ | head -1); TR=${TR%/}
  CK=$(ls $TR/*/nn/last_*_ep_*.pth | awk -F_ep_ '{split($2, a, "_"); print a[1], $0}' | sort -n | tail -1)
  EP=${CK%% *}; CK=${CK#* }
  R=debug_outputs/coevolve/wuji_single_$m/run; mkdir -p $R/gen_0000
  cp "$CK" $R/gen_0000/policy.pth
  $PY - "$R" "$TR" <<'EOF'
import json, sys
r, tr = sys.argv[1], sys.argv[2]
json.dump({"generation": 0, "trained": True, "train_runs": {"0": tr}}, open(f"{r}/state.json", "w"))
grid = json.load(open("debug_outputs/coevolve/v14/k5_allf/gen_0000/manifest.json"))["grid"]
json.dump({"generation": 0, "grid": grid, "hands": []}, open(f"{r}/gen_0000/manifest.json", "w"))
EOF
  if [ $m = finetune ]; then L="Wuji (calibrated): fine-tuned from v14 gen 10, epoch $EP"; else L="Wuji (calibrated): trained from scratch, epoch $EP"; fi
  $PY -u experiments/29nov_v14/render_episodes.py --run $R --gen 0 --hand wuji2_left_uniform_handonly_canoncmount \
    --label "$L" --want 3 --max-episodes 20 > debug_outputs/coevolve/wuji_single_$m/render.log 2>&1
  echo "$m (epoch $EP) exit $?"
done
