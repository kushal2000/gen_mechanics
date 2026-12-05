#!/bin/bash
# Record the frontier corners of a generation (corners.py) with that generation's policy, in the run's TRAINING env
# (all-fingers gate on, ALLF_* from config.json; 20 mm grammar links = the visual URDF, no cross-section copies),
# deterministic actions, 128 parallel envs, each env's FIRST episode only (an unbiased 128-episode sample).
#   GEN=25 [IDS="g0025r05_042580 ..."] experiments/04dec_frontier_videos/record_frontier.sh
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
GEN=${GEN:-25}; OUT=experiments/04dec_zero_shot_videos/replays_frontier; mkdir -p experiments/04dec_frontier_videos/logs
python3 experiments/04dec_frontier_videos/corners.py --gen $GEN | while read id m f lab shown spec; do
  [ -n "${IDS:-}" ] && [[ " $IDS " != *" $id "* ]] && continue
  [ -f $OUT/${id}_gen$GEN/summary.json ] && { echo "skip $id"; continue; }
  .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/record_zs.py --gen $GEN --hand $spec --name $id \
      --env allfingers --first-only --envs ${ENVS:-128} --max-steps ${MAX_STEPS:-9000} --keep 3 --deterministic \
      --out-root $OUT > experiments/04dec_frontier_videos/logs/rec_${id}_gen$GEN.log 2>&1
  echo "$id ($f fingers, $m motors, label $lab): $(grep -a '\[rec\].*goals/ep' experiments/04dec_frontier_videos/logs/rec_${id}_gen$GEN.log | cut -c1-120)"
done
