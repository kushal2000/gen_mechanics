#!/bin/bash
# compose_all.sh for ONE tree: TREE="" (goal ghost) or TREE=nogoal; WHAT=clip|full|clip,full. GEN as compose_all.sh.
cd /share/portal/kk837/gen_mechanics; GEN=${GEN:-25}; H=experiments/04dec_frontier_videos; ZS=experiments/04dec_zero_shot_videos
V=plot_figures/01_splash/pareto_frontier_insets/videos; P=.venv_isaacsim/bin/python; tree=${TREE:-}
PK=$H/picks_gen$GEN${tree:+_$tree}.json; OUT=$V${tree:+/no_goal}
ALL=$(python3 -c "import json; print(' '.join(p['hand'] for p in json.load(open('$PK'))))")
if [[ "${WHAT:-clip,full}" == *clip* ]]; then
  $P $ZS/compose.py --picks $PK --final --what clip --out $OUT --grid frontier_grid.mp4 --hands $ALL
  python3 -c "import json; json.dump([p for p in json.load(open('$PK')) if p['shown']], open('$PK.insets', 'w'))"
  cp $OUT/picks_resolved.json $OUT/picks_resolved.json.bak
  $P $ZS/compose.py --picks $PK.insets --final --what clip --out $OUT --grid frontier_insets_grid.mp4 \
      --hands $(python3 -c "import json; print(' '.join(p['hand'] for p in json.load(open('$PK.insets'))))")
  mv $OUT/picks_resolved.json.bak $OUT/picks_resolved.json; rm -f $PK.insets
fi
if [[ "${WHAT:-clip,full}" == *full* ]]; then
  DONE=$(python3 -c "
import json, os
print(' '.join(p['hand'] for p in json.load(open('$PK')) if os.path.exists(p['frames'] + '/render_log.json')))")
  [ -n "$DONE" ] && $P $ZS/compose.py --picks $PK --final --what full --out $OUT --hands $DONE
fi
