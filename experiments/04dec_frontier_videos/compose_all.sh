#!/bin/bash
# Compose every finished render into plot_figures/01_splash/pareto_frontier_insets/videos/ (and no_goal/).
#   GEN=25 [WHAT=clip|full|clip,full] experiments/04dec_frontier_videos/compose_all.sh
# Clips + grids need every corner's clip render; WHAT=full composes whichever whole-episode renders are done.
cd /share/portal/kk837/gen_mechanics; GEN=${GEN:-25}; H=experiments/04dec_frontier_videos; ZS=experiments/04dec_zero_shot_videos
V=plot_figures/01_splash/pareto_frontier_insets/videos; P=.venv_isaacsim/bin/python
for tree in "" nogoal; do
  PK=$H/picks_gen$GEN${tree:+_$tree}.json; OUT=$V${tree:+/no_goal}
  if [[ "${WHAT:-clip,full}" == *clip* ]]; then
    $P $ZS/compose.py --picks $PK --final --what clip --out $OUT --grid frontier_grid.mp4 \
        --hands $(python3 -c "import json; print(' '.join(p['hand'] for p in json.load(open('$PK'))))")
    python3 -c "import json; json.dump([p for p in json.load(open('$PK')) if p['shown']], open('$PK.insets', 'w'))"
    OLD=$OUT/picks_resolved.json; cp $OLD $OLD.bak
    $P $ZS/compose.py --picks $PK.insets --final --what clip --out $OUT --grid frontier_insets_grid.mp4 \
        --hands $(python3 -c "import json; print(' '.join(p['hand'] for p in json.load(open('$PK.insets'))))")
    mv $OLD.bak $OLD; rm -f $PK.insets
  fi
  if [[ "${WHAT:-clip,full}" == *full* ]]; then
    DONE=$(python3 -c "
import json, os
print(' '.join(p['hand'] for p in json.load(open('$PK')) if os.path.exists(p['frames'] + '/render_log.json')))")
    [ -n "$DONE" ] && $P $ZS/compose.py --picks $PK --final --what full --out $OUT --hands $DONE
  fi
done
