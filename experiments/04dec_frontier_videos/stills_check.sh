#!/bin/bash
# Check stills before the full renders: per picked corner, one 1080p Blender frame with the final camera (world-frame
# Fig. 1 direction, distance fitted to the clip window), 2 frames before the clip's middle goal.
#   GEN=25 IDS="..." experiments/04dec_frontier_videos/stills_check.sh
cd /share/portal/kk837/gen_mechanics; ZS=experiments/04dec_zero_shot_videos; GEN=${GEN:-25}
.venv_isaacsim/bin/python -c "
import json, numpy as np
for p in json.load(open('experiments/04dec_frontier_videos/picks_gen$GEN.json')):
    Z = np.load(p['npz']); g = Z['goal_steps']; s0 = round((p['clip_start_s'] + 1 / 60) * 30)
    ev = [k // 2 - s0 for k in g if p['clip_start_s'] <= k / 60 < p['clip_end_s']]
    print(p['hand'], p['npz'], p['clip_start_s'], p['clip_end_s'], max(0, ev[(len(ev) - 1) // 2] - 2) if ev else 0)
" | while read id npz s e f; do
  [ -n "${IDS:-}" ] && [[ " $IDS " != *" $id "* ]] && continue
  experiments/04dec_hand_renders/.venv_bpy/bin/python $ZS/replay_blender.py --npz $npz --out $ZS/tests/${OUTD:-frontier_stills}/$id \
      --start $s --end $e --frames $f ${EXTRA:-} ${LOOK:+--look "$LOOK"} 2>&1 | grep -a "frames,\|Error\|Trace"
  cp $ZS/tests/${OUTD:-frontier_stills}/$id/$(printf %05d $f).png $ZS/tests/${OUTD:-frontier_stills}/${id}.png
done
