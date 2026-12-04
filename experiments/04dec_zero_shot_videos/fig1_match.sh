#!/bin/bash
# Camera / table check before the full renders: one 1080p Blender still per hand from the PICKED episode (picks.json),
# 2 frames before its middle goal, then fig1_match.py lays them out with the current Fig. 1 tiles.
cd /share/portal/kk837/gen_mechanics; D=experiments/04dec_zero_shot_videos
for h in ${HANDS:-wuji allegro leap xhand tesollo dex3 shadow sharpa}; do
  N=$(python3 -c "import json;print(next(p['npz'] for p in json.load(open('$D/picks.json')) if p['hand']=='$h'))")
  F=$(.venv_isaacsim/bin/python -c "
import numpy as np; Z=np.load('$N'); g=Z['goal_steps']
s = int(g[(len(g)-1)//2]) - 4 if len(g) else int(np.argmax(Z['pen_pos'][:,2])); print(max(0, s // 2))")
  experiments/04dec_hand_renders/.venv_bpy/bin/python $D/replay_blender.py --npz $N --out $D/tests/match/$h --frames $F ${EXTRA:-} 2>&1 | grep -a "frames,\|Error\|Trace"
  cp $D/tests/match/$h/$(printf %05d $F).png $D/tests/match/${h}.png
done
