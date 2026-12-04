#!/bin/bash
# One 1080p Blender still per hand (best recorded episode of GEN, frame 2 before its middle goal), then a 2x4 sheet.
cd /share/portal/kk837/gen_mechanics; D=experiments/04dec_zero_shot_videos; G=${GEN:-23}
for h in ${HANDS:-wuji allegro leap xhand tesollo dex3 shadow sharpa}; do
  N=$(python3 -c "import json;print(json.load(open('$D/replays/${h}_gen$G/summary.json'))['chosen'][0]['npz'])")
  F=$(.venv_isaacsim/bin/python -c "
import numpy as np; Z=np.load('$D/replays/${h}_gen$G/$N'); g=Z['goal_steps']; T=len(Z['t'])
s = int(g[(len(g)-1)//2]) - 4 if len(g) else int(np.argmax(Z['pen_pos'][:,2])); print(max(0, s // 2))")
  experiments/04dec_hand_renders/.venv_bpy/bin/python $D/replay_blender.py --npz $D/replays/${h}_gen$G/$N \
     --out $D/tests/stills_gen$G/$h --frames $F 2>&1 | grep "frames,"
  cp $D/tests/stills_gen$G/$h/$(printf %05d $F).png $D/tests/stills_gen$G/${h}.png
done
