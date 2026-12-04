#!/bin/bash
# Camera candidates: one still per hand x angle (best deterministic episode of GEN, 2 frames before its middle goal),
# then a contact sheet in plot_figures/01_splash/zero_shot/videos/colour_check/.
cd /share/portal/kk837/gen_mechanics; D=experiments/04dec_zero_shot_videos; G=${GEN:-23}
ANGLES=${ANGLES:-"A:front_thumb:20 B:front_pinky:20 C:front_thumb:12"}
for h in ${HANDS:-wuji allegro leap xhand tesollo dex3 shadow sharpa}; do
  [ -f $D/replays/${h}_gen$G/summary.json ] || continue
  N=$(python3 -c "import json;print(json.load(open('$D/replays/${h}_gen$G/summary.json'))['chosen'][0]['npz'])")
  F=$(.venv_isaacsim/bin/python -c "
import numpy as np; Z=np.load('$D/replays/${h}_gen$G/$N'); g=Z['goal_steps']
s = int(g[(len(g)-1)//2]) - 4 if len(g) else int(np.argmax(Z['pen_pos'][:,2])); print(max(0, s // 2))")
  for an in $ANGLES; do IFS=: read A V E <<< "$an"
    experiments/04dec_hand_renders/.venv_bpy/bin/python $D/replay_blender.py --npz $D/replays/${h}_gen$G/$N \
       --out $D/tests/cams_gen$G/${h}_$A --frames $F --view $V --elev $E --res 1280,720 2>&1 | grep -a "frames,\|Error"
    cp $D/tests/cams_gen$G/${h}_$A/$(printf %05d $F).png $D/tests/cams_gen$G/${h}_$A.png
  done
done
