#!/bin/bash
# As each hand's gen-23 deterministic recording lands: camera candidates; then the sheet and the colour checks.
cd /share/portal/kk837/gen_mechanics; D=experiments/04dec_zero_shot_videos
for h in allegro leap xhand tesollo dex3 shadow sharpa; do
  until [ -f $D/replays/${h}_gen23/summary.json ]; do sleep 10; done
  HANDS=$h $D/contact_sheet.sh
done
.venv_isaacsim/bin/python $D/sheet.py
experiments/04dec_hand_renders/.venv_bpy/bin/python $D/colour_check.py 2>&1 | grep -a -- "->\|Error"
