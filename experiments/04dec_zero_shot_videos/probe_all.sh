#!/bin/bash
# Probe stills (reset pose, 3 camera angles) of every hand, one after another on the local GPU.
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES GENMECH_KEEP_VISUALS=1
LOGD=${LOGD:-experiments/04dec_zero_shot_videos/logs}; mkdir -p $LOGD
for h in ${HANDS:-wuji2 allegro leap xhand tesollo dex3 shadow sharpa_mcpaa}; do
  .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/render_zs.py --run debug_outputs/coevolve/v15/evo_xsec --gen 23 \
    --hand debug_outputs/recentre_03dec/cal2/${h}_gkc2.spec.json --name ${h%%_*} --envs 2 --probe ${EXTRA:-} > $LOGD/probe_$h.log 2>&1
  echo "$h $? $(grep -a '^\[zs\] vendor' $LOGD/probe_$h.log)"
done
