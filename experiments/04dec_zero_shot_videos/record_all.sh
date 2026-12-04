#!/bin/bash
# Record every hand x generation (physics only, local GPU, one at a time). Dex3: 256 episodes, ranked by lift.
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
L=experiments/04dec_zero_shot_videos/logs
for G in ${GENS:-23 25}; do
for hn in ${HANDS:-wuji:wuji2_gkc2 allegro:allegro_gkc2 leap:leap_gkc2 xhand:xhand_gkc2 tesollo:tesollo_gkc2 dex3:dex3_gkc2 shadow:shadow_gkc2 sharpa:sharpa_mcpaa_gkc2}; do
  n=${hn%%:*}; s=${hn##*:}
  [ -f experiments/04dec_zero_shot_videos/replays/${n}_gen${G}/summary.json ] && continue
  X=""; [ $n = dex3 ] && X="--episodes 256 --rank lift --max-steps 20000"
  .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/record_zs.py --gen $G \
     --hand debug_outputs/recentre_03dec/cal2/$s.spec.json --name $n --deterministic $X > $L/rec_${n}_gen${G}.log 2>&1
  echo "$n gen $G: $(grep -a 'goals/ep' $L/rec_${n}_gen${G}.log | cut -c1-120)"
done; done
