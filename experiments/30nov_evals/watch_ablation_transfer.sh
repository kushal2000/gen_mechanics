#!/bin/bash
# 2 Dec (the user: transfer for the v15 ablations): each new policy.pth of v15/evo_xsec_lp (learning progress) and
# v15/noniche_greedy (no MAP-Elites, greedy) from gen 4 -> the same one-scene zero-shot eval as watch_v16_transfer.sh
# (8 calibrated hands, 100 eps, sampled; Shadow _lockcmcfe, SHARPA _lockcmcaa). Both runs interleaved, oldest gen first.
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
H="wuji2_left_uniform_handonly_canoncmount allegro_left_uniform_handonly_canoncmount dex3_left_uniform_handonly_canoncmount tesollo_left_uniform_handonly_canoncmount xhand_left_uniform_handonly_canoncmount leap_left_uniform_handonly_canoncmount_abd30 shadow_left_uniform_handonly_canonmount_lockcmcfe sharpa_left_uniform_handonly_canonmount_lockcmcaa"
declare -A TAG=([evo_xsec_lp]=v15lp [noniche_greedy]=v15greedy)
while true; do
  for g in $(seq 4 19); do
    for r in evo_xsec_lp noniche_greedy; do
      p=debug_outputs/coevolve/v15/$r/gen_$(printf %04d $g)/policy.pth; [ -f $p ] || continue
      out=experiments/30nov_evals/results/multi_test_${TAG[$r]}_g$g.json; [ -f $out ] && continue
      sleep 60
      .venv_isaacsim/bin/python experiments/30nov_evals/zero_shot_multi.py --hands $H --policies v15/$r:$g --results $out \
        > experiments/30nov_evals/results/logs/multi_test_${TAG[$r]}_g$g.log 2>&1
    done
  done
  sleep 300
done
