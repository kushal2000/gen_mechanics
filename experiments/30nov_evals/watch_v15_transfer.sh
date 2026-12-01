#!/bin/bash
# Each new v15/evo_xsec policy.pth (gen >= 7) -> one-scene zero-shot eval on the 8 calibrated hands (100 eps, sampled).
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
H="wuji2_left_uniform_handonly_canoncmount allegro_left_uniform_handonly_canoncmount dex3_left_uniform_handonly_canoncmount tesollo_left_uniform_handonly_canoncmount xhand_left_uniform_handonly_canoncmount leap_left_uniform_handonly_canoncmount_abd30 shadow_left_uniform_handonly_canonmount sharpa_left_uniform_handonly_canonmount"
while true; do
  for p in debug_outputs/coevolve/v15/evo_xsec/gen_*/policy.pth; do
    g=$((10#$(basename $(dirname $p) | cut -c5-))); [ $g -lt 7 ] && continue
    out=experiments/30nov_evals/results/multi_test_v15_g$g.json; [ -f $out ] && continue
    sleep 60   # let the copy finish
    .venv_isaacsim/bin/python experiments/30nov_evals/zero_shot_multi.py --hands $H --policies v15/evo_xsec:$g --results $out \
      > experiments/30nov_evals/results/logs/multi_test_v15_g$g.log 2>&1
  done
  sleep 300
done
