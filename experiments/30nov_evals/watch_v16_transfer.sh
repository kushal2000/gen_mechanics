#!/bin/bash
# Each new v16/evo_shell_motor policy.pth (gen >= 4) -> one-scene zero-shot eval on the 8 calibrated hands (100 eps, sampled).
# 2 Dec (the user: "pinky cmc should always be locked and hid from the policy. no value at all"): Shadow and SHARPA are
# evaluated as their _lockpinky assets (pinky CMC fixed at 0 and dropped from the spec). Later 2 Dec (the user: "fix the
# thumb + pinky locked"): Shadow = _lockcmcfe (pinky CMC + thumb THJ5), SHARPA = _lockcmcaa (pinky CMC + thumb CMC abduction).
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
H="wuji2_left_uniform_handonly_canoncmount allegro_left_uniform_handonly_canoncmount dex3_left_uniform_handonly_canoncmount tesollo_left_uniform_handonly_canoncmount xhand_left_uniform_handonly_canoncmount leap_left_uniform_handonly_canoncmount_abd30 shadow_left_uniform_handonly_canonmount_lockcmcfe sharpa_left_uniform_handonly_canonmount_lockcmcaa"
while true; do
  for p in debug_outputs/coevolve/v16/evo_shell_motor/gen_*/policy.pth; do
    g=$((10#$(basename $(dirname $p) | cut -c5-))); [ $g -lt 4 ] && continue
    out=experiments/30nov_evals/results/multi_test_v16_g$g.json; [ -f $out ] && continue
    sleep 60   # let the copy finish
    .venv_isaacsim/bin/python experiments/30nov_evals/zero_shot_multi.py --hands $H --policies v16/evo_shell_motor:$g --results $out \
      > experiments/30nov_evals/results/logs/multi_test_v16_g$g.log 2>&1
  done
  sleep 300
done
