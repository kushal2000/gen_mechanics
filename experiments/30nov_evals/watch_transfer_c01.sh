#!/bin/bash
# 3 Dec: replaces watch_v16_transfer.sh + watch_ablation_transfer.sh (which evaluated on this session's GPU, on
# portal-compute-03): each new policy.pth of v16/evo_shell_motor (gen >= 4), v15/evo_xsec_lp and v15/noniche_greedy
# (gen >= 4) -> one eval_c01.sub job on portal-compute-01 (same eval: 8 calibrated hands, 100 eps, sampled; Shadow
# _lockcmcfe, SHARPA _lockcmcaa). A .submitted marker stops double submission.
cd /share/portal/kk837/gen_mechanics
H="wuji2_left_uniform_handonly_canoncmount allegro_left_uniform_handonly_canoncmount dex3_left_uniform_handonly_canoncmount tesollo_left_uniform_handonly_canoncmount xhand_left_uniform_handonly_canoncmount leap_left_uniform_handonly_canoncmount_abd30 shadow_left_uniform_handonly_canonmount_lockcmcfe sharpa_left_uniform_handonly_canonmount_lockcmcaa"
declare -A TAG=([v16/evo_shell_motor]=v16 [v15/evo_xsec_lp]=v15lp [v15/noniche_greedy]=v15greedy)
while true; do
  for run in v16/evo_shell_motor v15/evo_xsec_lp v15/noniche_greedy; do
    for p in debug_outputs/coevolve/$run/gen_*/policy.pth; do
      [ -f "$p" ] || continue
      g=$((10#$(basename $(dirname $p) | cut -c5-))); [ $g -lt 4 ] && continue
      t=${TAG[$run]}; out=experiments/30nov_evals/results/multi_test_${t}_g$g.json
      [ -f $out ] && continue; [ -f $out.submitted ] && continue
      sleep 60
      sbatch --job-name=EVAL_${t}_g$g --export=ALL,HANDS="$H",POLICIES="$run:$g",RESULTS=$out,LOG=experiments/30nov_evals/results/logs/multi_test_${t}_g$g.log \
        experiments/30nov_evals/eval_c01.sub && touch $out.submitted
    done
  done
  sleep 300
done
