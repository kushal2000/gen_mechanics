# Each campaign's latest-mature policy on all 8 calibrated vendor hands, 100 episodes, sampled; one evaluator call per
# campaign (the scene comes from the first policy's config; v13 needs its memory env). Results include where each
# episode fails: nearest fingertip, pen lift, closest approach to the goal.
H="wuji2_left_uniform_handonly_canoncmount leap_left_uniform_handonly_canoncmount allegro_left_uniform_handonly_canoncmount dex3_left_uniform_handonly_canoncmount tesollo_left_uniform_handonly_canoncmount xhand_left_uniform_handonly_canoncmount shadow_left_uniform_handonly_canonmount sharpa_left_uniform_handonly_canonmount"
Z=experiments/14nov_analyze_v4/zero_shot_commercial.py; O=experiments/30nov_evals/results
.venv_isaacsim/bin/python -u $Z --hands $H --policies v14/k5_allf:10 --envs 100 --results $O/cal_v14_g10.json
.venv_isaacsim/bin/python -u $Z --hands $H --policies v12/k5_allf:16 v12/k5_allf:13 --envs 100 --results $O/cal_v12_g16_g13.json
# 5-joint fingers locked to 4 (SHARPA, Shadow): calibrated as is vs locked variants (experiments/30nov_sharpa/make_locked.py)
L=""; for h in sharpa shadow; do L="$L ${h}_left_uniform_handonly_canonmount"; for t in lockcmcfe lockcmcaa lockmcpaa lockpinky; do L="$L ${h}_left_uniform_handonly_canonmount_$t"; done; done
.venv_isaacsim/bin/python -u $Z --hands $L --policies v14/k5_allf:10 --envs 100 --results $O/locked_v14_g10.json
.venv_isaacsim/bin/python -u $Z --hands $L --policies v12/k5_allf:16 --envs 100 --results $O/locked_v12_g16.json
