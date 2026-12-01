# Multi-goal-phase policies on calibrated vendor hands (do they chain goals on a real hand?): v12 gen 16 (own 4.9) and
# v13 gen 20 (own 2.3) on Wuji and Allegro, coloured, sampled actions.
E=experiments/29nov_v14/render_episodes.py
for spec in "v12/k5_allf 16"; do set -- $spec
  for h in "wuji2:Wuji" "allegro:Allegro"; do k=${h%%:*}; n=${h#*:}
    .venv_isaacsim/bin/python -u $E --run debug_outputs/coevolve/$1 --gen $2 --hand ${k}_left_uniform_handonly_canoncmount \
      --label "$n (vendor URDF, calibrated)" --want 3 --max-episodes 20
  done
done
