# v15/evo_xsec gen 9 renders (1 Dec 2026): best trained design per finger count (gen-9 labels), then the 8 calibrated vendor
# hands zero-shot; coloured, sampled actions; one Isaac process at a time. -> debug_outputs/coevolve/v15/videos/gen09/
set -u
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
E=experiments/29nov_v14/render_episodes.py; RUN=debug_outputs/coevolve/v15/evo_xsec; G=9
L=experiments/30nov_evals/render_logs_v15_g9; mkdir -p $L
PY=.venv_isaacsim/bin/python
for spec in "2 g0009r04_000462" "3 g0008r04_048551" "4 g0009r05_069994" "5 g0009r05_060372" "6 g0009r05_026611"; do set -- $spec
  $PY -u $E --run $RUN --gen $G --hand $RUN/hands/$2/$2.spec.json --label "Own design, $1 fingers (trained on)" \
    --want 2 --max-episodes 20 > $L/own_f$1.log 2>&1; echo "own f$1 exit $?"
done
for h in "wuji2:Wuji:canoncmount" "leap:LEAP (abduction clipped to +-30 deg):canoncmount_abd30" "allegro:Allegro:canoncmount" "dex3:Dex3:canoncmount" \
         "tesollo:Tesollo:canoncmount" "xhand:XHand:canoncmount" "shadow:Shadow:canonmount" "sharpa:SHARPA:canonmount"; do
  IFS=: read k n s <<< "$h"
  $PY -u $E --run $RUN --gen $G --hand ${k}_left_uniform_handonly_$s --label "$n (vendor URDF, calibrated)" \
    --want 3 --max-episodes 20 > $L/$k.log 2>&1; echo "$k exit $?"
done
