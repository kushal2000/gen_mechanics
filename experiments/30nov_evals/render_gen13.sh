# Gen-13 renders of v14/k5_allf, mirroring gen 10 (30 Nov 2026): best trained design per finger count 2-6 (labels.json
# value[0] over gen_0013/manifest.json), the 8 calibrated vendor hands, the Wuji v10 replica; coloured, sampled actions;
# ONE Isaac process at a time (shared local GPU). Then compile_gen.py + index_videos.py.
set -u
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
E=experiments/29nov_v14/render_episodes.py; RUN=debug_outputs/coevolve/v14/k5_allf; G=13
L=experiments/30nov_evals/render_logs_g13
PY=.venv_isaacsim/bin/python
for spec in "2 g0011r05_008854" "3 g0012r05_047552" "4 g0010r05_022461" "5 g0012r05_041318" "6 g0012r05_026233"; do set -- $spec
  $PY -u $E --run $RUN --gen $G --hand $RUN/hands/$2/$2.spec.json --label "Own design, $1 fingers (trained on)" \
    --want 2 --max-episodes 20 > $L/own_f$1.log 2>&1; echo "own f$1 exit $?"
done
for h in "wuji2:Wuji:canoncmount" "leap:LEAP (abduction clipped to +-30 deg):canoncmount_abd30" "allegro:Allegro:canoncmount" "dex3:Dex3:canoncmount" \
         "tesollo:Tesollo:canoncmount" "xhand:XHand:canoncmount" "shadow:Shadow:canonmount" "sharpa:SHARPA:canonmount"; do
  IFS=: read k n s <<< "$h"
  $PY -u $E --run $RUN --gen $G --hand ${k}_left_uniform_handonly_$s --label "$n (vendor URDF, calibrated)" \
    --want 3 --max-episodes 20 > $L/$k.log 2>&1; echo "$k exit $?"
done
$PY -u $E --run $RUN --gen $G --hand debug_outputs/coevolve/v14/commercial_snapped/wuji2_v10/wuji2_v10.spec.json \
  --label "Wuji replica (grammar v10)" --want 3 --max-episodes 20 > $L/wujirep.log 2>&1; echo "wujirep exit $?"
$PY experiments/29nov_v14/compile_gen.py --gen $G; echo "compile exit $?"
$PY experiments/29nov_v14/index_videos.py; echo "index exit $?"
