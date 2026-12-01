# Re-render of v14 gen 12's own designs (30 Nov 2026): the first pass (render_gen12.sh) filmed them before the fingertip-
# visual fix (isaacsimenvs/common/urdf_to_usd._visual_cylinders_to_capsules: tips drawn as the capsules PhysX simulates,
# not bare cylinders). Same designs and settings; then the compilations and the index are rebuilt.
set -u
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
E=experiments/29nov_v14/render_episodes.py; RUN=debug_outputs/coevolve/v14/k5_allf; G=12
L=experiments/30nov_evals/render_logs_g12
PY=.venv_isaacsim/bin/python
# the first pass's clips (bare-cylinder tips) move out of gen12/ so the compilation and index only see the fixed ones
V=debug_outputs/coevolve/v14/videos; OLD=$V/_superseded/gen12_cylinder_tips; mkdir -p $OLD
for d in $V/gen12/f[2-6]_*; do [ -d "$d" ] && mv "$d" "$OLD/" && echo "moved $(basename $d) -> $OLD"; done
for spec in "2 g0010r05_013725" "3 g0011r05_013610" "4 g0012r04_014510" "5 g0011r05_014666" "6 g0012r05_035892"; do set -- $spec
  $PY -u $E --run $RUN --gen $G --hand $RUN/hands/$2/$2.spec.json --label "Own design, $1 fingers (trained on)" \
    --want 2 --max-episodes 20 > $L/own_f$1_redo.log 2>&1; echo "own f$1 exit $?"
done
$PY experiments/29nov_v14/compile_gen.py --gen $G; echo "compile exit $?"
$PY experiments/29nov_v14/index_videos.py; echo "index exit $?"
