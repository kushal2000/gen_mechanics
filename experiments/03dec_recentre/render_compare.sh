# 3 Dec: Wuji vs re-centred SHARPA (mid) with v16 gen 18, rendered on this session's GPU (the user: "why not run
# something locally too"), after the local grammar-rule eval. -> debug_outputs/coevolve/v16/videos/gen18/<hand>/
set -u; cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES GENMECH_KEEP_VISUALS=1
O=debug_outputs/recentre_03dec; E=experiments/29nov_v14/render_episodes.py; RUN=debug_outputs/coevolve/v16/evo_shell_motor
until [ -f $O/results_gc_v16_evo_shell_motor_18.json ]; do sleep 20; done
.venv_isaacsim/bin/python -u $E --run $RUN --gen 18 --hand wuji2_left_uniform_handonly_canoncmount --label "Wuji (zero-shot, v16 gen 18)" --want 2 --max-episodes 10 > $O/render_wuji.log 2>&1; echo "wuji exit $?"
.venv_isaacsim/bin/python -u $E --run $RUN --gen 18 --hand $O/sharpa_mid.spec.json --label "SHARPA re-centred (zero-shot, v16 gen 18)" --want 2 --max-episodes 12 > $O/render_sharpa_mid.log 2>&1; echo "sharpa_mid exit $?"
.venv_isaacsim/bin/python -u $E --run $RUN --gen 18 --hand sharpa_left_uniform_handonly_canonmount_lockcmcaa --label "SHARPA as scored (zero-shot, v16 gen 18)" --want 1 --max-episodes 8 > $O/render_sharpa.log 2>&1; echo "sharpa exit $?"
