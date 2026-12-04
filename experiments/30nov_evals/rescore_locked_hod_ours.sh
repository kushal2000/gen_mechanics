#!/bin/bash
# 2 Dec: Shadow _lockcmcfe / SHARPA _lockcmcaa (the headline since the user's "fix the thumb + pinky locked") for every
# v15/evo_xsec and v15/noevo_xsec generation already scored; merged into each generation's multi_test_* file.
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES; P=.venv_isaacsim/bin/python
OUT=experiments/30nov_evals/results/locked_rescore_hod_ours.json
POL="$(for g in $(seq 4 16); do echo -n "v15/evo_xsec:$g "; done)v15/noevo_xsec:6 v15/noevo_xsec:9 v15/noevo_xsec:12 v15/noevo_xsec:14 v15/noevo_xsec:16 v15/noevo_xsec:18"
$P experiments/30nov_evals/zero_shot_multi.py --hands shadow_left_uniform_handonly_canonmount_lockcmcfe sharpa_left_uniform_handonly_canonmount_lockcmcaa \
   --policies $POL --results $OUT > experiments/30nov_evals/results/logs/locked_rescore_hod_ours.log 2>&1
$P - <<'PY'
import glob, json
B = json.load(open('experiments/30nov_evals/results/locked_rescore_hod_ours.json'))
for f in sorted(glob.glob('experiments/30nov_evals/results/multi_test_*.json')):
    d = json.load(open(f)); labs = {l for v in d.values() for l in v['policies']}; ch = False
    for h, v in B.items():
        for lab, m in v['policies'].items():
            if lab in labs:
                d.setdefault(h, {'policies': {}})['policies'][lab] = m; ch = True
    if ch:
        json.dump(d, open(f, 'w'), indent=1)
print('merged')
PY
$P experiments/30nov_evals/plot_transfer_hod_vs_ours.py locked
