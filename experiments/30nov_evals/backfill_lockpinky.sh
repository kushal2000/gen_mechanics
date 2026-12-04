#!/bin/bash
# 2 Dec: re-score Shadow / SHARPA as their _lockpinky assets (the user: pinky CMC always locked and hidden) for every
# generation already in the one-scene results, then merge each policy's numbers into its multi_test_*.json file.
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES; P=.venv_isaacsim/bin/python
while pgrep -f results_5joint_lock > /dev/null; do sleep 60; done
POL=$($P - <<'PY'
import glob, json
labs = set()
for f in glob.glob('experiments/30nov_evals/results/multi_test_v1[456]*.json'):
    for h, v in json.load(open(f)).items():
        labs |= {l for l in v['policies'] if not l.endswith(':mean')}
print(' '.join(sorted(labs)))
PY
)
OUT=experiments/30nov_evals/results/results_lockpinky_backfill.json
$P experiments/30nov_evals/zero_shot_multi.py --hands shadow_left_uniform_handonly_canonmount_lockpinky sharpa_left_uniform_handonly_canonmount_lockpinky \
   --policies $POL --results $OUT > experiments/30nov_evals/results/logs/backfill_lockpinky.log 2>&1
$P - <<'PY'
import glob, json
B = json.load(open('experiments/30nov_evals/results/results_lockpinky_backfill.json'))
for f in glob.glob('experiments/30nov_evals/results/multi_test_v1[456]*.json'):
    d = json.load(open(f)); labs = {l for v in d.values() for l in v['policies']}; changed = False
    for h, v in B.items():
        for lab, m in v['policies'].items():
            if lab in labs:
                d.setdefault(h, {'policies': {}})['policies'][lab] = m; changed = True
    if changed:
        json.dump(d, open(f, 'w'), indent=1)
print('merged')
PY
