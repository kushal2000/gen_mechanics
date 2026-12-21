#!/bin/bash
# Zero-shot sweep (17 Dec 2026): v16 gen 49 on pen_insert, the 30 designs x 64 envs, sampled actions, default PhysX;
# clearance per side x goal-A (pre-insert) tolerance. Sequential, one GPU. -> debug_outputs/17dec_pen_insertion/zero_shot/sweep/
#   bash experiments/17dec_pen_insertion/run_sweep.sh
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
L=debug_outputs/17dec_pen_insertion/logs/sweep; mkdir -p "$L"
for tol in 30 10 5; do
  for c in 0.5 1 2 3 5 10; do
    tag="c${c}_t${tol}"
    [ -f "debug_outputs/17dec_pen_insertion/zero_shot/sweep/$tag.json" ] && { echo "$tag done already"; continue; }
    T=(); [ "$tol" != 30 ] && T=(--pre-insert-tol "$tol")
    timeout 1800 nice -n 10 .venv_isaacsim/bin/python -u experiments/17dec_pen_insertion/zero_shot_insert.py --gen 49 \
        --task pen_insert --clearance "$c" "${T[@]}" --max-steps 1500 --out-dir zero_shot/sweep --tag "$tag" > "$L/$tag.log" 2>&1
    echo "$tag exit $? $(grep -o '"insert_rate": [0-9.e-]*' debug_outputs/17dec_pen_insertion/zero_shot/sweep/$tag.json 2>/dev/null)"
  done
done
