#!/bin/bash
# Corner keypoints (17 Dec 2026): v16 gen 49 zero-shot, pen.keypoints=corners. pen_insert at pre-insert tolerance 10 mm,
# clearance 0.5 / 5 / 10 mm (the axis counterparts are zero_shot/sweep/c*_t10), and the pen_repose reference
# (its axis counterpart: zero_shot/g49_repose_reference). -> debug_outputs/17dec_pen_insertion/zero_shot/corners/
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
L=debug_outputs/17dec_pen_insertion/logs/corners; mkdir -p "$L"
PY=(timeout 2400 nice -n 10 .venv_isaacsim/bin/python -u experiments/17dec_pen_insertion/zero_shot_insert.py --gen 49 --keypoints corners --out-dir zero_shot/corners)
for c in 0.5 5 10; do
  "${PY[@]}" --task pen_insert --clearance "$c" --pre-insert-tol 10 --max-steps 1500 --tag "c${c}_t10" > "$L/c${c}_t10.log" 2>&1; echo "c${c}_t10 $?"
done
"${PY[@]}" --task pen_repose --max-steps 4000 --tag repose > "$L/repose.log" 2>&1; echo "repose $?"
