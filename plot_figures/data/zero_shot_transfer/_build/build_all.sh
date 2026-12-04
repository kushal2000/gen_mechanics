#!/bin/bash
# Rebuild every Fig. 5 data file and draft panel (4 Dec 2026). Run from anywhere; reads only debug_outputs/, wandb
# (finetune) and the Fig. 1 render folder. Finetune step needs network (wandb) and takes ~10 min; skip it with NO_WANDB=1.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PY=.venv_isaacsim/bin/python
$PY plot_figures/data/zero_shot_transfer/_build/build_zero_shot.py
[ "${NO_WANDB:-0}" = 1 ] || $PY plot_figures/data/zero_shot_transfer/_build/build_finetune.py
$PY plot_figures/data/zero_shot_transfer/_build/build_qualitative.py
for p in a_zero_shot_vs_generation b_per_hand_headline c_finetune_vs_scratch; do
    $PY plot_figures/05_zeroshotTransfer/$p/plot.py
done
