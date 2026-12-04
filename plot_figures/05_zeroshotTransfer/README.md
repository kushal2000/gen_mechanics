# Fig. 5: zero-shot transfer (draft panels)

Data, definitions and caveats: `plot_figures/data/zero_shot_transfer/README.md`. Rebuild data + panels:
`plot_figures/data/zero_shot_transfer/_build/build_all.sh`. Style: `one-phase-paper/figures_drafts/paper_style.py`. Every panel is saved as PNG (300 dpi) + PDF, same name.

| folder | panel |
|---|---|
| `a_zero_shot_vs_generation/` | 8-hand mean zero-shot goals/ep vs generation: ours (v15 MAP-Elites) vs House of Dextra vs CoEvolve-greedy; error bars = ±1 sd over repeat evaluations (hand orders) of the same policy, only where ≥ 2 repeats exist; no across-hand band |
| `b_per_hand_headline/` | per-hand bars at the headline generations (ours gen 19 = matched budget, ours latest, HoD 19, greedy 19); error bars = sd over repeats |
| `c_finetune_vs_scratch/` | single-hand training, fine-tune vs scratch, per hand + 8-hand mean. **Fine-tune starts from v14 gen 10, not v15** |
| `transfer_cal2_by_gen/` | earlier version of panel a (ours vs HoD only, single sample per generation); superseded by `a_`, kept |

Panel 3 of the figure (qualitative extended rollouts) reuses Fig. 1's renders: see
`plot_figures/data/zero_shot_transfer/qualitative/qualitative.md`.
