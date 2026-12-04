# Fig. 4 — comparison with prior work (FIRST DRAFT, 4 Dec 2026)

Four design-search methods on the same v15 design space and task (pen reorientation; fitness = goals / episode, capped
at 50): **CoEvolve, MAP-Elites (ours)**, **CoEvolve, greedy** (no MAP-Elites), **House of Dextra** and **EvoDexBots**.
The data and every definition are in `plot_figures/data/prior_works_comparison/README.md`. This folder only draws them.

    .venv_isaacsim/bin/python plot_figures/04_priorWorksComparison/prior_works/plot.py      (from the repo root)
    flags: --curves-only, --designs-only

| File | Panel |
|---|---|
| `fig4_curves.{png,pdf}` | (a) peak fitness, (b) average fitness, (c) QD score, all vs cumulative env steps (B) |
| `fig4_designs.{png,pdf}` | (d) the five best designs per method, drawn from URDF collision geometry |

**Encoding** (`one-phase-paper/figures_drafts/paper_style.py`: Times, no grid, legend below):
- blue = ours, orange = EvoDexBots (the main prior-work foil), purple (`third`) = House of Dextra, grey (`neutral`) =
  CoEvolve greedy (our own ablation).
- (a) solid = the best design of each generation re-evaluated over 100 episodes (the Exp 1 protocol); dotted = the
  best training label. (b) solid = mean of the 32 best designs (EvoDex's population size, so all four are compared on
  equally many designs); dashed = whole-population mean (4,096 designs for the shared-policy methods, 20-30 for EvoDex).
  (c) cumulative QD score from training labels over the 1,512 v15 cells.
- y axes in (a), (b) use log10(1 + 10y) (linear near 0, logarithmic above; the scale picked on 2 Dec for Exp 1);
  (c) uses log10(1 + y).
- (d) best five re-evaluated designs per method, at rest, palm face-on, one common scale (adapted from
  `experiments/02dec_sharpa_kin/fig_human_vs_evolved.py`). A `*` after the score = training label (that design's
  generation had no re-evaluation yet).

**Draft caveats for the final figure**
- The x ranges differ: EvoDex ran 37 generations (37.4 B steps), ours 26 so far (to 29), greedy and HoD 20. Consider
  cropping at 20.5 B (the common range) or marking the end of each run.
- Gaps in the re-evaluated lines are generations whose re-evaluation was still queued when the plot was made
  (`plot_figures/data/prior_works_comparison/reeval_gaps.csv`); re-run `plot.py` after the rebuild.
- A nicer Blender renderer (`plot_figures/_tools/render_hands.py`) exists, but its venv
  (`experiments/04dec_hand_renders/.venv_bpy`) was not installed when this draft was made. Once it is, a folder argument
  renders every design under it, e.g. `python plot_figures/_tools/render_hands.py
  plot_figures/data/prior_works_comparison/designs/ours/top5_overall --out <dir>`.
