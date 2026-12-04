# Fig. 4 — comparison with prior work (FIRST DRAFT, 4 Dec 2026)

Four design-search methods on the same v15 design space and task (pen reorientation; fitness = goals / episode, capped
at 50): **CoEvolve, MAP-Elites (ours)**, **CoEvolve, greedy** (no MAP-Elites), **House of Dextra** and **EvoDexBots**.
The data and every definition are in `plot_figures/data/prior_works_comparison/README.md`. This folder only draws them.

    .venv_isaacsim/bin/python plot_figures/04_priorWorksComparison/prior_works/plot.py      (from the repo root)
    flags: --curves-only, --designs-only

| File | Panel |
|---|---|
| `fig4_curves.{png,pdf}` | (a) peak fitness, (b) average fitness, (c) QD score, all vs cumulative env steps (B) |
| `fig4_qd_detail.{png,pdf}` | supplementary: QD score, cells with >= 1 and >= 10 goals/ep, cumulative and per generation |
| `fig4_designs.{png,pdf}` | (d) the five best designs per method, Blender renders (`renders/`) |
| `fig4_designs_matplotlib.{png,pdf}` | (d) fallback: the same designs drawn from URDF collision geometry in matplotlib |
| `renders/<method>_<rank>.png`, `renders/framing.json` | 900 px transparent renders and the camera used |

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
- As of 4 Dec every trained generation is re-evaluated. Ours gens 26-29 are still training: follow the data README's
  "Gaps" steps, then re-run `plot.py`.
- `fig4_qd_detail.{png,pdf}` (supplementary) shows the QD score and coverage (cells with >= 1 and >= 10 goals/ep), each
  cumulative (solid) and per generation (dashed). This is the ours-vs-greedy story: greedy matches ours on peak and
  average, but covers about 1 % as many cells.
- Every figure is saved as both a 300-dpi PNG and a PDF.
- **Panel (d), Blender** (`fig4_designs`): rendered by
  `plot_figures/data/prior_works_comparison/_build/render_designs_blender.py`.
  - **How:** it runs under `experiments/04dec_hand_renders/.venv_bpy`, using `render_hands.py` and `blender_look.py`
    read-only, on the local GPU as one process. That script and its log `render_blender.log` are in the same `_build/` folder.
  - **Look A:** render_hands' "product" look: transparent studio, contact shadow, joint-kind colours, fingers curled to
    0.3 of their range.
  - **Framing:** one camera for every hand: elevation 50, azimuth -35, 70 mm lens, and the same distance (0.717 m, the
    largest any hand needed), so all 20 hands share one scale. render_hands alone auto-frames each hand at its own scale.
  - **Fallback:** `fig4_designs_matplotlib`.
- **If a rebuild changes a method's top 5** (e.g. after ours gens 26-29), `plot.py` notices the IDs no longer match
  `renders/framing.json`. It then skips the Blender grid and says so. Re-run the render script, then `plot.py --designs-only`.
