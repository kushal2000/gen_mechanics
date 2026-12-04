# Paper figures

One folder per figure in the paper's figure plan (reorganised 4 Dec 2026). Each figure folder is self-contained:
`plot.py`, the PNG/PDF, and its `data/`. Run every script from the repo root, e.g.
`.venv_isaacsim/bin/python plot_figures/05_zeroshotTransfer/transfer_cal2_by_gen/plot.py`.

| Folder | Figure | Contents |
|---|---|---|
| `01_splash/` | Splash / intro | `intro_figure/` (performance vs simplicity, v14 gen 30, with commercial hands), `frontier_animation/` (frontier growth over generations, GIF / MP4) |
| `02_method/` | Method | empty: the method diagram is not made yet |
| `03_diversity/` | Diversity of evolved hands | per-run frontiers with their top-5-per-motor-count URDFs (`v15_frontier_gen24` = ours, `v16_frontier_gen23`, `v14_frontier_gen30`); overlays `frontier_v14_vs_ours/`, `frontier_v14_v15_v16_latest/` |
| `04_priorWorksComparison/` | Ours vs prior work / ablations | `v15_methods/` (MAP-Elites vs learning progress vs greedy). The House of Dextra / EvoDex design-search plots still live in `experiments/01dec_exp1/` (`plot_exp1_v15*.py`, `plot_v15_methods.py`) and should be ported here |
| `05_zeroshotTransfer/` | Zero-shot transfer to commercial hands | `transfer_cal2_by_gen/` (ours vs No-Evolution, mean of 8 calibrated hands vs generation) |
| `_tools/` | | `make_frontier.py RUN TAG GEN` packages a run's frontier into `03_diversity/<TAG>_frontier_gen<GEN>/` |
| `_archive/` | | older generation snapshots and superseded scripts, kept for reference |

**When the runs finish (gen 29):**
- `_tools/make_frontier.py v15/evo_xsec v15 29`
- `03_diversity/frontier_v14_vs_ours/plot.py 29`
- `03_diversity/frontier_v14_v15_v16_latest/plot.py 29 29`
- `05_zeroshotTransfer/transfer_cal2_by_gen/plot.py` (picks up every evaluated generation)
