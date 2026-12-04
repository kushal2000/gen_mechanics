# v15 MAP-Elites niches: the best URDFs per niche (for Fig. 3)

This folder holds the best hand designs in every niche (cell) of our v15 MAP-Elites run, with their URDFs, so you can
pick hands per niche for Fig. 3 ("we discover diverse hand designs").

- Run: `debug_outputs/coevolve/v15/evo_xsec` ("ours")
- Generation: **gen 25**, the newest with a trained policy on 4 Dec. The run continues to gen 29; re-run the script to
  refresh. Folder names carry the scores, so `urdfs/` is rebuilt from scratch each time.
- Axes in plain words: `niche_axes.md`.

## Files

| file | content |
|---|---|
| `niches_gen25.csv` | One row per cell of the full 1,512-cell grid, feasible or not: the axes decoded into their own columns (raw value + `_words`), `status`, archive members, the best design (id, goals/ep, episodes, **label_gen**, born, operator, motors, measured spread / hinge share / reach / digit partition, URDF path), the 2nd and 3rd best, and the commercial hands that sit in the cell |
| `members_gen25.csv` | All 10,710 archive members, ranked inside their cell: goals/ep, episodes, label_gen, born, operator, spec |
| `summary_gen25.json` | Counts |
| `urdfs/<cell>/rank<k>_<id>_<goals>gpe/` | The top 3 designs of every feasible cell (3,213 folders), each self-contained: `<id>.urdf`, `palm.obj` (meshes are referenced by relative path), `<id>.spec.json`, `<id>.design.json` (the grammar design) and `xsection_wmax.json` |
| `niche_axes.md` | What each axis value means |
| `make_niches.py` | Rebuilds everything here |

To rebuild: `.venv_isaacsim/bin/python plot_figures/data/v15/ours_map_elites/niches/make_niches.py [--gen G] [--top 3] [--no-copy]`

## Scores
- **The score is goals per episode** on the pen task. It is capped at 50 by the episode length. Higher is better.
- **The 1,071 feasible cells come from the gen-25 archive** (`gen_0025/archive.json`), which holds up to 10 members
  per cell. This is the archive the gen-25 training sample was drawn from.
- **Every member's score is its most recent label**, from the latest generation at or before 25 in which it was
  trained. `label_gen` records that generation:
  - 4,096 of the 10,710 members were trained in gen 25 itself;
  - the rest were last trained in earlier generations (back to gen 11), under that generation's policy.

  For the per-cell bests:
  - 861 of 1,071 are labelled at gen 24 or 25;
  - all are labelled at gen 14 or later.
- **Members are ranked** by goals/ep, with ties broken by more episodes.
- **The episode count varies** from 38 to several hundred per label. Treat differences of a few goals/ep between
  neighbours as noise: one run, and the labels come from shared-policy training.

## Status (column `status`)

| status | best member | cells (gen 25) |
|---|---|---|
| `strong` | ≥ 10 goals/ep | 767 |
| `competent` | 1–10 goals/ep | 298 |
| `not_competent` | < 1 goal/ep | 6: five 6-finger tiny 1-DOF cells (`f6_uniform_s60_{curl,balanced,steer}`, `f6_uniform_s360_steer`, `f6_modular_s60_curl`) and `f2_uniform_s60_curl_tiny_kn1dof` (0.996) |
| `infeasible` | not a cell the grammar can build | 441 |

Every feasible cell is occupied: 1,071 of 1,071 have 10 labelled members. That makes **1,065 competent (≥ 1) and 767
strong (≥ 10)**.

By finger count, cells ≥ 10 goals/ep out of occupied:

| fingers | strong / occupied | best goals/ep |
|---|---|---|
| 2 | 0 / 126 | 5.3 |
| 3 | 109 / 189 | 38.7 |
| 4 | 210 / 252 | 46.6 |
| 5 | 223 / 252 | 47.2 |
| 6 | 225 / 252 | 47.2 |

## Caveats
- **The `urdf` field in the copied spec JSONs still points to the run's original URDF** (repo-relative), so
  `get_robot_spec(<copied spec>)` works inside the repo. Outside the repo, load the URDF next to it instead. Its mesh
  path (`palm.obj`) is relative.
- **Finger cross-sections are randomised in training (15–25 mm square, per copy)**, but the URDF has the nominal 20 mm
  links.
- **Designs crowd bin edges:** spread exactly 60/120/240°, reach exactly 120/175 mm. Ten best designs measure 120.0 or
  175.0 mm after rounding.
- **The commercial hands' cells are from the 30 Nov URDF measurement** of the original vendor URDFs (`niche_axes.md`).

## Related
- Atlas of the best design in every cell, laid out on the axes: `plot_figures/03_diversity/niche_atlas/`
- Fig. 3 draft (diversity + closest designs to the commercial hands): `plot_figures/03_diversity/fig3_draft/`
