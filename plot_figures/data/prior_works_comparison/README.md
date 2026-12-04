# Fig. 4 data: comparison with prior work (4 Dec 2026)

Four design-search methods on the same **v15 design space** (grammar v10, 1,512 MAP-Elites cells of
`experiments/30nov_v15_seed/niches_v15.py`, 1,071 of them feasible) and the same **task**: pen reorientation, all-fingers
rule, finger cross-section randomisation. **Fitness = goals per episode** (the episode caps at 50 goals).

Rebuild everything (CSVs, design folders, draft plots) from whatever exists on disk:

    bash plot_figures/data/prior_works_comparison/_build/rebuild.sh            (from the repo root, ~3 min)

The draft plots are in `plot_figures/04_priorWorksComparison/prior_works/` (`plot.py`).

## Methods and sources

| `method` | Name | Run | What a generation is | Gens |
|---|---|---|---|---|
| `ours` | CoEvolve (MAP-Elites) | `debug_outputs/coevolve/v15/evo_xsec` | one shared transformer policy trains on 4,096 designs from the MAP-Elites archive (10 per cell) | 0-25 (runs to 29) |
| `greedy` | CoEvolve (greedy) | `debug_outputs/coevolve/v15/noniche_greedy` | as ours, but parents chosen by fitness alone (no MAP-Elites) | 0-19 |
| `hod` | House of Dextra | `debug_outputs/coevolve/v15/noevo_xsec` + `exp1_hod_search/g<G>/` | the shared policy trains on the FIXED gen-0 designs; design search afterwards: MAP-Elites from scratch on the frozen gen-G policy's value net (`experiments/01dec_exp1/hod_search.py`) | 0-19 |
| `evodex` | EvoDexBots | `debug_outputs/coevolve/evodex/latent_v15` | latent CMA-ES proposes 32 designs; each valid one trains its own MLP from scratch (`experiments/01dec_evodex/README.md`, "Latent CMA-ES search") | 0-36 |

- **Gen 0 is shared:** greedy and HoD were grafted from ours' gen 0 (`state.json` `train_runs['0']`): the same
  4,096 seed designs, labels and policy. Their gen-0 rows are therefore identical to ours.
- **EvoDex ran 37 generations, more than the others.** Gens 0-36 have `summary.json`; gen 37 was started but never
  finished (no summary; the run is not in the queue; its last summary is from 2 Dec). It is kept, so its x range
  extends to 37.4 B steps.

## Compute axis: `env_steps_B`

`env_steps_B` = cumulative environment steps (billions) at the END of that generation.
- **Shared-policy methods (ours, greedy, HoD):** 1.024 B per generation (1,302 epochs x 49,152 envs x 16 steps), so
  `env_steps_B = (generation + 1) x 1.024`. HoD's design search is value-net only and adds no env steps.
- **EvoDex:** the actual `env_steps_total` of each generation's `summary.json`, summed. EvoDex's budget matching
  (README "Budget matching") spreads 32 x 32 M = 1.024 B over the VALID designs (20-30 per generation; rejected CMA-ES
  samples are not trained), so a generation spends 1.008-1.021 B. Gen 36 ends at 37.41 B.
- The re-evaluations below are measurement, not counted as search compute for any method.

## Fitness sources: re-evaluation vs training label

- **Re-evaluation (primary, `reeval*` columns):** the Exp 1 protocol (`experiments/01dec_exp1/eval_designs.py`): each
  design gets 100 envs in the v15 training env, each env's FIRST episode, sampled actions; reported as mean goals /
  episode +/- SEM over the 100 episodes. Which designs:
  - ours, greedy: the generation's **top 100 trained designs by training label**, with that generation's shared policy.
  - HoD: the search's **top 100 by predicted fitness + the top 10 trained designs by label**, with the frozen gen-G policy
    (`kind` = `searched` / `trained`). `hod_peak_reeval_searched` / `_trained` split the peak.
  - EvoDex: **every trained design**, each with its own MLP.
- **Training label (secondary, `*label*` columns):** what each method itself recorded while training.
  - Ours, greedy, HoD: `gen_*/labels.json[id][0]`, goals / episode over the last 25 % of the generation, about 6 envs and
    ~130 episodes per design (`mean_episodes_per_design`).
  - EvoDex: `summary.json` `goals` (the same window, about 2,048 envs and ~24k episodes per design; much less noisy).
- **Where re-evaluations came from:**
  - Already in place (Exp 1, 2 Dec):
    - `debug_outputs/coevolve/v15/exp1_ours/top100_eval_g{0..19}.json`
    - `.../exp1_evodex/all_eval_g{0..19}.json`
    - `.../exp1_hod_search/g{0..19}/eval.json`
  - Added for this figure (4 Dec): `_build/evals/`, the same script and selection
    (`_build/make_eval_manifests.py`, `_build/eval_array.sub`, Slurm array 555720):
    - ours gens 20-25
    - greedy gens 1-19 (gen 0 = ours gen 0)
    - EvoDex gens 20-36
  - `reeval_source` names the file used for each row. `reeval_gaps.csv` lists the (method, generation) pairs with no
    re-evaluation at build time.

## Files

All CSVs are long format, one row per (method, generation) unless stated. `method_label` is the display name.

### `peak_fitness.csv` (panel 1)

| Column | Meaning |
|---|---|
| `peak_reeval`, `peak_reeval_sem` | **PRIMARY.** Best re-evaluated design of the generation |
| `peak_reeval_id`, `peak_reeval_cell`, `peak_reeval_fingers`, `peak_reeval_kind` | That design: its ID, cell, finger count and kind |
| `peak_reeval_cummax` | Best so far |
| `n_reevaluated`, `reeval_source` | How many designs were re-evaluated, and the file used. Empty peak = not re-evaluated |
| `hod_peak_reeval_searched`, `hod_peak_reeval_trained` | HoD only: best of the searched designs, and best of the trained top 10 |
| `peak_label`, `peak_label_id`, `peak_label_cell`, `peak_label_fingers`, `peak_label_cummax` | **SECONDARY.** Best training label of the generation |
| `population` | Designs trained in the generation |

### `avg_fitness.csv` (panel 2)

The population is every design trained in the generation: 4,096 for ours, greedy and HoD, and 20-30 for EvoDex
(32 proposed, minus the rejected ones).

| Column | Meaning |
|---|---|
| `mean`, `sem`, `median` | Over the whole population, training labels |
| `top32_mean` | Mean of the 32 best training labels. **This is the fair comparison at EvoDex's population size.** For EvoDex it equals `mean`, because the population is at most 32 (`top32_n` = designs averaged) |
| `share_ge1` | Fraction of the population with at least 1 goal / episode |
| `reeval_mean`, `reeval_top32_mean` | The same over the re-evaluated designs (ours / greedy: a top-100 selection, so not a population mean) |

### `qd.csv` (panel 3)

One niche space for all four methods: v15's cells (`niches_v15.cell`).
- Ours, greedy and HoD designs carry their cell in the training manifests.
- EvoDex designs were assigned cells with the same code, imported read-only (`hand_sampler.grammar.v3`, `configure("v10")`).
  The code reproduces the manifest cell for 300 of 300 sampled ours designs. The EvoDex cells are cached in
  `_build/evodex_cells.json`.
- HoD-search designs carry the cell from the search.

**`basis` = `train_label`** (every trained design at its training label; the main QD), or **`reeval`** (only the
re-evaluated designs at their re-evaluated score: about 100 per generation, 110 for HoD, all of EvoDex's).

| Column | Meaning |
|---|---|
| `qd_score_cum` | **QD score:** sum over cells of the best fitness of any design in that cell, over every design evaluated in generations 0..G |
| `qd_score_gen` | The same over generation G's designs only (per-generation QD) |
| `cells_reached_{cum,gen}` | Cells holding at least one evaluated design, whatever its fitness |
| `cells_ge1_{cum,gen}`, `cells_ge10_{cum,gen}` | **Coverage:** cells whose best design has at least 1 / at least 10 goals per episode |
| `cells_reached_feasible_*` | Cells reached that are among the 1,071 v15-feasible cells (`debug_outputs/coevolve/v15/evo_feasible_cells.json`) |
| `n_designs_{gen,cum}` | Designs evaluated |

QD caveats:
- **EvoDex's QD is small by construction:** 20-30 designs per generation (about 950 in 37 generations) against
  4,096 per generation for the shared-policy methods. It cannot reach many cells.
- **HoD's `train_label` QD** is its fixed seed population (969 cells) under each generation's policy. Its searched
  designs are in the `reeval` basis.
- **The cumulative QD is a max over noisy estimates.** Labels average about 130 episodes per design for the shared
  policies and about 24k for EvoDex, so the max favours the shared-policy methods slightly.

### `designs_long.csv.gz`

One row per (method, generation, design): `train_label`, `episodes`, `cell`, `fingers`, and `reeval` / `reeval_sem`
where that design was re-evaluated. HoD's searched designs appear with `kind` = `hod_searched` and no label.
Use this file for any other statistic.

### `reeval_gaps.csv`

The (method, generation) pairs that have training labels but no re-evaluation.

### `designs/<method>/` (panel 4, qualitative)

Self-contained URDF folders, copied as `plot_figures/_tools/make_frontier.py` copies them: the URDF (mesh path
relative, `palm.obj`), `palm.obj`, `*.spec.json`, `*.design.json` and `xsection_wmax.json`. The spec's `urdf` field
still names the original location under `debug_outputs/`.

| Category | Contents |
|---|---|
| `top5_overall/NN_g<gen>_<score>gpe_<id>/` | The five best designs found |
| `best_<n>_fingers/g<gen>_<score>gpe_<id>/` | The best design with n = 2..6 fingers. A count is missing if no design of the method had it |
| `final_gen<G>_top5/` | The five best of the method's final trained generation |

How designs are scored:
- **Score:** each design's best re-evaluated score (100 episodes) and the generation it came from.
- **Generations not yet re-evaluated:** their top 5 by training label enter at that label. `score_source` =
  `train_label`, shown with a `*` in the draft plot.
- **Finger counts with no re-evaluated design:** they fall back to the best training label.

`designs/index.csv` has one row per folder: method, category, rank, ID, generation, steps, `score`, `score_sem`,
`score_source`, `train_label`, `kind`, cell, fingers, motors, folder, URDF and source directory.

## Gaps and pending work

- **No gaps as of 4 Dec, 13:00.** Every trained generation of every method has a re-evaluation (`reeval_gaps.csv` is
  empty). Array 555720: 42 of 42 COMPLETED. Rebuild 555937 ran after it.
- **Ours, generations 26-29:** still training. When a generation's `labels.json` and `policy.pth` exist:
  1. `python _build/make_eval_manifests.py` (it writes only the missing tasks to `_build/evals/tasks.txt`).
  2. `sbatch --array=0-<N-1>%16 --export=ALL,TASKS=tasks.txt _build/eval_array.sub`.
  3. `bash _build/rebuild.sh`.
- **Greedy and HoD stop at generation 19** (their gen-20 folders exist but were never trained).
- **HoD's re-evaluated peak** mixes searched and trained designs. The split is in the `hod_peak_*` columns.

## Headline numbers (4 Dec build)

Every peak is a re-evaluation over 100 episodes.

| Method | Last gen (B steps) | Peak at last gen (best ever) | Mean / median / top-32 (last gen) | QD score, cumulative (train labels) | Cells with >= 1 / >= 10 goals/ep (cumulative) | Per-generation QD at last gen (cells >= 1 / >= 10) |
|---|---|---|---|---|---|---|
| Ours | 25 (26.6) | 47.3 (48.0, gen 24) | 17.0 / 15.7 / 44.6 | 29,871 | 1,067 / 833 | 23,709 (1,009 / 683) |
| Greedy | 19 (20.5) | 48.2 (48.2, gen 19) | 42.5 / 43.7 / 48.3 | 1,480 | 83 / 32 | 465 (11 / 10) |
| HoD | 19 (20.5) | 0.90 (1.00, gen 17) | 0.08 / 0.00 / 0.79 | 202 | 0 / 0 | 181 (0 / 0) |
| EvoDex | 36 (37.4) | 0.84 (0.98, gen 34) | 0.33 / 0.35 / 0.33 (n = 28) | 22 | 0 / 0 | 5 (0 / 0) |

At equal compute (gen 19, 20.5 B steps):
- **Peak:** ours 44.6, greedy 48.2.
- **Cumulative QD:** ours 21,500 with 1,061 / 711 cells at >= 1 / >= 10 goals/ep; greedy 1,480 with 83 / 32.
- **EvoDex** at 20.5 B: best-so-far peak 0.95.

**Greedy matches or beats ours on peak and average fitness** (re-evaluated, from gen 12 on). Its whole population
converges on a few cells: 11 cells per generation at the end, against 1,071 for ours. **Ours wins on diversity
(QD, coverage) by more than an order of magnitude.** HoD and EvoDex never exceed 1 goal / episode.
