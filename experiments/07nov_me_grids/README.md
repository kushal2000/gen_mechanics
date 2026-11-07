# 7 Nov: MAP-Elites grids for co-evolution -- does a per-cell Pareto front or per-task elites help?

Branch `2026-11-07-me_grids`, from Kushal's `2026-11-07-v3` (c52c67d1): the v3 link-only grammar, its MAP-Elites cells
(`coevolution/evolution/descriptors_v3.py`), operators and value-net search (`experiments/07nov_v3/coevolve_v3.py`).

The question: within each cell, keep more than the best hands on one scalar. Two candidates:

- **MOME** (Pierrot et al. 2022, multi-objective MAP-Elites): each cell keeps a Pareto front over the tasks. Here a
  fixed 16 per cell by non-dominated sorting with crowding (NSGA-II inside the cell), so every grid trains the same
  number of hands and none wins by concentrating samples.
- **Per-task elites** (in the spirit of MT-ME, Mouret & Maguire 2020): each cell keeps the top 16 / T on each task
  (T tasks), topped up by the mean. Keeps no trade-off structure, simpler.

Both are only worth running if the tasks trade off across hands. Our 31 Oct sweep found five box sizes behave as
1.1-1.3 independent objectives, and the noise-tolerant Pareto front of a 46-hand population held 5-15 hands, so boxes
do not. Tasks might.

## Step 1: do tasks trade off? (`conflict.sh`, `conflict.py`)

One no-evolution iteration (1B steps, 2,604 epochs, 24,576 envs) of the v3 seed population (`make_seed_v3.py
--cells ""`: 16 per feasible cell, the stratified 4,096 trained) on `pen_spin`, `pen_lift`, `pen_flip_air` and
`pen_repose` at once (a task drawn per env at every reset), the v3 recipe otherwise (SAPG exploration scale 0.001, the
yaml's log-std cap). One change to the env: the per-episode records carry the task (`env.py`, column `task`).
`olympics_sapg_mlp.sub` takes `GM_ROOT` (default Kushal's path) so it runs here.

Labels: each hand's mean goals per task over the episodes in the last 25% of the run, as the v3 loop labels hands;
episode parity splits them into two halves for the noise estimate. Fixed before results, go on to step 2 only if
both hold: the disattenuated task correlations give at least 2 effective objectives (participation ratio, of 4), and
the per-cell Pareto front at a 2-SE margin has a median of at least 3 of 16. If goals are at the floor on most tasks
after 1B steps, the same on episode return, and say so.

## Step 2 (if step 1 passes): the grids on a frozen value net

As Kushal's study 7: fit a design value net with one output per task on step 1's labels; run each grid's K-round
search (v1's 32 niches x 128, v3's cells x top 16 on the mean, v3 cells x MOME 16, v3 cells x per-task elites 16,
one cell with a Pareto front); score the archives with step 1's policy, 100 envs per hand. CPU for the search, a few
GPU-hours for the scores.

## Step 3: co-evolution, for the grids that survive

A fixed training sample (4,096 per iteration, an equal share per cell) for every grid; outcome = the policy on
held-out hands and held-out tasks, zero-shot and adapted, not the best hand under its own policy. Costed before launch.

## Campaign (7 Nov, the user's call: skip the step-1 gate)

Trade-offs between tasks may appear only once hands differentiate, so step 1 at gen 0 could understate them. Instead,
four co-evolution arms (`arm.sh` -> `coevolve_mo.py`) fork the same trained gen 0 (the 4-task run above) and run as
many 1B-step iterations as a 1-day job allows (about 4 on an A100, 4.8 h per iteration): `mtme`, `mome`, `lexicase`,
and `mean` (v3's rule on the task mean, the control). K = 5 rounds of value-net search per iteration, archive 16 per
cell (lexicase: the same total, no cells), 4,096 trained per iteration. One seed per arm, so differences are
descriptive. `eval_arms.sh` scores each iteration's policy on 375 held-out v3 hands (`debug_outputs/me_grids/heldout`,
one per cell, none in the seeds), each task alone; `plot_arms.py` draws the trained-sample mean and top-10 per task and
the held-out score per task, per iteration. `conflict.py` reruns on each arm's last iteration for the trade-off
question.
