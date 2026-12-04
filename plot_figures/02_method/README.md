# 02_method

The method figure is Fig. 2 of the paper, `CoEvolve_Overleaf/figures/fig2_method_pipeline.png`. Its panels are:
Current Design Population -> One Token Per Finger -> Transformer Policy -> Fit Value Function -> Mutate -> Score with
V(d) -> Select -> Next Design Population, with K = 5 search rounds per generation. The current version is a mock-up.

**Real assets for every panel** come from our v15 MAP-Elites run (`debug_outputs/coevolve/v15/evo_xsec`). They are in
[`plot_figures/data/v15/ours_map_elites/`](../data/v15/ours_map_elites/README.md). Every hand ships as a self-contained
URDF folder (URDF + `palm.obj` + spec + design JSON):

| Figure panel | Asset |
|---|---|
| Current / Next Design Population, and how designs progress from gen 0 to the last generation | `population/gen_GG/` (about 125 renderable hands per generation plus `index.csv`) |
| One Token Per Finger | `tokens/` (the per-finger numbers the value net and the policy see) |
| Fit Value Function | `value_functions/` (V(d) vs actual goals per generation, fit summary, the `value_net.pt` files) |
| Mutate / Score / Select | `mutation_traces/worked_example/` (one real parent, its children for each operator, their V(d), admitted or rejected) |
| K = 5 rounds, Repeat | `mutation_traces/admitted_gen_GG.csv.gz`, `operator_stats.csv`, `lineages/` (5 top hands traced back to their gen-0 seeds) |
| Operator legend | `mutation_traces/operators.md` |

To regenerate after more generations (the run continues to gen 29), run this from the repo root:

    .venv_isaacsim/bin/python plot_figures/data/_build/build_v15_method.py all

**First draft of the figure from these real assets:** `fig2_draft/` (`fig2_draft.png` + `.pdf`, `plot.py`, and the
Blender hand renders in `renders/`). See `fig2_draft/README.md`.
