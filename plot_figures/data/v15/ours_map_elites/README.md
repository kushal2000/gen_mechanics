# v15 "ours" (MAP-Elites) run: per-generation data and method-figure assets

**Run.** `debug_outputs/coevolve/v15/evo_xsec`, driven by `experiments/30nov_v15_evo/coevolve_v15e.py` (code in
`experiments/30nov_v15_evo/`). Settings: grammar v10, 1,071 MAP-Elites cells x 10 designs per cell, K = 5 search
rounds, at most 3 new members per cell per generation, 4,096 designs trained per generation, ranked by goals per episode.

**Generations covered (4 Dec 2026).** Training is labelled for gens 0 to 25. The search logs cover the searches after
gens 0 to 25. The search after gen 25 produced gen 26's designs, which have no training label yet. The run continues to
gen 29; re-run the builders to extend everything.

**Builders**, run from the repo root:
- `python3 plot_figures/data/_build/build_v15.py` builds `designs/`, `summary_by_generation.csv` and
  `frontier_by_generation.csv`.
- `.venv_isaacsim/bin/python plot_figures/data/_build/build_v15_method.py all` builds everything else below. It is CPU
  only, uses 8 niced workers, and takes about 1 hour; `traces` is the slow part. Single steps: `population`, `value`,
  `worked`, `lineages`, `tokens`, `traces`.

**Not in the repo.** The full design set (about 81k built hands: URDF + `palm.obj` + spec + design) stays on disk under
`debug_outputs/coevolve/v15/evo_xsec/hands/<id>/`, with the gen-0 seeds under
`debug_outputs/coevolve/v15/seeds_evo/hands/<id>/`. Also on disk only: the registry
`debug_outputs/coevolve/v15/evo_xsec/designs.json`, and every proposed child, admitted or not (about 480k per
generation), in `gen_GGGG/search/round_RR_children.jsonl.gz`. This folder holds curated subsets.

## Shared conventions

**Hand folder.** `<id>/` holds `<id>.urdf`, `palm.obj`, `<id>.spec.json` and `<id>.design.json`. The URDF references
its mesh as the relative path `palm.obj`, so each folder opens on its own (in a URDF viewer, `yourdfpy`, or
`plot_figures/_tools/render_hands.py`). The spec's `urdf` field still points at the original on-disk path.

**Folders marked `build=rebuilt`.** These are search children that never entered the archive, so the run never built
them. They were rebuilt here from the logged design with the run's own builder (`hand_sampler.grammar.v3.build`, grammar
v10), exactly as the driver builds archive members. All other folders are copies of the run's own build.

**Design ids.**
- `gGGGGrRR_NNNNNN`: proposed in search round RR of the search after training gen GGGG-1, so it was born in gen GGGG.
- `f<N>_..._NN`: a gen-0 seed, named after its cell.

**Niche, or cell.** Named `f{fingers}_{identity}_{spread}_{prehension}_{size}_{base}`
(`experiments/30nov_v15_seed/niches_v15.py`):
- identity: `uniform` / `modular` / `mosaic` digits;
- spread: `s60` / `s120` / `s240` / `s360`, the spread of finger facings;
- prehension: `curl` / `balanced` / `steer`, by the share of flexion joints;
- size: `tiny` / `mid` / `large`, by reach;
- base: `kn1dof` / `knFA` / `knAF`.

**goals/ep, the label.** A design's goals per episode over the last 25% of its generation's training (index 0 of
`labels.json`). This is the score the search ranks on.

**V(d).** The value function's prediction of a design's goals/ep (`pred` in the round logs).

**motors.** Number of joints; every grammar joint is one actuator.

## `designs/`, `summary_by_generation.csv`, `frontier_by_generation.csv`

Every trained design per generation, with per-generation summaries. See `build_v15.py`.

## `population/gen_GG/`: renderable population snapshot, gens 0 to 25

Each folder holds about 90 to 125 hand folders plus `index.csv`, picked from that generation's 4,096 trained designs.

`index.csv` columns:

| column | meaning |
|---|---|
| `id` | design id |
| `why` | why it was picked; several reasons are joined by `;`. `best_<F>_finger`: highest goals/ep with F fingers (F = 2 to 6). `top<k>_<M>_motors`: k-th best with M motors (top 5 per motor count). `random_niche_sample`: one random design from each of 4 random cells per finger count (20 per generation, seeded with `20261204 + gen`) |
| `motors`, `fingers` | counts |
| `goals_per_episode`, `episodes` | that generation's label, and the number of episodes behind it |
| `niche` | the design's cell |
| `born_generation` | the generation it was born in |
| `parent`, `operator`, `edit`, `edit_desc` | the mutation that created it (blank for seeds). `parent` can be an intermediate search child; resolve it through `mutation_traces/` |
| `urdf` | the URDF path relative to this folder |

Ties are broken by more episodes. In gens 0 to 3, nearly every label is 0, so the "best" picks there are arbitrary.

## `mutation_traces/`

Operator definitions are in `operators.md`, which also explains how admission works.

**`admitted_gen_GG.csv.gz`.** One file per search (GG = the generation that had just been trained; its children are
born in gen GG+1). It lists every child with `admitted = true` in any of the 5 rounds, about 45k per search from search
4 on. The files are gzip-compressed (pandas reads them directly) to keep the repo small. Columns:

| column | meaning |
|---|---|
| `child_id`, `search_generation`, `born_generation`, `round` | the child and where it was proposed |
| `parent_id`, `parent_kind` | the parent. `archive_member`: in the archive as the search began. `earlier_round_child`: admitted in an earlier round of the same search |
| `operator`, `edit`, `edit_desc` | the mutation: the move tuple from `operators.md`, and a readable description |
| `edit_source` | `logged`: from `designs.json`; the run logged edits only for children that entered the final archive. `derived`: re-derived here, by finding the move of `operator` that maps the parent onto the child exactly (`v3.centred(op.apply(parent, move)) == child`). `derived_ambiguous_<n>`: n different moves give the identical child (e.g. a turn of a symmetric finger); the first one is listed, and all n are equivalent. Validation: for 300 random archive children (gens 12 and 20) the derivation matches the logged edit exactly 294 times; the other 6 are ambiguous cases where an equivalent move was listed; there were no mismatches |
| `niche`, `pred_value` | the child's cell, and its V(d) under that generation's value net |
| `in_next_archive` | 1 if it survived all 5 rounds and the turnover cap, i.e. it is in `archive.json` of gen GG+1 |
| `trained_next_gen`, `goals_next_gen`, `episodes_next_gen` | whether it was in gen GG+1's training sample, and its label there |
| `first_trained_gen`, `goals_first_trained`, `times_trained` | survivors can be retrained in later generations too |

**Admitted is not the same as surviving.** `admitted` means the child was among its cell's top 10 at the end of that
round. Later rounds, and the turnover cap after round 5, push most admitted children out again; only about 3,213 per
generation reach the next archive.

**`admitted_summary.csv` and `operator_stats.csv`.** Per search and round and operator: how many children were
proposed (after de-duplication and off-map removal), how many were admitted, and how many of those reached the next
archive.

**`worked_example/`**: one real generation step for the Mutate, Score and Select panels.
- `meta.json`: which search.
- `parent_<id>/`: the parent, an archive member trained in gen 24 with 45.9 goals/ep, 4 fingers.
- `child_<admitted|rejected>_<operator>_<id>/`: its 10 round-1 children of the gen-24 search, one per operator that
  had a valid move. 4 were admitted and 6 rejected.
- `worked_example.csv` columns:

| column | meaning |
|---|---|
| `pred_value` | the child's logged V(d). For the parent, V(d) from the same net |
| `cell_threshold_round1` | the 10th-best V(d) in the child's cell after round 1, among the cell's members plus all round-1 children. Recomputed here; it agrees with every `admitted` flag (a child is admitted iff V(d) >= threshold) |
| `admitted_round1`, `in_next_archive` | admitted in round 1; survived to the next archive |
| `goals_this_gen` / `goals_next_gen` | actual labels where they exist |

None of these 10 children reached gen 25's archive: the admitted ones were displaced in later rounds or by the
turnover cap, which is typical (see above). So none has an actual goals/ep. `candidate_parents.csv` lists other parents
that fit the brief (an admitted `add_finger` child and a rejected `move_finger` child); rebuild with
`build_v15_method.py worked --parent <id>` to switch.

**`lineages/`**: full ancestries of gen 25's best 2-, 3-, 4-, 5- and 6-finger hands. The best 6-finger hand was last
trained in gen 25 but born in gen 21. Every ancestry traces back to a gen-0 seed, through every intermediate search
child.
- `lineages_overview.csv`: one row per lineage.
- Per lineage, `lineage.csv` plus one hand folder per step `step_KK_<id>/`. Columns:
  - `step`, `id`, `born_generation`, `search_round`, `operator` (`seed` for step 0);
  - `edit`, `edit_source`, `edit_desc` (as above), `niche`, `motors`, `fingers`;
  - `pred_value`: logged V(d), blank for seeds;
  - `in_archive`: 1 for designs that entered the archive (built by the run); 0 for intermediate round children
    (rebuilt here);
  - `trained_generations` and `goals_per_episode_by_gen` (`gen:goals;...`): every generation the design was trained in,
    with its label there.
- Four of the five lineages share the same seed, `f4_uniform_s360_curl_mid_kn1dof_09`.
- Archive members can sit in the archive for many generations while staying parents. For example, the 4-finger
  lineage's `g0013r05_059074` was trained in gens 13, 14, 22 and 25 before its descendant appeared in gen 25. So
  consecutive steps can be generations apart.

## `value_functions/`

**Architecture.** From `experiments/05nov_noevolution/studies/design_value_net.py`, with the v3 tokens of
`coevolution/evolution/value_tokens_v3.py`.
- **Tokens.** One token per finger, computed from the design alone (no simulation). There are 5 joint slots of 12
  numbers each: joint point in the palm frame (3, per 100 mm, from the palm centroid), unit axis (3), link vector (3,
  per 100 mm), joint limits in rad (2), and present (1). The finger's joint count / 5 follows, for 61 numbers per
  token. A hand vector carries [fingers / 6, motors / 25].
- **Network.** A linear layer to d = 128, then a 2-layer pre-norm transformer encoder (4 heads, feed-forward 512,
  dropout 0.3). Masked mean and max pooling over fingers, concatenated with the hand vector, feed an MLP (256) that
  outputs one number.
- **Training.** Fit from scratch every generation on that generation's 4,096 (design, goals/ep) pairs: MSE loss,
  AdamW at lr 3e-4 with weight decay 1e-4, batch 256, 15,000 steps after a 200-step warm-up, seed = generation.

**Files.**
- `nets/value_net_gen_GG.pt`: the `state_dict` the run saved, 1.9 MB each, about 49 MB in total. Load it with
  `design_value_net._net(dropout=0.3).load_state_dict(torch.load(p))` after `value_tokens_v3.install()`, as
  `build_v15_method.value_net` does.
- `fit_gen_GG.csv`: id, motors, fingers, niche, `goals_per_episode` (actual), and `pred_value` (V(d) from that
  generation's net), for the designs it was fitted on.
- `next_gen_GG.csv`: gen GG's net on gen GG+1's trained designs (out of sample), with `born_generation`.
- `fit_summary.csv`: per generation, `in_sample_*`, `next_gen_*` and `next_gen_new_children_*` (only the designs born
  in GG+1). Each block reports n, Spearman, Pearson, R², MAE, label mean and prediction mean.
- `check_max_abs_diff_vs_logged_pred`: the CPU reload of the saved net reproduces the search's logged V(d) to within
  3e-5 in every generation.

**Fit quality is uneven.** Gens 0 to 3 have all-zero labels, so there is no correlation to measure. Gens 5 to 9 fit
well (in-sample Spearman 0.95 to 0.99). From gen 12 on, the in-sample fit is weak, and at gens 18 to 20 it is negative
(Spearman -0.56 at gen 18, with mean V(d) -0.5 against a mean label of 13). Yet the same nets rank the next
generation's new children at Spearman 0.53 to 0.85. The saved nets are verified to be the ones the search used, so
this is not an export bug. The cause was not investigated here. It deserves a look before the paper states fit
numbers.

## `tokens/`

The per-finger numbers behind the "One Token Per Finger" panel. They cover the worked-example parent and its 10
children, gen 25's best-per-finger hands, and 3 gen-0 seeds. Each hand's `urdf_folder` points into this folder.

**`<id>.json`.** Per finger:
- `base_type`, `n_joints`, the finger's `y_mm` / `z_mm` / `facing_deg` / `tilt_deg` / `roll_deg`;
- `value_net_token`: the exact 61 numbers the value net sees;
- per slot: `kind` (`flex` / `abd` / `roll`; a skew joint reports its nearest kind), `axis_deg` (azimuth, elevation),
  `link_mm`, the value-net slot fields, and `policy_static`.

`policy_static` is the static, per-design part of the policy's joint token at the zero pose:
- `joint_origin`, metres from the palm centre;
- `joint_axis`, a unit vector;
- `joint_link_vec`, metres;
- all in the canonical palm frame.

These are computed without Kit, by URDF forward kinematics plus the env's own `joint_axes_and_link_vectors`, following
`isaacsimenvs/inhand_olympics/observations.py`.

The policy's full joint token has 14 numbers: those 9, plus 5 per-step state values (`joint_pos` normalised to the
fixed -30..90 deg range, `joint_vel`, `prev_joint_pos`, `prev_joint_vel`, `prev_action_targets`). A finger token is
5 slots x (14 + 1 validity bit) = 75 numbers (`token_mode=finger`; `isaacsimenvs/common/obs_layout.py`).

The value-net and policy geometry agree on every present slot: points and links to within 0.005 mm, axes exactly.

**`tokens_long.csv`.** The same data, one row per (hand, finger, slot): `vn_*` are value-net fields, `pol_*` are policy
static fields.

## Size

The assets added for the method figure total about 151 MB:
- `population/`: 68 MB;
- `value_functions/`: 58 MB, of which the nets are 47 MB;
- `mutation_traces/`: 25 MB, of which the admitted CSVs are 19 MB gzipped and the lineages 6 MB;
- `tokens/`: 0.4 MB.

`designs/` (17 MB) comes from `build_v15.py`. `niches/` was not made by these builders.

**Totals over searches 0 to 25.** 987,790 admitted children. Of these, 72,586 edits were logged, 915,204 were derived
(20,769 of them ambiguous), and none were missing. Every parent was resolved.
