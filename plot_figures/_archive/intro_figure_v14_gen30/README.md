# Intro figure: performance vs simplicity (motor count)

![](intro_figure.png)

`python plot.py` regenerates `intro_figure.png` / `.pdf` from `data/` alone (numpy, scipy, matplotlib).

## Data

| File | What |
|---|---|
| `data/all_designs_v14_gen30.csv` | All 4,096 designs of co-evolution run v14 (`k5_allf`), generation 30 (its last trained generation): id, motors, fingers, goals / episode, episodes behind the score, MAP-Elites niche |
| `data/top5_per_motor_count.csv` | The plotted subset: the 5 best designs at every motor count (93 designs), with the path to each URDF |
| `data/commercial_hands_scratch.csv` | The 8 commercial hands: motors, fingers, goals / episode when trained from scratch on that hand alone, training steps so far, URDF path (repo-relative) |

- **Motors** = actuated joints of the hand (the arm and wrist are not counted). **Fingers** = fingertips.
- **Ours, goals / episode**: each design's own score while training generation 30's single shared policy on all 4,096
  designs at once (goals per episode over the last 25% of the generation, sampled actions; median 139 episodes per design).
- **Commercial hands**: a separate policy trained from scratch on each hand alone, its latest point (1.9-3.7 B env steps;
  runs continuing to 5 B, so these can still rise; Tesollo and XHand had not learned the task yet).
- Task: pen reorientation to successive random goals with the wrist translating only; the episode caps at 50 goals.

## URDFs

- `urdfs/<id>/<id>.urdf` for every plotted evolved design (with `palm.obj`, the spec and the grammar design JSON).
  Mesh paths are relative, so each folder opens as is in any URDF viewer.
- Commercial hands: the URDF paths in `data/commercial_hands_scratch.csv` point into this repo's
  `assets/urdf/unified_dynamics_commercial_hands/` (meshes alongside).

Source: `debug_outputs/coevolve/v14/k5_allf/gen_0030/` (labels.json, manifest.json) and
`experiments/30nov_wuji/finetune_numbers_2dec.json`; built 2 Dec 2026.
