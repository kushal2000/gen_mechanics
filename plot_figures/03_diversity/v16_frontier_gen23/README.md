# v16 frontier at generation 23: performance vs simplicity (motor count)

The intro-figure style with our designs only: the 5 best designs at every motor count and the Pareto frontier through the best.

![](v16_frontier_gen23.png)

`python plot.py` regenerates `v16_frontier_gen23.png` / `.pdf` from `data/` alone (numpy, scipy, matplotlib).

## Data

| File | What |
|---|---|
| `data/all_designs_v16_gen23.csv` | All 4,096 designs of co-evolution run v16 (`evo_shell_motor`: v15 + finger shells and a joints-per-finger niche), generation 23 (still running, to gen 19): id, motors, fingers, goals / episode, episodes behind the score, MAP-Elites niche |
| `data/top5_per_motor_count.csv` | The plotted subset: the 5 best designs at every motor count (105 designs), with the path to each URDF |

- **Motors** = actuated joints of the hand (the arm and wrist are not counted). **Fingers** = fingertips.
- **Ours, goals / episode**: each design's own score while training generation 23's single shared policy on all 4,096
  designs at once (goals per episode over the last 25% of the generation, sampled actions; median 139 episodes per design).
- Task: pen reorientation to successive random goals with the wrist translating only; the episode caps at 50 goals.

## URDFs

- `urdfs/<id>/<id>.urdf` for every plotted evolved design (with `palm.obj`, the spec and the grammar design JSON).
  Mesh paths are relative, so each folder opens as is in any URDF viewer.

Source: `debug_outputs/coevolve/v16/evo_shell_motor/gen_0023/` (labels.json, manifest.json) ; built 2 Dec 2026.
