# Fig. 1 (splash): data

Fig. 1 in the paper (`CoEvolve_Overleaf/figures/fig1_panels.png`, `\label{fig:splash}`) has three panels. The two data
panels are packaged here; the left panel ("Joint Design and Control" / "Buildable Hand Designs") is a diagram.

**Data version:** 4 Dec 2026. "Ours" = co-evolution run v15 MAP-Elites (`debug_outputs/coevolve/v15/evo_xsec`).

| Item | Generation |
|---|---|
| Pareto panel | gen 24, its latest trained generation |
| Zero-shot panel | gen 23, its best evaluated generation so far |

The run continues to gen 29, so these files will be refreshed then.

## Middle panel: Pareto-optimal designs (`pareto_frontier/`)

| File | Contents |
|---|---|
| `data/all_designs_v15_gen24.csv` | all 4,096 evolved designs of gen 24: `id`, `motors`, `fingers`, `goals_per_episode`, `episodes` (how many episodes the score averages), `niche` (MAP-Elites cell) |
| `data/top5_per_motor_count.csv` | the plotted dots: the 5 best designs at each motor count, with `urdf` (relative path into `urdfs/`) |
| `data/frontier.csv` | the frontier line: for each motor count M, the best goals/episode of any design with at most M motors, the `design_id` that sets it, and `is_corner` = 1 where that design has exactly M motors. The corners are natural picks for the circled hand insets |
| `data/commercial_hands_scratch.csv` | the grey diamonds: each commercial hand trained **from scratch** with its own policy; `scratch_goals_per_episode` = mean over the last ~2% of logged episodes, at `scratch_steps_B` billion env steps; `urdf` = repo path |
| `urdfs/<id>/` | URDF + `palm.obj` + spec + grammar design JSON for every plotted design, for rendering the insets. Mesh paths are relative, so each folder opens as is |
| `plot.py`, `pareto_frontier.png/.pdf` | reference rendering only. The label positions are from the old figure and overlap |

**Definitions:**
- **Motors** = actuated hand joints; the arm and wrist are not counted.
- **Goals/episode:** pen reorientation to successive random goals, with the wrist translating only. Episodes cap at 50 goals.
- **Evolved designs:** each design's own score while gen 24's single shared policy trains on all 4,096 designs (goals per episode over the last 25% of the generation, sampled actions).

**Changes from the 2 Dec figure:**
- The evolved designs were v14 gen 30; they are now ours, v15.
- Commercial scratch runs have trained longer: Tesollo 1.2 → 44.0, Dex3 22.6 → 30.4, SHARPA 36.7 → 45.4. XHand is still at 0.9 after 5 B steps.

## Right panel: zero-shot control (`zero_shot/`)

| File | Contents |
|---|---|
| `data/zero_shot_per_hand.csv` | ours (gen 23) controlling each of the 8 commercial hands **zero-shot** (never trained on them): `ours_goals_per_episode` ± `ours_sem` over `envs` = 300 episodes, `ours_share_episodes_with_goal` (share of episodes reaching ≥ 1 goal), the No-Evolution baseline (House of Dextra-style, gen 19) for comparison, and the calibrated spec / URDF used |
| `videos/` | clips of ours on the four hands in the current grid (Wuji, Allegro, LEAP, SHARPA). File names carry the goals reached |

**Calibrated hands:** each vendor URDF is re-expressed in the grammar's conventions with its kinematics unchanged: the palm centre at the finger-base centroid, the fingertip point at the end of the tip geometry, locked joints merged into the previous link, and joint ranges = real ∪ grammar range. SHARPA uses the thumb-lock layout Wuji has. Details: `experiments/03dec_recentre/CALIBRATION_PRINCIPLES.md`.

**Numbers so far:** single eval run per generation; repeats with the hands in a different order are running, for error bars. Ours: 1.96 goals/episode on average over the 8 hands, ≥ 1 goal in 72% of episodes, vs No-Evolution 0.30. Transfer over generations is in `../05_zeroshotTransfer/transfer_cal2_by_gen/`.

## Other

`frontier_animation/` shows frontier growth over generations (GIF / MP4), for a talk or website, not the paper.
