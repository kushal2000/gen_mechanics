# Fig. 1 middle panel: Pareto frontier with rendered hand insets

**Data version:** 4 Dec 2026. "Ours" = co-evolution run v15 MAP-Elites (`debug_outputs/coevolve/v15/evo_xsec`), generation 25, its latest trained generation (`data/GENERATION` names it).

The panel's message: the performance-vs-simplicity frontier emerges from our evolved designs. The best design at each motor count moves up the frontier as fingers are added. 2-finger hands top out at about 5 goals/episode. At 12 motors, 3 fingers reach 38, already close to commercial hands with twice the motors.

| File | Contents |
|---|---|
| `pareto_frontier_insets.png` / `.pdf` | reference plot (300 dpi PNG + vector PDF). The collaborator makes the final figure |
| `plot.py` | standalone; reads only `data/` and `renders/`. `python plot.py` shows the insets marked in `insets.csv`; `--all` shows every corner |
| `data/all_designs_v15_gen25.csv` | all 4,096 designs of gen 25: `id`, `motors`, `fingers`, `goals_per_episode`, `episodes`, `niche` |
| `data/top5_per_motor_count.csv` | the blue dots: the 5 best designs at each motor count |
| `data/frontier.csv` | for each motor count M: the best goals/episode at ≤ M motors, the design that sets it, `is_corner` = 1 when that design has exactly M motors |
| `data/insets.csv` | the frontier corners (one per step). `shown_in_plot` = 1 marks the default insets: the best corner for each finger count, plus the simplest corner. `render` and `urdf` give relative paths |
| `data/commercial_hands_scratch.csv` | the orange diamonds: commercial hands, each trained from scratch with its own policy (copied from `../pareto_frontier/data/`) |
| `renders/<id>.png` | 2000 × 2000 transparent renders of every corner, each framed inside a centred circle so it drops into a round inset |
| `urdfs/<id>/` | URDF + palm mesh + spec + design JSON of each corner |

## Corners of gen 25

| Motors | Fingers | Goals/ep | Design | Inset by default |
|---|---|---|---|---|
| 6 | 2 | 0.75 | g0025r04_096698 | yes (simplest) |
| 7 | 2 | 1.02 | g0025r05_025386 | |
| 8 | 2 | 4.84 | g0024r05_015706 | yes |
| 11 | 3 | 33.19 | g0025r05_077455 | |
| 12 | 3 | 38.17 | g0025r05_053266 | yes |
| 15 | 4 | 40.28 | g0025r05_082145 | |
| 16 | 4 | 45.34 | g0025r05_042580 | yes |
| 20 | 5 | 45.75 | g0025r05_042584 | yes |
| 23 | 6 | 46.81 | g0021r05_096886 | yes |

## Render style

The renders use Blender Cycles (`plot_figures/_tools/render_hands.py`, product look):
- **Hand pose:** palm-up, flexion joints at 0.3 of their range.
- **Camera and light:** a fixed 3/4 camera (50° elevation) in the palm frame; a soft studio key, overhead softbox and rim; a contact shadow on a transparent background.
- **Colours:** links are coloured by the joint that moves them: flexion blue, abduction red, roll green (none of these corners has a roll joint). The palm is anodised aluminium, and dark axles mark every joint.

The kinds follow `coevolution/evolution/descriptors_v3.joint_kinds`, as in the URDFs' own colours.

## Regenerate (e.g. for gen 29)

```bash
.venv_isaacsim/bin/python experiments/04dec_hand_renders/make_assets.py --gen 29 --table-heroes
```

This runs `make_frontier.py` if needed, rewrites `data/` and `urdfs/`, renders any missing corners (~20 s each on the local GPU) and re-plots. Renders of designs that are no longer corners are removed. The gallery goes to `plot_figures/03_diversity/gallery_gen29/`. The commercial label offsets are `LABEL_OFF` in `plot.py`.
