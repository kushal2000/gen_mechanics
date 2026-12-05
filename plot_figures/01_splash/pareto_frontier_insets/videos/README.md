# Pareto-frontier designs doing pen reposing (videos)

The frontier corners of Fig. 1's frontier plot (`../data/insets.csv`, `../data/frontier.csv` with is_corner = 1):
each corner is the design that sets a new best goals/episode at its motor count. They come from **ours**, v15
MAP-Elites (`debug_outputs/coevolve/v15/evo_xsec`), generation 25. Each video shows the design controlled by the
**gen-25 policy**, the policy these designs were trained with. It is in-distribution, not zero-shot.

**Env:** the v15 training env.
- The training hydra config of gen 25, with the **all-fingers rule on**: every finger must be within 2 cm of
  the pen in the last 1 s for a goal to count (ALLF_* from the run's `config.json`).
- The pen-repose task with a box pen, uniform goals, a fixed wrist orientation and table-safe resets.
- One deviation: the fingers are the plain 20 mm grammar links that the visual URDF shows. Training also randomised
  the finger cross-section per copy (15-25 mm, `xsection_env.py`).
- **Deterministic actions** (the policy mean) for every video. The training labels come from sampled actions.

**Selection:** 128 parallel envs per design, and only each env's first episode counts. That makes the base rate an
unbiased 128-episode sample (unlike the zero-shot videos). The video is the episode with the most goals (ties went to
the longest). Episodes end at 50 goals (`max_successes`) or when the pen drops.

**Look:**
- The same pipeline as `../../zero_shot/videos/`: Isaac records the link poses and Blender re-renders them (Cycles,
  `plot_figures/_tools/blender_look.py` "fast", 1920x1080, 30 fps).
- The paper figures' grammar palette (`colours='paper'` in `blender_look.py`, the palette of the Fig. 1 insets and
  Fig. 3: flexion charcoal #3A3A46, abduction vermillion #D55E00, roll bluish green #009E73, fingertip gold #F6C636,
  palm light grey #9E9EA3, black axle caps), with the user's changes for the videos (4 Dec night):
  - the abduction orange is lighter, #F08A24, so it stays clear of the red pen;
  - for the lit 3D render, the gold is darkened to #E8B020 and the palm to #6A6A72, so they read like the figures'
    flat fills.
  The tone mapping is AgX "Punchy", more saturated than the zero-shot videos' default look. See `check/`.
- The pen is a deeper crimson, #C40F1E: still the red pen of the zero-shot videos (#E62E1F there), but with less
  orange in it. The goal ghost (translucent green) keeps the sim's colour.
- The camera is Fig. 1's world-frame direction (0.30, -0.30, 0.14), with a 38 mm lens. Its target is an EMA (0.08 per
  frame) of the palm/pen midpoint. The distance is fitted so the hand and pen never leave the frame: to the clip
  window for the clips and stills, and to the whole episode for `extended/`.
- The table sits at the sim's height (top at z = 0.40 m).
- Render time: about 0.9 s per 1080p frame on one RTX 6000 Ada.

## Exact colours (for matching the figures)

| Element | Hex in the 3D render | Note |
|---|---|---|
| Flexion links | `#3A3A46` charcoal | as in the figures |
| Abduction links | `#F08A24` orange | the figures' vermillion `#D55E00`, lightened for the videos (user, 4 Dec) |
| Roll links | `#009E73` bluish green | as in the figures (no frontier corner has a roll joint) |
| Fingertip links (tip caps) | `#E8B020` gold | the figures' flat `#F6C636`, darkened so the lit render reads like it |
| Palm | `#6A6A72` grey | the figures' flat `#9E9EA3`, darkened so the lit render reads like it |
| Axle caps | `#1F2124` black | `blender_look.AXLE_HEX` |
| Pen | `#C40F1E` crimson | the zero-shot videos' sim red is `#E62E1F` |
| Goal ghost | `#1AE633` at 35% opacity | the sim's goal colour, unchanged |

Materials are matte plastic (roughness 0.5-0.6). The tone mapping is AgX "Punchy", so rendered pixels are not these
hexes exactly: lit faces come out lighter, shaded faces darker. Code: `blender_look.add_urdf(..., colours="paper",
palette={"abd": "#F08A24", "tip": "#E8B020", "palm": "#6A6A72"})` over `blender_look.PAPER_HEX`.

## Designs (simple -> complex)

| Fingers | Motors | Design | Fig. 1 inset | Training label (goals/ep, sampled) | Deterministic base rate (128 episodes) | Chosen episode | Clip (`clean/`, `captioned/`) | Full episode (`extended/`) |
|---|---|---|---|---|---|---|---|---|
| 2 | 6 | `g0025r04_096698` | yes | 0.75 | 0.51 (43% ≥ 1 goal) | 42: 3 goals in 9.8 s (dropped) | `clean/g0025r04_096698_gen25_3goals.mp4` (3 goals, 0.53-5.53 s) | `extended/g0025r04_096698_gen25_ep042_3goals_full.mp4` |
| 2 | 7 | `g0025r05_025386` |  | 1.02 | 0.81 (70% ≥ 1 goal) | 127: 2 goals in 12.6 s (dropped) | `clean/g0025r05_025386_gen25_2goals.mp4` (2 goals, 0.6-5.6 s) | `extended/g0025r05_025386_gen25_ep127_2goals_full.mp4` |
| 2 | 8 | `g0024r05_015706` | yes | 4.84 | 3.87 (97% ≥ 1 goal) | 115: 16 goals in 15.0 s (dropped) | `clean/g0024r05_015706_gen25_16goals.mp4` (16 goals, 0.0-14.0 s) | `extended/g0024r05_015706_gen25_ep115_16goals_full.mp4` |
| 3 | 11 | `g0025r05_077455` |  | 33.19 | 32.03 (99% ≥ 1 goal) | 127: 50 goals in 38.0 s (max_successes) | `clean/g0025r05_077455_gen25_25goals.mp4` (25 goals, 0.0-14.47 s) | `extended/g0025r05_077455_gen25_ep127_50goals_full.mp4` |
| 3 | 12 | `g0025r05_053266` | yes | 38.17 | 38.75 (99% ≥ 1 goal) | 127: 50 goals in 30.4 s (max_successes) | `clean/g0025r05_053266_gen25_16goals.mp4` (16 goals, 0.0-14.77 s) | `extended/g0025r05_053266_gen25_ep127_50goals_full.mp4` |
| 4 | 15 | `g0025r05_082145` |  | 40.28 | 40.19 (100% ≥ 1 goal) | 127: 50 goals in 27.2 s (max_successes) | `clean/g0025r05_082145_gen25_28goals.mp4` (28 goals, 1.57-16.03 s) | `extended/g0025r05_082145_gen25_ep127_50goals_full.mp4` |
| 4 | 16 | `g0025r05_042580` | yes | 45.34 | 44.05 (98% ≥ 1 goal) | 127: 50 goals in 23.6 s (max_successes) | `clean/g0025r05_042580_gen25_29goals.mp4` (29 goals, 0.0-14.87 s) | `extended/g0025r05_042580_gen25_ep127_50goals_full.mp4` |
| 5 | 20 | `g0025r05_042584` | yes | 45.75 | 46.46 (100% ≥ 1 goal) | 127: 50 goals in 22.4 s (max_successes) | `clean/g0025r05_042584_gen25_31goals.mp4` (31 goals, 0.0-15.0 s) | `extended/g0025r05_042584_gen25_ep127_50goals_full.mp4` |
| 6 | 23 | `g0021r05_096886` | yes | 46.81 | 47.95 (100% ≥ 1 goal) | 127: 50 goals in 26.9 s (max_successes) | `clean/g0021r05_096886_gen25_19goals.mp4` (19 goals, 0.47-15.1 s) | `extended/g0021r05_096886_gen25_ep127_50goals_full.mp4` |

## Files

- `clean/<id>_gen25_<N>goals.mp4`: the trimmed clip, with no text. It starts 1 s before the pen leaves the
  table and ends 1 s after the last goal within 15 s. N counts only the goals inside the clip.
- `captioned/<same>.mp4`: the same clip with a small caption: "N fingers · M motors · X goals/ep" (X = the design's
  training label) and a running goal counter.
- `stills/<id>_gen25_still.png`: 1920x1080, 2 frames before the clip's middle goal.
- `extended/<id>_gen25_ep<E>_<goals>goals_full.mp4` + `_filmstrip.png`: the whole episode (8 evenly spaced
  frames; a green border marks a goal within 1/3 s, and the timeline has a tick per goal).
- `frontier_grid.mp4`: all corners in a montage ordered by motor count, simple -> complex (2 x 5).
  `frontier_insets_grid.mp4`: only Fig. 1's 6 insets (2 x 3). Shorter clips hold their last frame.
- `no_goal/`: the same set with the goal ghost hidden (same camera and frames). The captioned copies keep the counter.
- `check/`: the stills shown before the full render.
- `picks_resolved.json`: the table above, machine-readable.

## Regenerate (e.g. gen 29)

Scripts are in `experiments/04dec_frontier_videos/`, and the renderer and composer in
`experiments/04dec_zero_shot_videos/`. Intermediates go to `experiments/04dec_zero_shot_videos/{replays,frames}_frontier*/`
(gitignored).

    # the corners: Fig. 1's insets package if data/GENERATION names the gen, else plot_figures/03_diversity/v15_frontier_gen<G>/
    #   (plot_figures/_tools/make_frontier.py v15/evo_xsec v15 <G>)
    python3 experiments/04dec_frontier_videos/corners.py --gen 29
    GEN=29 experiments/04dec_frontier_videos/record_frontier.sh           # or one Slurm job per design: record.sub
    .venv_isaacsim/bin/python experiments/04dec_frontier_videos/pick_frontier.py --gen 29
    GEN=29 experiments/04dec_frontier_videos/render_all.sh                # Slurm: clip, no-goal clip, full, no-goal full
    GEN=29 experiments/04dec_frontier_videos/compose_all.sh               # mp4s, stills, filmstrips, grids
    python3 experiments/04dec_frontier_videos/readme_frontier.py --gen 29
