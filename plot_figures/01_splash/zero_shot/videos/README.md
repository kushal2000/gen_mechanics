# Zero-shot videos: our policy on 8 unseen commercial hands

Policy: **ours** = v15 MAP-Elites co-evolution (`debug_outputs/coevolve/v15/evo_xsec`), generation 23 or 25 (the
generation is in each file name). Neither generation trained on any of these hands. Hands = the calibrated specs in
`debug_outputs/recentre_03dec/cal2/` (SHARPA = `sharpa_mcpaa_gkc2`), the same ones the zero-shot numbers use.

**Actions:** the videos use **deterministic actions** (the policy mean, `deterministic_actions=True`). Sampled actions
looked jittery. The paper's numbers stay sampled. For reference, the 8-hand mean at gen 23 is 1.87 goals/episode
deterministic vs 1.96 sampled.

**Selection:** each hand ran 128 parallel episodes per generation (Dex3: 256), with physics only (no rendering), at
gens 23 and 25. We kept the episode with the most goals (ties went to the longer one); for Dex3, the most goals and
then the highest pen lift. **These are best-of-N episodes**, so read them against the base rate in the last column:
the mean goals/episode and the share of episodes with at least 1 goal, both from this deterministic sample. That
sample is length-biased: it stops at N finished episodes, so short episodes are over-counted. It is not the paper's
metric.

**Rendering:** Isaac records every link's world pose per step. Blender then re-renders the poses: Cycles,
`plot_figures/_tools/blender_look.py` "fast" preset (24 spp, OptiX denoise, AgX), at 1920x1080 and 30 fps.
- Every hand has its **vendor colours**: URDF rgba first, then .mtl, then .dae. See `colour_check/` for each replay
  next to the vendor URDF alone.
- The pen (red-orange box) and the goal ghost (translucent green) keep the sim's colours.
- **Camera:** Fig. 1's camera. Every hand uses the same WORLD-frame view direction, Fig. 1's eye offset
  (0.30, -0.30, 0.14) (18° up), with a 38 mm lens. The target is an EMA (0.08 per frame) of the palm/pen midpoint,
  as in `render_episodes.py`. Only the distance changes per hand: it is the smallest distance at which every hand
  mesh and the pen stay in frame, with a 6% margin. The trimmed clips and stills fit that distance to the **clip
  window**, so the grasp fills more of the frame. The `extended/` full episodes fit it to the **whole episode**, so
  nothing ever leaves the frame. See `colour_check/fig1_angle_match.png`.
- **Table:** the sim's own table (top at z = 0.40 m, 0.8 x 0.8 m, read from the recording) over a grey floor at
  z = 0. The hand and pen hover at the same height above it as in Isaac.
- Render time: about 0.8 s per 1080p frame on one RTX 6000 Ada / A6000.

## Files

| Hand | Gen | Episode | Goals in episode | Trimmed clip (`clean/`; a captioned copy in `captioned/`) | Still | Full episode (`extended/`, with `_filmstrip.png`) | Base rate: goals/ep / share ≥ 1 |
|---|---|---|---|---|---|---|---|
| Wuji | 23 | 107 | 33 in 37.5 s (dropped) | `clean/wuji_gen23_13goals.mp4`: 13 goals, 0.0-13.13 s | `stills/wuji_gen23_still.png` (6.83 s) | `extended/wuji_gen23_ep107_33goals_full.mp4` | 5.133 / 95% of 128 |
| Shadow | 23 | 58 | 9 in 10.2 s (dropped) | `clean/shadow_gen23_9goals.mp4`: 9 goals, 0.0-8.27 s | `stills/shadow_gen23_still.png` (4.0 s) | `extended/shadow_gen23_ep058_9goals_full.mp4` | 2.117 / 99% of 128 |
| SHARPA | 23 | 61 | 18 in 20.4 s (dropped) | `clean/sharpa_gen23_13goals.mp4`: 13 goals, 0.1-14.8 s | `stills/sharpa_gen23_still.png` (6.13 s) | `extended/sharpa_gen23_ep061_18goals_full.mp4` | 2.586 / 77% of 128 |
| Allegro | 23 | 48 | 6 in 11.5 s (dropped) | `clean/allegro_gen23_6goals.mp4`: 6 goals, 0.5-8.6 s | `stills/allegro_gen23_still.png` (4.43 s) | `extended/allegro_gen23_ep048_6goals_full.mp4` | 1.594 / 94% of 128 |
| Tesollo DG-5F | 25 | 88 | 4 in 9.5 s (dropped) | `clean/tesollo_gen25_4goals.mp4`: 4 goals, 1.9-9.47 s | `stills/tesollo_gen25_still.png` (6.2 s) | `extended/tesollo_gen25_ep088_4goals_full.mp4` | 0.672 / 55% of 128 |
| LEAP | 25 | 78 | 4 in 13.3 s (dropped) | `clean/leap_gen25_4goals.mp4`: 4 goals, 0.0-13.3 s | `stills/leap_gen25_still.png` (2.1 s) | `extended/leap_gen25_ep078_4goals_full.mp4` | 0.773 / 62% of 128 |
| XHand | 23 | 46 | 2 in 18.1 s (dropped) | `clean/xhand_gen23_2goals.mp4`: 2 goals, 8.5-18.1 s | `stills/xhand_gen23_still.png` (9.9 s) | `extended/xhand_gen23_ep046_2goals_full.mp4` | 0.364 / 33% of 129 |
| Dex3-1 | 25 | 127 | 2 in 12.5 s (dropped) | `clean/dex3_gen25_2goals.mp4`: 2 goals, 3.7-12.47 s | `stills/dex3_gen25_still.png` (9.27 s) | `extended/dex3_gen25_ep127_2goals_full.mp4` | 0.117 / 11% of 256 |

- `clean/<hand>_gen<G>_<N>goals.mp4`: the trimmed clip. It starts 1 s before the pen leaves the table and ends 1 s after
  the last goal within a 15 s window. N counts only the goals inside the clip. Clean, with no text.
- `captioned/<hand>_gen<G>_<N>goals.mp4`: the same clip with a small caption: the hand name, "zero-shot", and a
  running goal counter.
- `stills/<hand>_gen<G>_still.png`: a 1920x1080 frame taken 2 frames before the clip's middle goal, with the pen on its
  ghost.
- `extended/<hand>_gen<G>_ep<E>_<goals>goals_full.mp4`: the whole episode, clean, for Fig. 5's extended rollouts.
  The `_filmstrip.png` beside it shows 8 evenly spaced frames. A green border marks a goal reached within 1/3 s of
  that frame, and the timeline below has a tick per goal.
- `all8_grid.mp4`: a 2 x 4 montage of the trimmed clips (square centre crops), labelled with the hand name and a goal
  counter. Shorter clips hold their last frame.
- `colour_check/`: `<hand>_colour_check.png` (vendor colours), `fig1_angle_match.png` (camera) and
  `camera_contact_sheet.png` (the earlier A/B/C angle candidates, Wuji only, superseded by the Fig. 1 angle).
- `picks_resolved.json`: everything in the table, machine-readable.
- `no_goal/`: the same set (`clean/`, `captioned/`, `stills/`, `extended/`, `all8_grid.mp4`) re-rendered with the
  goal ghost hidden, so only the hand, pen, table and scene show. The camera and frames are identical. The captioned
  copies keep the goal counter.
- `preview/`: the first quick set (earlier camera: hand-frame azimuth, table far below). Kept for reference.

**Honest notes:**
- Dex3 reaches a goal in about 11% of deterministic episodes (gen 25; 7% sampled at gen 23). Its clip is a rare
  success.
- XHand reaches at most 2 goals.
- Every episode ends when the pen is dropped (the task's termination), so the full-length videos end with the drop.

## Regenerate

All the scripts are in `experiments/04dec_zero_shot_videos/`:

    # 1. record (Isaac, physics only; about 1-2 min per hand and generation)
    GENS="23 25" experiments/04dec_zero_shot_videos/record_all.sh      # or: sbatch --export=ALL,GENS=25 .../record.sub
    # 2. pick the episodes -> picks.json, and the npz list
    python3 experiments/04dec_zero_shot_videos/pick.py
    # 3. render (Blender; one Slurm job per hand)
    python3 experiments/04dec_zero_shot_videos/make_render_urdfs.py
    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/final_picks.py   # clip windows -> picks_final.json
    # per hand: the clip window (frames_clip/) and the whole episode (frames/); add --no-goal for frames*_nogoal/
    sbatch --export=ALL,NPZS=<npz>,OUTROOT=frames_clip,EXTRA="--start <s> --end <e>" experiments/04dec_zero_shot_videos/render.sub
    sbatch --export=ALL,NPZS=<npz>,OUTROOT=frames experiments/04dec_zero_shot_videos/render.sub
    # 4. cut the clips, stills, filmstrips and grid (no_goal: --picks picks_final_nogoal.json --out .../videos/no_goal)
    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/compose.py --final --picks experiments/04dec_zero_shot_videos/picks_final.json
    python3 experiments/04dec_zero_shot_videos/readme.py
