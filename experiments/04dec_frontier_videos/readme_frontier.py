"""Write plot_figures/01_splash/pareto_frontier_insets/videos/README.md from picks_gen<G>.json + picks_resolved.json.

    python3 experiments/04dec_frontier_videos/readme_frontier.py --gen 25
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
V = REPO / "plot_figures/01_splash/pareto_frontier_insets/videos"
ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, required=True)
ap.add_argument("--pen", default="#C40F1E"); a = ap.parse_args(); PEN = a.pen
picks = {p["hand"]: p for p in json.loads((HERE / f"picks_gen{a.gen}.json").read_text())}
res = {r["hand"]: r for r in json.loads((V / "picks_resolved.json").read_text())}
spf = [r[k] for r in res.values() for k in ("s_per_frame", "s_per_frame_clip") if r.get(k)]
rows = []
for h, p in sorted(picks.items(), key=lambda kv: kv[1]["motors"]):
    r = res.get(h, {}); b = p["base_rate"]
    rows.append(f"| {p['fingers']} | {p['motors']} | `{h}` | {'yes' if p['shown'] else ''} | {p['label']:.2f} | "
                f"{b['goals_per_episode']:.2f} ({b['share_with_goal']:.0%} ≥ 1 goal) | "
                f"{r.get('episode', '?')}: {r.get('goals_in_episode', '?')} goals in {r.get('episode_s', '?')} s "
                f"({r.get('ended', '?')}) | `{r.get('clip', '?')}` ({r.get('clip_goals', '?')} goals, "
                f"{r.get('clip_start_s', '?')}-{r.get('clip_end_s', '?')} s) | `{r.get('full', '?')}` |")
txt = f"""# Pareto-frontier designs doing pen reposing (videos)

The frontier corners of Fig. 1's frontier plot (`../data/insets.csv`, `../data/frontier.csv` with is_corner = 1):
each corner is the design that sets a new best goals/episode at its motor count. They come from **ours**, v15
MAP-Elites (`debug_outputs/coevolve/v15/evo_xsec`), generation {a.gen}. Each video shows the design controlled by the
**gen-{a.gen} policy**, the policy these designs were trained with. It is in-distribution, not zero-shot.

**Env:** the v15 training env.
- The training hydra config of gen {a.gen}, with the **all-fingers rule on**: every finger must be within 2 cm of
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
- The pen is a deeper crimson, {PEN}: still the red pen of the zero-shot videos (#E62E1F there), but with less
  orange in it. The goal ghost (translucent green) keeps the sim's colour.
- The camera is Fig. 1's world-frame direction (0.30, -0.30, 0.14), with a 38 mm lens. Its target is an EMA (0.08 per
  frame) of the palm/pen midpoint. The distance is fitted so the hand and pen never leave the frame: to the clip
  window for the clips and stills, and to the whole episode for `extended/`.
- The table sits at the sim's height (top at z = 0.40 m).
- Render time: about {sum(spf) / max(len(spf), 1):.1f} s per 1080p frame on one RTX 6000 Ada.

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
palette={{"abd": "#F08A24", "tip": "#E8B020", "palm": "#6A6A72"}})` over `blender_look.PAPER_HEX`.

## Designs (simple -> complex)

| Fingers | Motors | Design | Fig. 1 inset | Training label (goals/ep, sampled) | Deterministic base rate (128 episodes) | Chosen episode | Clip (`clean/`, `captioned/`) | Full episode (`extended/`) |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

## Files

- `clean/<id>_gen{a.gen}_<N>goals.mp4`: the trimmed clip, with no text. It starts 1 s before the pen leaves the
  table and ends 1 s after the last goal within 15 s. N counts only the goals inside the clip.
- `captioned/<same>.mp4`: the same clip with a small caption: "N fingers · M motors · X goals/ep" (X = the design's
  training label) and a running goal counter.
- `stills/<id>_gen{a.gen}_still.png`: 1920x1080, 2 frames before the clip's middle goal.
- `extended/<id>_gen{a.gen}_ep<E>_<goals>goals_full.mp4` + `_filmstrip.png`: the whole episode (8 evenly spaced
  frames; a green border marks a goal within 1/3 s, and the timeline has a tick per goal).
- `frontier_grid.mp4`: all corners in a montage ordered by motor count, simple -> complex (2 x 5).
  `frontier_insets_grid.mp4`: only Fig. 1's 6 insets (2 x 3). Shorter clips hold their last frame.
- `no_goal/`: the same set with the goal ghost hidden (same camera and frames). The captioned copies keep the counter.
- `check/`: the stills shown before the full render.
- `picks_resolved.json`: the table above, machine-readable.

## Regenerate (e.g. gen 29)

Scripts are in `experiments/04dec_frontier_videos/`, and the renderer and composer in
`experiments/04dec_zero_shot_videos/`. Intermediates go to `experiments/04dec_zero_shot_videos/{{replays,frames}}_frontier*/`
(gitignored).

    # the corners: Fig. 1's insets package if data/GENERATION names the gen, else plot_figures/03_diversity/v15_frontier_gen<G>/
    #   (plot_figures/_tools/make_frontier.py v15/evo_xsec v15 <G>)
    python3 experiments/04dec_frontier_videos/corners.py --gen 29
    GEN=29 experiments/04dec_frontier_videos/record_frontier.sh           # or one Slurm job per design: record.sub
    .venv_isaacsim/bin/python experiments/04dec_frontier_videos/pick_frontier.py --gen 29
    GEN=29 experiments/04dec_frontier_videos/render_all.sh                # Slurm: clip, no-goal clip, full, no-goal full
    GEN=29 experiments/04dec_frontier_videos/compose_all.sh               # mp4s, stills, filmstrips, grids
    python3 experiments/04dec_frontier_videos/readme_frontier.py --gen 29
"""
(V / "README.md").write_text(txt)
print(V / "README.md")
