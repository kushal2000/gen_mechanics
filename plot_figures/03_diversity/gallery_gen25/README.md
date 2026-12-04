# Design gallery, v15 MAP-Elites gen 25

Photoreal renders of evolved hand designs from `debug_outputs/coevolve/v15/evo_xsec/gen_0025` (4,096 designs; 4 Dec 2026), for the paper and website.

| File | Contents |
|---|---|
| `contact_sheet_gallery.png` / `.pdf` | 24 diverse designs (6 per row), captioned with fingers, motors and goals/episode |
| `contact_sheet_top_per_finger_count.png` / `.pdf` | the best design at each finger count, 2 to 6 |
| `renders/<id>.png` | 2000 × 2000 transparent renders (product look), one per design in either list |
| `renders_table/<id>.png` | the five per-finger-count bests resting on a black T-slot table, with warm light and f/4 depth of field (website hero shots) |
| `data/gallery.csv` | the 24 gallery designs: `id`, `motors`, `fingers`, `goals_per_episode`, `episodes`, `niche` (MAP-Elites cell), `selection`, `urdf`, `render` |
| `data/top_per_finger_count.csv` | the best design per finger count (2–6), with the same columns |
| `data/captions_*.csv` | the contact-sheet captions |
| `urdfs/<id>/` | URDF + palm mesh + spec + design JSON of each design |

## Selection

**Top per finger count:** the highest goals/episode among all 4,096 designs with that many fingers. These five are also frontier corners, so they match the default insets in `01_splash/pareto_frontier_insets/`.

**Gallery (24):** per finger count, a quota of 2 → 3, 3 → 5, 4 → 5, 5 → 5 and 6 → 6 designs.
- **Candidate pool:** the top 40% of designs with that finger count, keeping only those with ≥ 1 goal/episode.
- **Pick order:** a greedy farthest-point pick starts from the best design. Each next design is the one whose niche differs most from those already picked: Hamming distance over the niche tokens (digit identity, spread, prehension, size, base type), plus a small motor-count term. Goals/episode breaks ties.

The gallery therefore shows designs that perform well and are spread across the niche axes. It is not a top-24 list.

## Look

Blender Cycles via `plot_figures/_tools/render_hands.py` (product look; `plot_figures/_tools/blender_look.py` defines it):
- **Hand pose:** palm-up, flexion joints at 0.3 of their range.
- **Camera:** a fixed 3/4 view (50° elevation, −35° azimuth in the palm frame).
- **Lighting:** a soft studio HDRI for reflections, a warm key light, an overhead softbox and a rim light, and a contact shadow on a transparent background.
- **Colours:** links take the colour of the joint that moves them: flexion steel blue, abduction terracotta, roll sage green. The palm is anodised aluminium, and dark axles mark every joint.

## Regenerate

```bash
.venv_isaacsim/bin/python experiments/04dec_hand_renders/make_assets.py --gen <G> --table-heroes   # -> gallery_gen<G>/
python3 plot_figures/_tools/render_hands.py <urdf folders> --out <dir> [--look product|table|white]   # any other designs
```
