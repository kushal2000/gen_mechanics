# Fig. 5, panel 3: qualitative extended rollouts (pointer only)

Nothing is rendered for Fig. 5. The panel reuses the zero-shot renders made for Fig. 1 (ours, v15 MAP-Elites `v15/evo_xsec`, on the cal2 calibrated hands, sampled actions; see `plot_figures/01_splash/README.md` for the generation and render settings).

- Clips: `plot_figures/01_splash/zero_shot/videos/<hand>_colour_epNN_<K>goals.mp4`
- Full-length episodes and filmstrip PNGs: `plot_figures/01_splash/zero_shot/videos/extended/`
- Inventory of every asset found: `assets.csv` (this folder; `goals` parsed from the file name).

**Status when this file was built:** 4 assets, 0 of them in `videos/extended/`. The extended renders had not landed yet; re-run `_build/build_qualitative.py` (or `_build/build_all.sh`).

## Which asset to use per hand

Rule: prefer an `extended/` filmstrip (static figure) of the episode with the most goals; else the extended video; else the longest-goal clip. Goals are zero-shot, so a 'good' episode here is a few goals, not 50.

| Hand | Recommended asset | Goals | Other assets |
|---|---|---|---|
| Wuji | `plot_figures/01_splash/zero_shot/videos/wuji2_colour_ep01_7goals.mp4` | 7 | 2 |
| Allegro | `plot_figures/01_splash/zero_shot/videos/allegro_colour_ep01_4goals.mp4` | 4 | 0 |
| LEAP | (none yet) | | |
| XHand | (none yet) | | |
| Tesollo | (none yet) | | |
| Dex3 | (none yet) | | |
| Shadow | (none yet) | | |
| SHARPA | (none yet) | | |
