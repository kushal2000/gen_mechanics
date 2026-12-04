# Fig. 2 first draft (4 Dec 2026)

`fig2_draft.png` (300 dpi) and `fig2_draft.pdf` are a first draft of the method pipeline, built only from real assets
of the v15 MAP-Elites run (`plot_figures/data/v15/ours_map_elites/`). The layout follows
`CoEvolve_Overleaf/figures/fig2_method_pipeline.png`. The draft is meant to be clear for Vatsal to work from, not
polished.

## What each panel shows

| panel | content (all real) |
|---|---|
| Current design population | gen 24's best 3-, 4- and 5-finger hands, with their goals/ep |
| One token per finger | the worked-example parent's value-net tokens: 4 fingers x 61 numbers (`tokens/<id>.json`) |
| Transformer policy | a schematic box |
| Fit value function | gen 24's V(d) against actual goals/ep for all 4,096 trained designs, with Spearman (in-sample) |
| Mutate | the parent `g0024r05_082762` (45.9 goals/ep) and 4 of its 10 round-1 children: add finger, skew, remove finger, base type |
| Score with V(d) | the logged V(d) of all 10 children (green = admitted, grey = rejected), with each child's cell admission bar |
| Select | the same 4 children: 2 admitted (framed green), 2 rejected (faded) |
| Next design population | gen 25's best 3-, 4- and 5-finger hands |
| Bottom strip | the ancestry of gen 25's best 4-finger hand, from its gen-0 seed through every archive member to gen 25 (34 mutations), with goals/ep when each was first trained |

## Hand pictures

The hand pictures are in `renders/<id>.png`. They were made by `render_cpu.py`, which uses the shared Blender look
(`plot_figures/_tools/blender_look.py`):
- 'product' look: transparent background, jointkind colours (flexion blue, abduction red), 'fast' preset, 560 px;
- forced onto the CPU (OpenImageDenoise, 6 threads), so no GPU allocation is needed;
- about 30 to 60 s per hand on a busy node.

The hands rendered are listed in `render_list_1.txt` and `render_list_2.txt`.

## Regenerate

From the repo root:

    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/02_method/fig2_draft/render_cpu.py plot_figures/02_method/fig2_draft/render_list_1.txt plot_figures/02_method/fig2_draft/renders
    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/02_method/fig2_draft/render_cpu.py plot_figures/02_method/fig2_draft/render_list_2.txt plot_figures/02_method/fig2_draft/renders
    .venv_isaacsim/bin/python plot_figures/02_method/fig2_draft/plot.py

## Caveats

- None of the 4 children admitted in round 1 survived to gen 25's archive; later rounds or the turnover cap displaced
  them. So none has an actual goals/ep.
- The value-function scatter is in-sample. At gen 24 it under-predicts the strong hands (see the data README's note on
  fit quality).
- The fonts and spacing are a draft.
