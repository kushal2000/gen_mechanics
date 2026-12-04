# Pareto-frontier growth across generations: v14 vs v16

![](frontier_growth.gif)

One frame per co-evolution generation (1.02 B env steps each). Each panel shows the 5 best designs at every motor
count (each design's own goals / episode while training that generation's shared policy), the current Pareto frontier
(best design with at most M motors, smoothed) and every earlier generation's frontier as a faint line. v16 is still
running; its panel holds its latest scored generation (marked "latest").

- `frontier_growth.mp4` / `frontier_growth.gif`: the animation (3 frames / s); `frontier_growth_final.png`: last frame.
- `data/frontier_by_gen.csv`: run, gen, design id, motors, fingers, goals / episode for every plotted point.
- `animate.py`: renders everything from the CSV (numpy, scipy, matplotlib, pillow, opencv).
- `build_data.py`: rebuilds the CSV from `debug_outputs/coevolve/{v14/k5_allf, v16/evo_shell_motor}` (run from the repo root).

The frontier rises first at the many-motor end and its drop moves toward fewer motors generation by generation:
the shared policy masters hands with more fingers / motors first (5-6 fingers reach 10 goals / episode around gen 12 in
v14, 4 fingers at gen 13, 3 fingers at gen 16; 2 fingers never pass ~2.6).
