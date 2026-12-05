#!/bin/bash
# Compose every finished render into plot_figures/01_splash/pareto_frontier_insets/videos/ (and no_goal/).
#   GEN=25 [WHAT=clip|full|clip,full] experiments/04dec_frontier_videos/compose_all.sh
# Clips + grids need every corner's clip render; WHAT=full composes whichever whole-episode renders are done.
cd /share/portal/kk837/gen_mechanics
TREE= experiments/04dec_frontier_videos/compose_tree.sh
TREE=nogoal experiments/04dec_frontier_videos/compose_tree.sh
