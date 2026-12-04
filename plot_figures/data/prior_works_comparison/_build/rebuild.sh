#!/bin/bash
#SBATCH --job-name=FIG4_rebuild
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16000
#SBATCH --time=0:30:00
#SBATCH --partition=portal
#SBATCH --output=/share/portal/kk837/gen_mechanics/plot_figures/data/prior_works_comparison/_build/evals/logs/%x-%j.log
# Fig. 4: rebuild every CSV, the design folders and the draft plots from whatever generations / re-evaluations exist.
# Run directly (bash .../rebuild.sh) or after the eval array: sbatch --dependency=afterany:<array job> .../rebuild.sh
set -euo pipefail
cd /share/portal/kk837/gen_mechanics
P=.venv_isaacsim/bin/python
nice -n 10 $P plot_figures/data/prior_works_comparison/_build/build_data.py
nice -n 10 $P plot_figures/04_priorWorksComparison/prior_works/plot.py
