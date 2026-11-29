#!/bin/bash
# Is the all-fingers gate what slows v12's simulation? (28 Nov 2026) Same node, same GPU, one after the other: the plain
# olympics env vs the all-fingers env, 1 GPU, 24576 envs, v12's gen-0 hands, 60 epochs, v12's env / network settings.
set -uo pipefail
cd /share/portal/kk837/gen_mechanics
MAN=debug_outputs/coevolve/v12/k5_allf/gen_0000/manifest.json
source <(sed -n '/^OBS=/,/^LEARN=/p' experiments/28nov_all_fingers/run_trial.sh)
for arm in plain gate; do
  SUB=experiments/oct_2026_experiments/12oct_inhand_olympics/olympics_sapg_mlp.sub
  [ $arm = gate ] && SUB=experiments/28nov_all_fingers/olympics_allfingers.sub
  rm -rf debug_outputs/train_logs/28nov_bench_gate/$arm
  env ALLF_ON=1 ALLF_DIST=0.02 ALLF_WINDOW=1 ALLF_GUIDE=0 TASKS=pen_repose PEN_SHAPE=box ARCH=transformer NUM_ENVS=24576 SEED=100 GAMMA=0.99 \
      FINGER_RESET=1.0 KEYPOINT=best_so_far HAND="multi:template:$MAN" HAND_TAG=evo RUN_TAG="bench_$arm" \
      LOG_GROUP="28nov_bench_gate/$arm" EPOCHS=60 EXTRA_HYDRA="$ENV $NET $LEARN" WANDB=0 VIEWER_INTERVAL=100000000 VIEWER_LEN=10 \
      bash $SUB > experiments/28nov_v12/bench_$arm.log 2>&1
  grep -a "Play time\|Update time\|Time to train epoch" experiments/28nov_v12/bench_$arm.log | tail -60 | \
    awk -v a=$arm '/Play/{p+=$4;np++} /Update/{u+=$4;nu++} /Time to train/{t+=$6;nt++} END {printf "[bench] %s: play %.2f s, update %.2f s, epoch %.2f s (last 20 epochs)\n", a, p/np, u/nu, t/nt}'
done
