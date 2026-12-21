#!/bin/bash
# One generation of a co-evolution run (17 Dec 2026; promoted from experiments/01dec_v16/coevolve_v16.sub): every setting
# from $RUN/config.json (coevolution/coevolve/driver.py init). Train the generation's sample (train_mgpu.sh) -> `trained`
# -> `next` (labels, value net, K search rounds, the next sample) -> resubmit itself until max_gen ($RUN/MAX_GEN wins).
# Submit with: python -m coevolution.coevolve.driver submit --run <dir>   (it sets the GPUs, memory and job name)
set -euo pipefail
cd /share/portal/kk837/gen_mechanics
export NCCL_P2P_DISABLE=1   # 2 Dec: NCCL start-up hangs killed v15 gen 15 and HoD gen 12
P=.venv_isaacsim/bin/python
D="$P -m coevolution.coevolve.driver"
: "${RUN:?RUN=<run dir>}"
NAME=$(basename "$RUN"); CAMPDIR=$(dirname "$RUN"); CAMP=$(basename "$CAMPDIR")
eval "$($D shell_vars --run "$RUN")"
GD=$RUN/$(printf gen_%04d "$G")
echo "[coevolve] $NAME gen $G on $(hostname) (trained $TRAINED, from ${CKPT}); $GPUS GPUs x $ENVS_PER_GPU envs, ${EPOCHS_PER_GEN:-$EPOCHS_CFG} epochs, agent $AGENT"
if [ "$TRAINED" = 0 ]; then
  echo "[coevolve] $NAME gen $G hydra: $EXTRA_HYDRA_CFG"
  nice -n 10 $P -m coevolution.coevolve.precompute_shell_caps "$GD/manifest.json" "${SLURM_CPUS_PER_TASK:-12}"
  LOG_GROUP="coevolve/$CAMP/$NAME/$(basename "$GD")"
  rm -rf "debug_outputs/train_logs/$LOG_GROUP"                    # a resubmitted iteration trains afresh
  CK_VARS=()
  [ "$CKPT" != "-" ] && CK_VARS=(CHECKPOINT="$CKPT" CHECKPOINT_MODE=weights)
  # GPU_MON=1: sample this job's GPUs' memory every 10 s into $GD/gpu_mem.csv (cost measurements)
  MON=""
  if [ "${GPU_MON:-0}" = 1 ]; then
    nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 10 > "$GD/gpu_mem.csv" 2>&1 &
    MON=$!
  fi
  env TASKS="$TASKS" PEN_SHAPE="$PEN_SHAPE" AGENT="$AGENT" NUM_ENVS=$((ENVS_PER_GPU * GPUS)) SEED="${SEED:-$TRAIN_SEED}" GAMMA=0.99 \
      FINGER_RESET=1.0 KEYPOINT=best_so_far HAND="multi:template:$GD/manifest.json" \
      RUN_NAME="0_${CAMP}_${NAME}_g${G}" LOG_GROUP="$LOG_GROUP" EPOCHS="${EPOCHS_PER_GEN:-$EPOCHS_CFG}" \
      EXTRA_HYDRA="$EXTRA_HYDRA_CFG" WANDB="${WANDB:-$WANDB_CFG}" WANDB_PROJECT="${WANDB_PROJECT:-$WANDB_PROJECT_CFG}" \
      WANDB_NAME="${CAMP}_${NAME}_iter_$G" WANDB_GROUP="${CAMP}_${NAME}" VIEWER_INTERVAL="${VIEWER_INTERVAL:-20000}" VIEWER_LEN=600 \
      ${CK_VARS[@]+"${CK_VARS[@]}"} \
      GPUS=$GPUS GLOBAL_MINIBATCH=$GLOBAL_MINIBATCH ALLF_ON=$ALLF_ON ALLF_DIST=$ALLF_DIST ALLF_WINDOW=$ALLF_WINDOW \
      bash coevolution/coevolve/train_mgpu.sh > "$GD/train.log" 2>&1 || true
  [ -n "$MON" ] && kill "$MON" 2>/dev/null
  grep -q "MAX EPOCHS" "$GD/train.log" || { echo "[coevolve] training did not finish; see $GD/train.log"; tail -20 "$GD/train.log"; exit 1; }
  TRAIN_RUN=$(ls -d "debug_outputs/train_logs/$LOG_GROUP"/*/ | head -1)
  NEW=$(ls -t "$TRAIN_RUN"rank_0/*/nn/last_*_ep_*.pth | head -1)   # rank 0 holds the checkpoint
  cp "$NEW" "$GD/policy.pth"
  $D trained --run "$RUN" --train-run "$TRAIN_RUN" --checkpoint "$GD/policy.pth"
fi
[ "${STOP_AFTER_TRAIN:-0}" = 1 ] && { echo "[coevolve] STOP_AFTER_TRAIN: not proposing the next generation"; exit 0; }
nice -n 10 $D next --run "$RUN"
if (( G + 1 < MAXG )); then
  $D submit --run "$RUN"
else
  echo "[coevolve] $NAME: reached max_gen=$MAXG"
fi
