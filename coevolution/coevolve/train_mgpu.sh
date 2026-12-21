#!/bin/bash
# One co-evolution generation's training over GPUS ranks with torchrun (17 Dec 2026; promoted from
# experiments/01dec_v16/olympics_mgpu_shell.sub with the same overrides): NUM_ENVS total (NUM_ENVS / GPUS per rank, 6 SAPG
# blocks per rank), GLOBAL_MINIBATCH split over the ranks, each rank in RUN_DIR/rank_<r>; the v16 env
# (GenMech-InHandOlympics-Coevolve-v0: all-fingers gate + finger shells; ALLF_* from the environment). run_gen.sh sets
# everything below; AGENT is an entry point of coevolution/coevolve/train.py.
#   required: TASKS HAND RUN_NAME LOG_GROUP AGENT   optional: GPUS NUM_ENVS GLOBAL_MINIBATCH EPOCHS SEED GAMMA PEN_SHAPE
#   FINGER_RESET KEYPOINT EXTRA_HYDRA CHECKPOINT CHECKPOINT_MODE WANDB WANDB_PROJECT WANDB_ENTITY WANDB_GROUP WANDB_NAME
#   VIEWER_INTERVAL VIEWER_LEN
set -euo pipefail
GPUS="${GPUS:-2}"; GLOBAL_MINIBATCH="${GLOBAL_MINIBATCH:-32768}"
cd /share/portal/kk837/gen_mechanics
export OMNI_KIT_ACCEPT_EULA=YES
NUM_ENVS="${NUM_ENVS:-49152}" EPOCHS="${EPOCHS:-1302}" SEED="${SEED:-100}" GAMMA="${GAMMA:-0.99}"
FINGER_RESET="${FINGER_RESET:-1.0}" KEYPOINT="${KEYPOINT:-best_so_far}" PEN_SHAPE="${PEN_SHAPE:-box}"
AGENT="${AGENT:-rl_games_joint_transformer_cfg_entry_point}"
# The symmetric v16 agent: its YAML already has no central value; v16 also pinned these two on the command line.
SYM=()
[[ "$AGENT" == *asym* ]] || SYM=(agent.params.config.central_value_config=null agent.params.network.separate=false)
if (( ${#RUN_NAME} + 16 > 128 )); then
    echo "[train_mgpu] run name is ${#RUN_NAME} characters; wandb allows 112 before its timestamp: $RUN_NAME"; exit 1
fi
EXTRA=(); [[ -n "${EXTRA_HYDRA:-}" ]] && read -r -a EXTRA <<< "$EXTRA_HYDRA"
CKPT=(); [[ -n "${CHECKPOINT:-}" ]] && CKPT=(--checkpoint "$CHECKPOINT" --checkpoint_load_mode "${CHECKPOINT_MODE:-weights}")
RUN_DIR="debug_outputs/train_logs/${LOG_GROUP}/${RUN_NAME}"
mkdir -p "$RUN_DIR"
WANDB_ARGS=()
if [[ "${WANDB:-1}" == 1 ]]; then
    WANDB_ARGS=(--wandb_activate --wandb_project "${WANDB_PROJECT:-coevolve}" --wandb_entity "${WANDB_ENTITY:-kk837}"
                --wandb_group "${WANDB_GROUP:-$RUN_NAME}" --wandb_name "${WANDB_NAME:-$RUN_NAME}")
fi
export WANDB_DIR="$RUN_DIR"
echo "[train_mgpu] node $(hostname)  run $RUN_DIR  agent $AGENT  $GPUS GPUs x $((NUM_ENVS / GPUS)) envs"
ARGS_FILE="$RUN_DIR/args.txt"
{ for a in .venv_isaacsim/bin/python -u coevolution/coevolve/train.py \
    --task GenMech-InHandOlympics-Coevolve-v0 --agent "$AGENT" --headless \
    "${WANDB_ARGS[@]}" ${CKPT[@]+"${CKPT[@]}"} \
    --capture_viewer --capture_viewer_len "${VIEWER_LEN:-600}" --capture_viewer_interval "${VIEWER_INTERVAL:-20000}" \
    "env.task.names=[$TASKS]" \
    "env.reset.finger_pos_fraction=$FINGER_RESET" \
    "env.reward.keypoint_reward=$KEYPOINT" \
    "env.pen.shape=$PEN_SHAPE" \
    "env.hand.robot_spec=$HAND" \
    "env.scene.num_envs=$((NUM_ENVS / GPUS))" \
    "agent.params.seed=$SEED" \
    "agent.params.config.name=$RUN_NAME" "agent.params.config.full_experiment_name=$RUN_NAME" \
    agent.params.config.multi_gpu=true agent.params.config.mixed_precision=true \
    ${SYM[@]+"${SYM[@]}"} \
    "agent.params.config.gamma=$GAMMA" \
    agent.params.config.horizon_length=16 \
    "agent.params.config.expl_coef_block_size=$((NUM_ENVS / GPUS / 6))" \
    "agent.params.config.max_epochs=$EPOCHS" \
    agent.params.config.save_frequency=100 agent.params.config.save_best_after=0 \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    "agent.params.config.minibatch_size=$((GLOBAL_MINIBATCH / GPUS))" \
    "hydra.run.dir=RANKDIR"; do printf '%s\n' "$a"; done; } > "$ARGS_FILE"
export ARGS_FILE RUN_DIR ALLF_ON="${ALLF_ON:-1}" ALLF_DIST="${ALLF_DIST:-0.02}" ALLF_WINDOW="${ALLF_WINDOW:-1.0}" ALLF_GUIDE="${ALLF_GUIDE:-0}"
exec .venv_isaacsim/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
    --no-python bash coevolution/coevolve/rank.sh
