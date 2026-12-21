#!/bin/bash
# Promoted 17 Dec 2026 from experiments/28nov_v12/rank.sh (unchanged apart from imports) for the general co-evolution driver, coevolution/coevolve/.
# One rank of a multi-GPU olympics training (28 Nov 2026): torchrun runs this once per GPU. olympics_mgpu.sub writes the
# full command, one argument per line, to $ARGS_FILE with the token RANKDIR where this rank's run dir goes; LOCAL_RANK only
# exists inside the process torchrun spawns, so the substitution happens here (as experiments/_shared/scaling_laws/run_rank.sh).
set -euo pipefail
cd /share/portal/kk837/gen_mechanics
# NCCL between the GPUs (the user, 28 Nov): rl_games (a2c_common.py:110-115) initialises NCCL only when MASTER_ADDR and
# MASTER_PORT are set -- torchrun sets both -- and otherwise falls back to gloo over local TCP. Refuse to start without them.
: "${MASTER_ADDR:?no MASTER_ADDR: launch through torchrun so rl_games uses NCCL, not gloo}"
: "${MASTER_PORT:?no MASTER_PORT: launch through torchrun so rl_games uses NCCL, not gloo}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
mapfile -t ARGS < "$ARGS_FILE"
ARGS=("${ARGS[@]//RANKDIR/$RUN_DIR/rank_$LOCAL_RANK}")
exec "${ARGS[@]}"
