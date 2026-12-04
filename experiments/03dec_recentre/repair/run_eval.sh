#!/bin/bash
# Shared local-GPU eval for the 3 Dec per-hand repair agents: waits for one of 3 GPU slots (flock), then runs
# zero_shot_multi.py.   bash experiments/03dec_recentre/repair/run_eval.sh <results.json> <log.txt> <envs> "<policies>" <spec.json> [spec.json ...]
# e.g. ... run_eval.sh debug_outputs/recentre_03dec/repair/leap/r1.json debug_outputs/recentre_03dec/repair/leap/r1.log 100 "v16/evo_shell_motor:18" a.spec.json b.spec.json
set -uo pipefail
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
RES=$1; LOG=$2; ENVS=$3; POL=$4; shift 4
L=/share/portal/kk837/gen_mechanics/debug_outputs/recentre_03dec/repair/.gpu_slot
while true; do
  for s in 0 1 2; do
    exec {fd}>"$L$s"
    if flock -n $fd; then
      echo "[run_eval] slot $s $(date +%H:%M:%S)" >&2
      .venv_isaacsim/bin/python experiments/30nov_evals/zero_shot_multi.py --hands "$@" --policies $POL --envs $ENVS --results "$RES" > "$LOG" 2>&1
      rc=$?; grep -a "goals/ep" "$LOG"; echo "[run_eval] done rc=$rc $(date +%H:%M:%S)" >&2; exit $rc
    fi
    exec {fd}>&-
  done
  sleep 20
done
