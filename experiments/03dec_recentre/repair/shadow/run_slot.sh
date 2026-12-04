#!/bin/bash
# Shadow repair: run one Kit command inside the shared 3-slot GPU queue (same flock files as repair/run_eval.sh).
#   bash run_slot.sh <log> <python args...>
set -uo pipefail
cd /share/portal/kk837/gen_mechanics; export OMNI_KIT_ACCEPT_EULA=YES
LOG=$1; shift
L=/share/portal/kk837/gen_mechanics/debug_outputs/recentre_03dec/repair/.gpu_slot
while true; do
  for s in 0 1 2; do
    exec {fd}>"$L$s"
    if flock -n $fd; then
      echo "[run_slot] slot $s $(date +%H:%M:%S)" >&2
      .venv_isaacsim/bin/python "$@" > "$LOG" 2>&1; rc=$?; tail -2 "$LOG"; echo "[run_slot] done rc=$rc $(date +%H:%M:%S)" >&2; exit $rc
    fi
    exec {fd}>&-
  done
  sleep 20
done
