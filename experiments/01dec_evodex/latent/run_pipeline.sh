#!/bin/bash
# Dataset -> latent model training -> tests with the trained model (1 Dec 2026). Local GPU, one heavy process.
set -u
cd /share/portal/kk837/gen_mechanics
P=.venv_isaacsim/bin/python; D=experiments/01dec_evodex/latent; L=$D/make_dataset.log
while ! grep -qE "from archives\)" $L; do
  grep -q Traceback $L && { echo "dataset failed"; exit 1; }
  pgrep -u $USER -f "latent/make_dataset.py --n" >/dev/null || { grep -qE "from archives\)" $L || { echo "dataset died"; exit 1; }; }
  sleep 10
done
echo "[pipeline] dataset done: $(tail -1 $L)"
$P -u $D/train_latent.py --data debug_outputs/coevolve/evodex/latent/designs_200k.npz --out debug_outputs/coevolve/evodex/latent/space_200k \
  --epochs 50 --micro 200 --accum 8 --workers 3 --eval-every 5 2>&1 | grep --line-buffered -v "Warn\|warn" > $D/train_latent.log
echo "[pipeline] training exit $?: $(tail -1 $D/train_latent.log)"
$P $D/test_latent.py --model debug_outputs/coevolve/evodex/latent/space_200k/model.pt 2>&1 | grep -v "Warn\|warn" | grep "test\|passed\|Error\|Traceback\|evodex\]" > $D/test_latent.log
echo "[pipeline] tests: $(tail -1 $D/test_latent.log)"
