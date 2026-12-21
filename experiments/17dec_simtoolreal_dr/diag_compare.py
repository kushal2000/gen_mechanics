"""Critic diagnosis (17 Dec 2026): early-epoch reward terms of the T1_diag_* scratch arms against v16 as-is (A) and the
asymmetric-critic arm (B) of the quick test. Epoch windows 1-10 and 11-16 (a 40-50 epoch run flushes its tensorboard only to ~epoch 16-24); approach / keypoint / all-fingers gate share
are what separated A from B from the first update.

    .venv_isaacsim/bin/python experiments/17dec_simtoolreal_dr/diag_compare.py [arm dirs under train_logs/coevolve ...]
"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TL = "debug_outputs/train_logs/coevolve/"
F = 49152 * 16
TAGS = {"approach": "episode/reward/approach", "keypoint": "episode/reward/keypoint", "gate": "episode/allfingers/gate_share",
        "wrist_pen": "episode/reward/wrist_penalty", "c_loss": "losses/c_loss", "ev": "info/explained_variance"}
runs = {"A v16": "17dec_t1_quick/A_v16", "B critic": "17dec_t1_quick/B_critic"}
for a in (sys.argv[1:] or sorted(p.split("/")[-1] for p in glob.glob(TL + "17dec_t1_diag/*"))):
    runs[a] = a if "/" in a else f"17dec_t1_diag/{a}"
print(f"{'arm':22s}" + "".join(f"{k:>18s}" for k in TAGS) + "   (epochs 1-10 / 11-16)")
for n, r in runs.items():
    fs = sorted(glob.glob(TL + r + "/gen_0000/*/rank_0/*/summaries/events.*"))
    if not fs:
        print(f"{n:22s} (no log)"); continue
    ea = EventAccumulator(fs[0], size_guidance={"scalars": 0}); ea.Reload()
    have = set(ea.Tags()["scalars"])
    row = []
    for k, t in TAGS.items():
        def w(lo, hi):
            v = [s.value for s in ea.Scalars(t) if lo <= s.step / F < hi] if t in have else []
            return sum(v) / len(v) if v else float("nan")
        row.append(f"{w(1, 11):8.4f}/{w(11, 17):8.4f}")
    print(f"{n:22s}" + "".join(f"{x:>18s}" for x in row))
