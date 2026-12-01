"""Numbers for the RND arm write-up: novelty per search round, training-set composition and goals per generation.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/rnd_summary.py > rnd_summary.json

novelty: from the arm log, for each generation's search (gen g builds gen g+1's set), the novelty of the kept population
and of the children after each of the 5 rounds. mix: per training generation, how many of the 4,096 training hands have
each finger count and knuckle type (arms rnd_lpw, mome_cap_lpw, random_cap). train: mean goals per episode on each
arm's own training hands (labels.json), per task, gens 1-11.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CAMP = REPO / "debug_outputs/me_grids/campaign_ptn"
LOG = Path("/data/pulkitag/users/ryanbb/qd_hand_proxy/real_logs/me_arm_rnd_lpw.log")
ARMS = ["rnd_lpw", "mome_cap_lpw", "mome_lpw", "random_cap", "mome_cap", "mome_cap_lp"]

nov, fit = [], []
for line in LOG.read_text().splitlines():
    m = re.search(r"rnd round (\d): novelty kept ([\d.]+), children ([\d.]+)", line)
    if m:
        if m.group(1) == "1":
            nov.append([])
        nov[-1].append([float(m.group(2)), float(m.group(3))])
    m = re.search(r"predictor fit on (\d+) trained hands, error on them ([\d.]+)", line)
    if m:
        fit.append([int(m.group(1)), float(m.group(2))])

mix, train = {}, {}
for a in ARMS:
    mix[a], train[a] = [], []
    for g in range(1, 13):
        man = CAMP / a / f"gen_{g:04d}/manifest.json"
        if man.exists():
            hs = json.loads(man.read_text())["hands"]
            f = Counter(h["niche"].split("_")[0] for h in hs)
            k = Counter(h["niche"].split("_")[3] for h in hs)
            mix[a].append({"gen": g, "fingers": [f.get(f"f{n}", 0) for n in range(2, 7)],
                           "knuckle": [k.get(x, 0) for x in ("kn1dof", "knFA", "knAF")]})
        lab = CAMP / a / f"gen_{g:04d}/labels.json"
        if lab.exists():
            L = json.loads(lab.read_text())
            v = np.nanmean(np.array([L[i][0] for i in L], float), 0)
            train[a].append([g] + [round(float(x), 4) for x in v])

print(json.dumps({"novelty": nov, "fit": fit, "mix": mix, "train": train}))
