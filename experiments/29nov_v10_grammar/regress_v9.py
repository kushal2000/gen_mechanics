"""v9 regression fingerprint (29 Nov 2026): the v9 generator's and operators' outputs for fixed seeds, so the v10 edits
to hand_sampler/grammar/v3.py / v3_ops.py are proven not to change v9 (v12 / v13 import them every generation).

    .venv_isaacsim/bin/python experiments/29nov_v10_grammar/regress_v9.py --out before.json   (then --out after.json; diff)
"""
import argparse, hashlib, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np
from hand_sampler.grammar import v3
v3.configure("v9")
from hand_sampler.grammar import v3_ops
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=160)
a = ap.parse_args()
cells = json.loads((R / "debug_outputs/coevolve/v9/feasible_cells.json").read_text())["cells"]
rng = np.random.default_rng(0)
pick = [cells[int(i)] for i in rng.integers(len(cells), size=a.n)]
out = {"gen": [], "mut": [], "valid": [], "feat": []}
hands = []
for k, c in enumerate(pick):
    h = v3.random_hand_in_cell(np.random.default_rng(1000 + k), c)
    d = None if h is None else v3.hand_to_dict(h)
    out["gen"].append(hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest())
    if h is not None:
        hands.append(h)
        out["feat"].append(json.dumps(v3.design_features(h), sort_keys=True))
for k, h in enumerate(hands):
    for t in range(3):
        res = v3_ops.mutate(h, np.random.default_rng(5000 + 7 * k + t))
        d = None if res is None else (v3.hand_to_dict(res[0]), res[1], str(res[2]))
        out["mut"].append(hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest())
        if res is not None:
            out["valid"].append([v3.valid(res[0]), v3.valid(res[0], mutant=True), v3.violations(res[0])])
Path(a.out).write_text(json.dumps(out))
print(f"{len(hands)} hands, {len(out['mut'])} mutations -> {a.out}")
