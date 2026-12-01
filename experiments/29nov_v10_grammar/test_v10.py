"""v10 grammar smoke (29 Nov 2026): generation success / time per cell, the share of new features, every operator's
valid children, and a few builds."""
import json, sys, time, tempfile
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np
from hand_sampler.grammar import v3
v3.configure("v10")
from hand_sampler.grammar import v3_ops
from coevolution.evolution import descriptors_v3 as d3
cells = json.loads((R / "debug_outputs/coevolve/v9/feasible_cells.json").read_text())["cells"]
rng = np.random.default_rng(0)
pick = [cells[int(i)] for i in rng.integers(len(cells), size=120)]
t0 = time.time(); hands = []; fail = Counter()
for k, c in enumerate(pick):
    h = v3.random_hand_in_cell(np.random.default_rng(k), c)
    if h is None:
        fail[c.split("_")[0] + "_" + c.split("_")[3]] += 1
    else:
        hands.append(h)
dt = time.time() - t0
kinds = Counter(v3.kind_of(f, j) for h in hands for f in h.fingers for j in f.joints)
lens = Counter(j.length for h in hands for f in h.fingers for j in f.joints)
fac15 = np.mean([f.facing % 30 == 15 for h in hands for f in h.fingers])
roll15 = np.mean([v3.roll_of(f) % 30 == 15 for h in hands for f in h.fingers])
print(f"generated {len(hands)}/{len(pick)} in {dt:.1f} s ({dt / len(pick) * 1000:.0f} ms a cell); failures by fingers_base: {dict(fail)}")
print(f"kinds {dict(kinds)}; links {dict(sorted(lens.items()))}; facings on 15 not 30: {fac15:.0%}; rolls on 15: {roll15:.0%}")
print("all valid:", all(v3.valid(h) for h in hands), "| all in their cell:", all(d3.cell(v3.design_features(h)) == c for h, c in zip(hands, [c for c in pick])) if len(hands) == len(pick) else "(skip)")
ops = Counter(); okc = Counter()
for k, h in enumerate(hands[:60]):
    for op in v3_ops.OPERATORS:
        res = v3_ops.apply_operator(h, op.name, np.random.default_rng(k))
        ops[op.name] += 1
        if res is not None:
            okc[op.name] += 1
            assert v3.valid(res[0], mutant=True), (op.name, v3.violations(res[0], v3.MUTANT_SLACK_DEG, v3.MUTANT_BASE_DISTANCE_MM))
print("operators with a valid child (of 60 parents):", {o: okc[o] for o in ops})
muts = [v3_ops.mutate(h, np.random.default_rng(99 + k)) for k, h in enumerate(hands)]
print("mutate():", sum(m is not None for m in muts), "of", len(hands), "| operators used", dict(Counter(m[1] for m in muts if m)))
with tempfile.TemporaryDirectory() as td:
    for k, h in enumerate(hands[:4]):
        row = v3.build(h, f"t{k}", Path(td) / f"t{k}")
        spec = json.loads((Path(td) / f"t{k}" / f"t{k}.spec.json").read_text())
        print("built", row["name"], row["joints"], "joints, rules", spec["rules"], "| URDF cell == design cell:",
              d3.cell(d3.features(str(Path(td) / f"t{k}" / f"t{k}.spec.json"))) == d3.cell(v3.design_features(h)))
