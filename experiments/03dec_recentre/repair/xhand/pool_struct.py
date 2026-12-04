"""XHand repair (4 Dec 2026): structure of the v15 g19 / v16 g18 training hands -- fingers per hand, joints per finger,
and the joint-kind sequence per finger (axis in the palm frame at q = 0: F = flex-like (axis in plate, ~perp to link),
A = abduction-like (axis ~ n)). Compared with XHand (thumb 3, index A+2F, mid/ring/pinky 2F).
    .venv_isaacsim/bin/python pool_struct.py [n_hands]"""
import collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leap")); from tok import tokens, R  # noqa: E402
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for run, man in (("v15", "debug_outputs/coevolve/v15/evo_xsec/gen_0019/manifest.json"), ("v16", "debug_outputs/coevolve/v16/evo_shell_motor/gen_0018/manifest.json")):
    hs = random.Random(0).sample(json.loads((R / man).read_text())["hands"], N)
    nf, jpf, seq, nj = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for h in hs:
        s = json.loads((R / h["spec"]).read_text()); X, _ = tokens(R / h["spec"])
        fing = collections.defaultdict(list)
        for k, j in enumerate(s["hand_joint_names"]): fing[j.split("_")[0]].append(k)
        nf[len(fing)] += 1; nj[len(s["hand_joint_names"])] += 1
        for f, ks in fing.items():
            jpf[len(ks)] += 1
            seq["".join("A" if abs(X[k][3]) > 0.7 else "F" for k in ks)] += 1
    T = lambda c: {k: round(v / sum(c.values()), 3) for k, v in sorted(c.items(), key=lambda x: -x[1])}
    print(f"== {run} ({N} hands)\n  fingers/hand {T(nf)}\n  joints/hand {T(nj)}\n  joints/finger {T(jpf)}\n  kind seq/finger {T(seq)}")
