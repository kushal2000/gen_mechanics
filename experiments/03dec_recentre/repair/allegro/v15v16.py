"""Why does Allegro transfer to v15:19 (1.71) better than to v16:18 (0.94)? NN distance of each cal2 vendor hand's q = 0
joint tokens to the v15 vs v16 training pools (pool.py), same std units; per-joint for Allegro.
    .venv_isaacsim/bin/python v15v16.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/allegro"
P = {k: np.load(O / f"pool_{k}.npz") for k in ("v15", "v16")}
sd = np.concatenate([P[k]["tok"] for k in P]).std(0) + 1e-9
def nn(X, G):
    D = np.sqrt((((X[:, None] - G[None]) / sd) ** 2).sum(-1)); return D.min(1), D.argmin(1)
def loo(p, m=150):
    t, h = p["tok"], p["hid"]; out = []
    for i in np.unique(h)[:m]: out.append(nn(t[h == i], t[h != i])[0])
    return np.concatenate(out)
for k in P:
    l = loo(P[k]); print(f"{k}: LOO median {np.median(l):.2f} p90 {np.percentile(l, 90):.2f}  (joints {len(P[k]['tok'])})")
hands = ["wuji2", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]
extra = sys.argv[1:]
print(f"{'hand':28s} {'v15 med':>8s} {'v16 med':>8s} {'v15 thumbish':>12s}")
for h in hands + extra:
    sp = R / f"debug_outputs/recentre_03dec/cal2/{h}_gkc2.spec.json" if h in hands else Path(h)
    X, s = tokens(sp); d15, _ = nn(X, P["v15"]["tok"]); d16, _ = nn(X, P["v16"]["tok"])
    print(f"{Path(str(sp)).name[:28]:28s} {np.median(d15):8.2f} {np.median(d16):8.2f} mean {d15.mean():.2f}/{d16.mean():.2f}")
X, s = tokens(R / "debug_outputs/recentre_03dec/cal2/allegro_gkc2.spec.json")
for k in P:
    d, i = nn(X, P[k]["tok"]); G = P[k]["tok"]
    print(f"== allegro per joint vs {k}")
    for j, n in enumerate(s["hand_joint_names"]):
        print(f"  {n:10s} {d[j]:.2f}  NN o {np.round(G[i[j], :3]*1000).astype(int)} a {np.round(G[i[j], 3:6], 2)} l {np.round(G[i[j], 6:]*1000).astype(int)}  cell {P[k]['cells'][P[k]['hid'][i[j]]]}")
