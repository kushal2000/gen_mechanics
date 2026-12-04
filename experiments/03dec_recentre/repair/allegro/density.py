"""Training-pool density around each Allegro q = 0 joint token, v15 g19 vs v16 g18 (pool.py): share of the pool's
joints within r std units (same std for both), and share of joints whose axis lies along the palm normal (in-plane
swing / abduction) with a long link (> 20 mm), i.e. Allegro-thumb-like flexions.   .venv_isaacsim/bin/python density.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/allegro"
P = {k: np.load(O / f"pool_{k}.npz") for k in ("v15", "v16")}
sd = np.concatenate([P[k]["tok"] for k in P]).std(0) + 1e-9
X, s = tokens(R / "debug_outputs/recentre_03dec/cal2/allegro_gkc2.spec.json")
for r in (1.0, 1.5):
    print(f"share of pool joints within {r} sd units (per mille), v15 / v16")
    for j, n in enumerate(s["hand_joint_names"]):
        c = [np.mean(np.sqrt((((P[k]["tok"] - X[j]) / sd) ** 2).sum(1)) < r) * 1000 for k in P]
        print(f"  {n:10s} {c[0]:6.2f} / {c[1]:6.2f}")
for k in P:
    t = P[k]["tok"]; L = np.linalg.norm(t[:, 6:], axis=1) * 1000
    m = (np.abs(t[:, 3]) > 0.9) & (L > 20); th = (t[:, 1] * 1000 < -40) & (t[:, 2] * 1000 < 0)   # thumb-ish: -w side, behind
    print(f"{k}: n-axis joints with link > 20 mm: {m.mean():.3f}; among thumb-region joints (w<-40, l<0): {(m & th).sum() / max(th.sum(), 1):.3f};"
          f" thumb-region joint origin n<-5 mm: {((t[:, 0] < -0.005) & th).sum() / max(th.sum(),1):.3f}; joints per hand {len(t)/len(np.unique(P[k]['hid'])):.1f}")
