"""Per-joint static token OOD for Tesollo vs Wuji (from obs_ood/obs.npz, gk set): token [origin, axis, link vec] in the
palm frame, NN distance to the grammar pool (grammar-std units) and the per-component share.
    python tok_ood.py"""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[4]; d = np.load(R / "debug_outputs/recentre_03dec/obs_ood/obs.npz", allow_pickle=True)
sizes = json.loads(str(d["sizes"])); hands = list(d["hands"]); G = int(d["n_grammar"]); hand_of = d["hand_of"]; en = d["joint_enabled"] > .5; nh = en.shape[1]
off, sl = 0, {}
for f in d["obs_list"]: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
S = d["static"]; tok = np.concatenate([S[:, sl[f]].reshape(len(S), nh, 3) for f in ("joint_origin", "joint_axis", "joint_link_vec")], -1).astype(float)
first = {h: np.where(hand_of == h)[0][0] for h in range(len(hands))}
T = {h: tok[first[h]][en[first[h]]] for h in range(len(hands))}
gram = np.concatenate([T[h] for h in range(G)]); sd = gram.std(0) + 1e-9
print("grammar token std:", np.round(sd, 3), "\ngrammar origin p5/p50/p95 per dim:", np.round(np.percentile(gram[:, :3], [5, 50, 95], 0), 3).tolist())
print("grammar link p5/p50/p95:", np.round(np.percentile(gram[:, 6:], [5, 50, 95], 0), 3).tolist())
for name in ("wuji2", "tesollo"):
    h = [i for i in range(len(hands)) if Path(hands[i]).name.startswith(name + "_")][0]
    X = T[h]; D = np.sqrt((((X[:, None] - gram[None]) / sd) ** 2).sum(-1)); k = D.argmin(1)
    print(f"== {name}")
    for i, x in enumerate(X):
        per = ((x - gram[k[i]]) / sd) ** 2
        print(f" slot{i:2d} dist {D[i, k[i]]:.2f}  origin {np.round(x[:3]*1000).astype(int)} axis {np.round(x[3:6], 2)} link {np.round(x[6:]*1000).astype(int)} | share o/a/l {per[:3].sum()/per.sum():.2f}/{per[3:6].sum()/per.sum():.2f}/{per[6:].sum()/per.sum():.2f}")
if __name__ == "__main__":
    o = gram[:, 0] * 1000; print("grammar origin n hist (mm):", np.histogram(o, bins=[-30, -15, -8, -3, 3, 8, 15, 25, 40, 80])); 
    print("grammar link n hist (mm):", np.histogram(gram[:, 6] * 1000, bins=[-30, -15, -8, -3, 3, 8, 15, 25, 40, 80]))
