"""Per-slot joint-axis OOD for SHARPA (gk asset) in the coordinator's v16:18 rollouts (obs_ood/obs.npz): share of steps
whose axis token leaves the grammar's per-slot 1-99% range, the static q = 0 axis / origin, and which of SHARPA's joint
positions predicts the OOD steps (point-biserial correlation)."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/obs_ood"
d = np.load(O / "obs.npz", allow_pickle=True)
sizes = json.loads(str(d["sizes"])); obs_list = list(d["obs_list"]); hands = list(d["hands"]); G = int(d["n_grammar"])
hand_of = d["hand_of"]; en = d["joint_enabled"] > 0.5; nh = en.shape[1]
off, sl = 0, {}
for f in obs_list: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
Dy = d["dyn"]; T, E, F = Dy.shape
X = Dy.reshape(-1, F).astype(np.float64); hod = np.tile(hand_of, T)
ax = X[:, sl["joint_axis"]].reshape(-1, nh, 3); org = X[:, sl["joint_origin"]].reshape(-1, nh, 3)
nj = sizes["joint_pos"]; jp = X[:, sl["joint_pos"]][:, nj - nh:]
target = sys.argv[1] if len(sys.argv) > 1 else "sharpa"
h = [i for i, p in enumerate(hands) if Path(p).name.startswith(target)][0]
gm = hod < G; m = hod == h; enh = en[np.where(hand_of == h)[0][0]]
S = d["static"].astype(np.float64)[np.where(hand_of == h)[0][0]]
sax = S[sl["joint_axis"]].reshape(nh, 3); sorg = S[sl["joint_origin"]].reshape(nh, 3)
spec = json.loads((R / hands[h]).read_text()); print(target, "joints:", spec["hand_joint_names"])
outs = {}
for j in np.where(enh)[0]:
    g = gm & en[hod][:, j]
    lo, hi = np.percentile(ax[g, j], [1, 99], axis=0)
    o = ((ax[m, j] < lo) | (ax[m, j] > hi)).any(1); outs[j] = o
    jpm = jp[m]; cs = [np.corrcoef(o.astype(float), jpm[:, k])[0, 1] if o.std() > 0 and jpm[:, k].std() > 0 else 0 for k in np.where(enh)[0]]
    ks = np.where(enh)[0]; top = np.argsort(-np.abs(cs))[:2]
    print(f"slot {j:2d} origin {np.round(sorg[j]*1000,0)} axis0 {np.round(sax[j],2)}  OOD {o.mean():4.0%}  grammar axis p1 {np.round(lo,2)} p99 {np.round(hi,2)}  pred by slot " + ", ".join(f"{ks[t]} (r={cs[t]:+.2f})" for t in top))
