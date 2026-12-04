"""Pooled (slot-free: the joint transformer has no positional embedding) joint-axis check on the coordinator's v16:18
rollouts (obs_ood/obs.npz): for each joint of a vendor hand, the share of rollout steps whose axis token lies farther
than the grammar's p99 nearest-neighbour distance from the pooled grammar axis tokens (all slots, all grammar hands),
plus the per-component axis range."""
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
X = Dy.reshape(-1, F); hod = np.tile(hand_of, T); enD = en[hod]
ax = X[:, sl["joint_axis"]].astype(np.float32).reshape(-1, nh, 3)
rng = np.random.default_rng(0)
gm = hod < G; pool = ax[gm][enD[gm]]; pool = pool[rng.choice(len(pool), 20000, replace=False)]
def nnd(A, B):
    out = []
    for i in range(0, len(A), 2000): out.append(np.sqrt(((A[i:i+2000, None] - B[None]) ** 2).sum(-1)).min(1))
    return np.concatenate(out)
ref = pool[:4000]; refd = nnd(ref, pool[4000:]); thr = np.percentile(refd, 99)
print(f"pooled grammar axis NN distance p99 = {thr:.3f};  grammar |axis_n| p50/p90/p99 = {np.percentile(np.abs(pool[:,0]), [50,90,99]).round(2)}")
for target in sys.argv[1:]:
    h = [i for i, p in enumerate(hands) if Path(p).name.startswith(target)][0]; m = hod == h
    js = json.loads((R / hands[h]).read_text())["hand_joint_names"]; slots = np.where(en[np.where(hand_of == h)[0][0]])[0]
    print(target)
    for k, j in enumerate(slots):
        A = ax[m, j]; A = A[rng.choice(len(A), min(1500, len(A)), replace=False)]
        dd = nnd(A, pool[4000:]); print(f"   slot {j:2d} OOD {np.mean(dd > thr):4.0%}  |axis_n| p50 {np.median(np.abs(A[:,0])):.2f}")
