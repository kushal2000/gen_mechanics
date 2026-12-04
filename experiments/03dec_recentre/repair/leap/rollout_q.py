"""What the v16 g18 policy does with each LEAP joint (obs_ood/obs.npz rollout, gk asset): per joint, the joint
position (deg, from the normalised -30..90 window) and the action target distribution, slot -> joint matched by the
static token. Wuji for reference.   .venv_isaacsim/bin/python rollout_q.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "leap")); from tok import tokens, R  # noqa: E402
d = np.load(R / "debug_outputs/recentre_03dec/obs_ood/obs.npz", allow_pickle=True)
sizes = json.loads(str(d["sizes"])); hands = list(d["hands"]); hand_of = d["hand_of"]; en = d["joint_enabled"] > .5; nh = en.shape[1]
off, sl = 0, {}
for f in d["obs_list"]: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
nj = sizes["joint_pos"]; hc = np.arange(nj - nh, nj)
for name in ("leap", "wuji2"):
    h = [i for i in range(len(hands)) if Path(hands[i]).name.startswith(name + "_")][0]; envs = np.where(hand_of == h)[0]
    S = d["static"][envs[0]]; X, s = tokens(R / hands[h])
    tok = np.concatenate([S[sl[f]].reshape(nh, 3) for f in ("joint_origin", "joint_axis", "joint_link_vec")], -1)
    slot = [int(np.argmin(np.abs(tok - x).sum(1))) for x in X]
    q = d["dyn"][:, envs][..., sl["joint_pos"]][..., hc].astype(float)      # normalised to [-1, 1] over -30..90
    a = d["act"][:, envs][..., -nh:].astype(float)
    print(f"== {name}: joint  q deg p10/p50/p90  |  action (-1..1 -> -30..90 deg) p10/p50/p90, share at +-1")
    for j, n in enumerate(s["hand_joint_names"]):
        k = slot[j]; qq = (q[..., k].ravel() + 1) / 2 * 120 - 30; aa = a[..., k].ravel()
        lo, hi = np.degrees(s["joint_limits"][n])
        print(f"  {n[:22]:22s} lim [{lo:4.0f},{hi:4.0f}] q {np.percentile(qq, [10, 50, 90]).round(0)}  act {(np.percentile(aa, [10, 50, 90]) * 60 + 30).round(0)}  sat- {np.mean(aa < -0.98):.2f} sat+ {np.mean(aa > 0.98):.2f}")
