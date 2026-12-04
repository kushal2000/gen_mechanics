"""What a policy does with each joint (4 Dec 2026, Shadow repair; from repair/leap/rollout_q.py): per joint, the joint
position (deg, from the normalised -30..90 window) and the action target, slot -> joint matched by the static token.
    .venv_isaacsim/bin/python rollout_q.py [obs.npz] [hand-name-prefix ...]
default: obs_ood/obs.npz (v16:18, gk assets), shadow + wuji2."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "leap")); from tok import tokens, R  # noqa: E402
f = sys.argv[1] if len(sys.argv) > 1 else R / "debug_outputs/recentre_03dec/obs_ood/obs.npz"
names = sys.argv[2:] or ["shadow", "wuji2"]   # exact spec stem, or <hand> for <hand>_gk*
d = np.load(f, allow_pickle=True)
sizes = json.loads(str(d["sizes"])); hands = list(d["hands"]); hand_of = d["hand_of"]; en = d["joint_enabled"] > .5; nh = en.shape[1]
off, sl = 0, {}
for k in d["obs_list"]: sl[k] = slice(off, off + sizes[k]); off += sizes[k]
nj = sizes["joint_pos"]; hc = np.arange(nj - nh, nj)
for name in names:
    h = [i for i in range(len(hands)) if Path(hands[i]).name.replace(".spec.json", "") == name or Path(hands[i]).name.startswith(name + "_gk")][0]; envs = np.where(hand_of == h)[0]
    S = d["static"][envs[0]]; X, s = tokens(R / hands[h])
    tok = np.concatenate([S[sl[k]].reshape(nh, 3) for k in ("joint_origin", "joint_axis", "joint_link_vec")], -1)
    slot = [int(np.argmin(np.abs(tok - x).sum(1))) for x in X]
    q = d["dyn"][:, envs][..., sl["joint_pos"]][..., hc].astype(float)
    a = d["act"][:, envs][..., -nh:].astype(float)
    print(f"== {Path(hands[h]).name} ({f}): joint  q deg p10/p50/p90  |  action (-30..90 deg) p10/p50/p90, share at +-1")
    for j, n in enumerate(s["hand_joint_names"]):
        k = slot[j]; qq = (q[..., k].ravel() + 1) / 2 * 120 - 30; aa = a[..., k].ravel()
        lo, hi = np.degrees(s["joint_limits"][n])
        print(f"  {n[:22]:22s} lim [{lo:4.0f},{hi:4.0f}] q {np.percentile(qq, [10, 50, 90]).round(0)}  act {(np.percentile(aa, [10, 50, 90]) * 60 + 30).round(0)}  sat- {np.mean(aa < -0.98):.2f} sat+ {np.mean(aa > 0.98):.2f}")
