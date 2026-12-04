"""Joint-origin n (height along the palm normal, mm) of every joint at q = 0: grammar pool (v16:18 obs_ood) vs Wuji,
Tesollo fbf and Tesollo n16 (mount moved 16 mm along +n).  .venv_isaacsim/bin/python fig_origin_n.py out.png"""
import sys, json, numpy as np, yourdfpy
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R)]
from isaacsimenvs.common.robots import get_robot_spec
d = np.load(R / "debug_outputs/recentre_03dec/obs_ood/obs.npz", allow_pickle=True)
sizes = json.loads(str(d["sizes"])); G = int(d["n_grammar"]); hand_of = d["hand_of"]; en = d["joint_enabled"] > .5; nh = en.shape[1]
off, sl = 0, {}
for f in d["obs_list"]: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
S = d["static"][:, sl["joint_origin"]].reshape(len(hand_of), nh, 3)
g = np.concatenate([S[np.where(hand_of == h)[0][0]][en[np.where(hand_of == h)[0][0]]][:, 0] for h in range(G)]) * 1000
def ns(f):
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    r.update_cfg({j: 0.0 for j in r.actuated_joint_names})
    return np.array([((r.get_transform(r.joint_map[j].child, r.base_link)[:3, 3] - c) @ B.T)[0] * 1000 for j in s.hand_joint_names])
O = "debug_outputs/recentre_03dec/repair/tesollo"
H = {"Wuji fbf": "debug_outputs/recentre_03dec/fbf/wuji2_fbf.spec.json", "Tesollo fbf": f"{O}/tesollo_ctl.spec.json", "Tesollo n16": f"{O}/tesollo_n16.spec.json"}
fig, ax = plt.subplots(1, 4, figsize=(12, 2.8), sharex=True)
bins = np.arange(-35, 50, 3)
ax[0].hist(g, bins, color="#888"); ax[0].set_title(f"grammar pool ({len(g)} joints)", fontsize=9)
for a, (k, f) in zip(ax[1:], H.items()):
    v = ns(f); a.hist(v, bins, color="#2C7BB6" if "Tesollo" in k else "#1A9641"); a.set_title(f"{k}: median {np.median(v):+.0f} mm", fontsize=9)
for a in ax: a.axvline(0, color="k", lw=.6); a.set_xlabel("joint origin n (mm, + = pen side)", fontsize=8); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130); print("->", sys.argv[1])
