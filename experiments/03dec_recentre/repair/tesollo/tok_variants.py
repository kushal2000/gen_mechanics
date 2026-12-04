"""Static joint-token OOD per variant, computed Kit-free (yourdfpy at q = 0): token = [joint origin rel. palm centre,
joint axis, link vector (next joint origin / fingertip point)] in the palm frame (metres), as observations.py builds it.
Distance = NN to the v16:18 grammar pool in obs_ood/obs.npz (grammar-std units). Pools across slots.
    .venv_isaacsim/bin/python tok_variants.py spec.json ..."""
import sys, json, numpy as np, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R)]
from isaacsimenvs.common.robots import get_robot_spec
from hand_sampler.design_space import joint_axes_and_link_vectors
d = np.load(R / "debug_outputs/recentre_03dec/obs_ood/obs.npz", allow_pickle=True)
sizes = json.loads(str(d["sizes"])); G = int(d["n_grammar"]); hand_of = d["hand_of"]; en = d["joint_enabled"] > .5; nh = en.shape[1]
off, sl = 0, {}
for f in d["obs_list"]: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
S = d["static"]; tok = np.concatenate([S[:, sl[f]].reshape(len(S), nh, 3) for f in ("joint_origin", "joint_axis", "joint_link_vec")], -1).astype(float)
gram = np.concatenate([tok[np.where(hand_of == h)[0][0]][en[np.where(hand_of == h)[0][0]]] for h in range(G)]); sd = gram.std(0) + 1e-9
for f in sys.argv[1:]:
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    ax, lv = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    r.update_cfg({j: 0.0 for j in r.actuated_joint_names}); X = []
    for k, j in enumerate(s.hand_joint_names):
        T = r.get_transform(r.joint_map[j].child, r.base_link)
        X.append(np.r_[(T[:3, 3] - c) @ B.T, (T[:3, :3] @ ax[k]) @ B.T, (T[:3, :3] @ lv[k]) @ B.T])
    X = np.array(X); Dm = np.sqrt((((X[:, None] - gram[None]) / sd) ** 2).sum(-1)).min(1)
    print(f"{Path(f).name:34s} NN median {np.median(Dm):.2f} mean {Dm.mean():.2f} | thumb {Dm[:4].mean():.2f} fingers {Dm[4:16].mean():.2f} pinky {Dm[16:].mean():.2f}")
