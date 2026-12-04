"""Allegro repair (3 Dec 2026): the static joint tokens [origin, axis, link vec] (palm frame, mm) the policy sees, computed
Kit-free from a spec (FK at q = 0, or a given q), compared with the grammar pool from obs_ood/obs.npz (v16 g18 hands).
    .venv_isaacsim/bin/python tok.py <spec.json> [...]"""
import json, sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R)]
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402

def grammar_pool():
    d = np.load(R / "debug_outputs/recentre_03dec/obs_ood/obs.npz", allow_pickle=True)
    sizes = json.loads(str(d["sizes"])); hands = list(d["hands"]); G = int(d["n_grammar"]); hand_of = d["hand_of"]
    en = d["joint_enabled"] > .5; nh = en.shape[1]; off, sl = 0, {}
    for f in d["obs_list"]: sl[f] = slice(off, off + sizes[f]); off += sizes[f]
    S = d["static"]; tok = np.concatenate([S[:, sl[f]].reshape(len(S), nh, 3) for f in ("joint_origin", "joint_axis", "joint_link_vec")], -1).astype(float)
    first = {h: np.where(hand_of == h)[0][0] for h in range(len(hands))}
    T = {Path(hands[h]).name if h >= G else f"g{h}": tok[first[h]][en[first[h]]] for h in range(len(hands))}
    gram = [T[f"g{h}"] for h in range(G)]
    return T, gram

def tokens(spec_path, q=None):
    s = json.loads(Path(spec_path).read_text()); u = R / s["urdf"]
    r = yourdfpy.URDF.load(str(u), load_meshes=False, build_scene_graph=True)
    if q is not None: r.update_cfg({j: q.get(j, 0.0) for j in r.actuated_joint_names})
    F = np.asarray(s["palm_frame"], float); c = np.asarray(s.get("palm_centre_in_palm_body", [0, 0, 0]), float)
    ax, lv = joint_axes_and_link_vectors(str(u), s["hand_joint_names"], s["fingertip_body_names"], s["fingertip_offsets"])
    out = []
    for k, j in enumerate(s["hand_joint_names"]):
        T = r.get_transform(r.joint_map[j].child, s["palm_body"])
        out.append(np.r_[F.T @ (T[:3, 3] - c), F.T @ T[:3, :3] @ ax[k], F.T @ T[:3, :3] @ lv[k]])   # 4 Dec fix: palm_frame columns are the axes
    return np.array(out), s

def nn(X, gram_all, sd):
    D = np.sqrt((((X[:, None] - gram_all[None]) / sd) ** 2).sum(-1)); return D.min(1), D.argmin(1)

if __name__ == "__main__":
    T, gram = grammar_pool(); G = np.concatenate(gram); sd = G.std(0) + 1e-9
    loo = np.concatenate([nn(gram[i], np.concatenate([g for k, g in enumerate(gram) if k != i]), sd)[0] for i in range(len(gram))])
    p90 = np.percentile(loo, 90)
    print(f"grammar LOO median {np.median(loo):.2f} p90 {p90:.2f}; sd {np.round(sd*[1000,1000,1000,1,1,1,1000,1000,1000],2)}")
    for sp in sys.argv[1:]:
        X, s = tokens(sp); d, k = nn(X, G, sd)
        print(f"== {Path(sp).name}: median {np.median(d):.2f}, beyond p90 {(d > p90).mean():.0%}")
        for i, j in enumerate(s["hand_joint_names"]):
            x = X[i]; per = ((x - G[k[i]]) / sd) ** 2
            print(f"  {j:10s} d {d[i]:.2f} o {np.round(x[:3]*1000).astype(int)} a {np.round(x[3:6],2)} l {np.round(x[6:]*1000).astype(int)}"
                  f"  | NN o {np.round(G[k[i],:3]*1000).astype(int)} a {np.round(G[k[i],3:6],2)} l {np.round(G[k[i],6:]*1000).astype(int)}  share o/a/l {per[:3].sum()/per.sum():.2f}/{per[3:6].sum()/per.sum():.2f}/{per[6:].sum()/per.sum():.2f}")
    # check vs obs.npz allegro gk
    if "--check" in sys.argv[0:1] or True:
        X, _ = tokens(R / "debug_outputs/recentre_03dec/gk/allegro_gk.spec.json"); Y = T["allegro_gk.spec.json"]
        print("FK vs obs.npz (allegro_gk) max abs diff:", np.abs(np.sort(X, 0) - np.sort(Y, 0)).max().round(4))
