"""LEAP repair (4 Dec 2026): the static joint tokens [origin, axis, link vec] (palm frame, mm) the policy sees, Kit-free FK.
FIX vs repair/allegro/tok.py: the spec's palm_frame holds the palm axes as COLUMNS in palm-body coordinates (wrist.py
palm_frame docstring, build.palm_keypoints: body = F @ ours), so body -> palm is F.T @ v. allegro/tok.py used F @ v,
which is right only for a symmetric F (Allegro, SHARPA, Tesollo, Wuji, XHand); for LEAP it flips n and l (the fingers
appear to point along -l and to flex away from the pen). Checked against obs_ood/obs.npz (leap_gk, what the env feeds the
policy): max diff printed at the end.
    .venv_isaacsim/bin/python tok.py <spec.json> [...]     (per-joint distance to the v16 / v15 training-joint pools)"""
import json, sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R), str(R / "experiments/03dec_recentre/repair/allegro")]
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402
SC = np.array([1000, 1000, 1000, 1, 1, 1, 1000, 1000, 1000])


def tokens(spec_path, q=None):
    s = json.loads(Path(spec_path).read_text()); u = R / s["urdf"]
    r = yourdfpy.URDF.load(str(u), load_meshes=False, build_scene_graph=True)
    if q is not None: r.update_cfg({j: q.get(j, 0.0) for j in r.actuated_joint_names})
    F = np.asarray(s["palm_frame"], float).T; c = np.asarray(s.get("palm_centre_in_palm_body", [0, 0, 0]), float)
    ax, lv = joint_axes_and_link_vectors(str(u), s["hand_joint_names"], s["fingertip_body_names"], s["fingertip_offsets"])
    out = []
    for k, j in enumerate(s["hand_joint_names"]):
        T = r.get_transform(r.joint_map[j].child, s["palm_body"])
        out.append(np.r_[F @ (T[:3, 3] - c), F @ T[:3, :3] @ ax[k], F @ T[:3, :3] @ lv[k]])
    return np.array(out), s


def pools():
    """Training-joint token pools (allegro agent's pool_v15/v16.npz: 400 hands each) and the per-dim sd of the v16 pool."""
    P = {k: np.load(R / f"debug_outputs/recentre_03dec/repair/allegro/pool_{k}.npz")["tok"] for k in ("v16", "v15")}
    return P, P["v16"].std(0) + 1e-9


def nn(X, G, sd):
    D = np.sqrt((((X[:, None] - G[None]) / sd) ** 2).sum(-1)); return D.min(1), D.argmin(1)


def report(sp, P, sd, verbose=True):
    X, s = tokens(sp); res = {}
    for k, G in P.items():
        d, i = nn(X, G, sd); res[k] = d
    if verbose:
        print(f"== {Path(sp).name}: median d v16 {np.median(res['v16']):.2f}  v15 {np.median(res['v15']):.2f}")
        for i, j in enumerate(s["hand_joint_names"]):
            x = X[i] * SC
            print(f"  {j:6s} d16 {res['v16'][i]:.2f} d15 {res['v15'][i]:.2f}  o {np.round(x[:3]).astype(int)} a {np.round(x[3:6], 2)} l {np.round(x[6:]).astype(int)}")
    return X, res


if __name__ == "__main__":
    P, sd = pools()
    for sp in sys.argv[1:]: report(sp, P, sd)
    from tok import grammar_pool  # allegro/tok.py: obs.npz tokens as the env built them
    T, _ = grammar_pool(); X, _ = tokens(R / "debug_outputs/recentre_03dec/gk/leap_gk.spec.json")
    print("FK vs obs.npz (leap_gk) max abs diff:", np.abs(X - T["leap_gk.spec.json"]).max().round(5))
