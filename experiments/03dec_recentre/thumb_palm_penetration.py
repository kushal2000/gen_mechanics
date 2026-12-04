"""Does the thumb's second joint body hit the palm? (3 Dec 2026, the user: "the second joint of the thumb is colliding
with the palm for the sharpa"). Sweeps the thumb's first two actuated joints over their limits (others 0) and, per pose,
reports the deepest point of every thumb link NOT collision-filtered against the palm (spec adjacent_links) that lies
inside the palm's collision hulls (convex: half-space test on surface samples), in mm. Wuji's thumb as the reference.
-> debug_outputs/recentre_03dec/thumb_palm_penetration.png"""
import sys
from pathlib import Path
import numpy as np, yourdfpy, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
HANDS = [("Wuji", "wuji2_left_uniform_handonly_canoncmount"), ("SHARPA (re-centred)", str(O / "sharpa_mid.spec.json"))]


def world_meshes(r, s, link):
    M = r.get_transform(link, r.base_link); out = []
    for col in r.link_map[link].collisions:
        m = F.mesh_of(col.geometry, s.urdf_path)
        if m is None: continue
        T = col.origin if col.origin is not None else np.eye(4)
        out.append((M @ T)[:3, :3] @ m.vertices.T + (M @ T)[:3, 3:4])
    return [v.T for v in out]


def analyse(name, ref, n=13):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    adj = {k: set(v) for k, v in dict(s.adjacent_links).items()}; palm = s.palm_body_name
    thumb_tip = next(b for b in s.fingertip_body_names if "thumb" in b.lower() or "link_15" in b)
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); chain, links, l = [], [], thumb_tip
    while l in parent:
        J = parent[l]; links.append(l)
        if J.name in act: chain.append(J)
        l = J.parent
    chain = chain[::-1]; j0, j1 = chain[0], chain[1]
    test = [l for l in links if l not in adj.get(palm, set()) and l != palm]
    print(f"{name}: thumb joints {[j.name for j in chain]}; palm-filtered thumb links {sorted(set(links) & adj.get(palm, set()))}; "
          f"tested vs palm {sorted(test)}")
    g0 = np.linspace(j0.limit.lower, j0.limit.upper, n); g1 = np.linspace(j1.limit.lower, j1.limit.upper, n)
    depth = np.zeros((n, n)); worst = {}
    for a, q0 in enumerate(g0):
        for b, q1 in enumerate(g1):
            r.update_cfg({j.name: 0.0 for j in r.robot.joints if j.name in act} | {j0.name: q0, j1.name: q1})
            hulls = []
            for V in world_meshes(r, s, palm):
                h = ConvexHull(V); hulls.append(h.equations)
            d = 0.0
            for L in test:
                for V in world_meshes(r, s, L):
                    m = trimesh.Trimesh(vertices=V, faces=ConvexHull(V).simplices); P = np.vstack([V, m.sample(400)])
                    for Eq in hulls:
                        sd = (P @ Eq[:, :3].T + Eq[:, 3]).max(1)          # < 0 inside
                        dd = float(-sd.min()) * 1000 if sd.min() < 0 else 0.0
                        if dd > d: d = dd; worst[(a, b)] = L
            depth[a, b] = d
    return g0, g1, depth, j0.name, j1.name, worst


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (name, ref) in zip(axes, HANDS):
        g0, g1, D, n0, n1, worst = analyse(name, ref)
        im = ax.imshow(D.T, origin="lower", cmap="Reds", vmin=0, vmax=max(5, D.max()),
                       extent=[np.degrees(g0[0]), np.degrees(g0[-1]), np.degrees(g1[0]), np.degrees(g1[-1])], aspect="auto")
        ax.set_xlabel(f"{n0} (deg)", fontsize=7); ax.set_ylabel(f"{n1} (deg)", fontsize=7); ax.tick_params(labelsize=6)
        frac = (D > 1.0).mean()
        ax.set_title(f"{name}: deepest thumb-in-palm penetration (mm)\n{frac:.0%} of the sweep > 1 mm, max {D.max():.0f} mm", fontsize=7.5)
        plt.colorbar(im, ax=ax, fraction=0.046)
        at0 = D[np.argmin(np.abs(g0)), np.argmin(np.abs(g1))]
        print(f"  {name}: share of poses > 1 mm {frac:.0%}, max {D.max():.1f} mm, at q=0 {at0:.1f} mm; worst links {sorted(set(worst.values()))}")
    fig.tight_layout(); fig.savefig(O / "thumb_palm_penetration.png", dpi=170); print("->", O / "thumb_palm_penetration.png")


if __name__ == "__main__":
    main()
