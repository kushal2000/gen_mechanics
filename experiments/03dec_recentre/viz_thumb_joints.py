"""What each thumb joint does (3 Dec 2026, the user: "dont just measure it show me images"). Per hand, per thumb joint:
the hand at rest (grey) and the thumb's links at 5 angles across that joint's range (light -> dark orange), palm
face-on (w, l) and side (l, n; pen below). SHARPA from its base asset (all 5 thumb joints; CMC_AA at the restricted
range). -> debug_outputs/recentre_03dec/thumb_joints.png"""
import sys
from pathlib import Path
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
HANDS = [("Wuji", "wuji2_left_uniform_handonly_canoncmount"), ("SHARPA", "sharpa_left_uniform_handonly_canonmount")]


def setup(ref):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names)
    tb = next(b for b in s.fingertip_body_names if "thumb" in b.lower())
    js, l = [], tb
    while l in parent:
        if parent[l].name in act: js.append(parent[l])
        l = parent[l].parent
    js = js[::-1]
    # thumb subtree links
    kids = {}
    for J in r.joint_map.values(): kids.setdefault(J.parent, []).append(J.child)
    sub, st = set(), [js[0].child]
    while st:
        x = st.pop(); sub.add(x); st += kids.get(x, [])
    return s, r, B, c, js, sub


def tris(r, s, B, c, links):
    out = []
    for link in links:
        M = r.get_transform(link, r.base_link)
        for col in r.link_map[link].collisions:
            m = F.mesh_of(col.geometry, s.urdf_path)
            if m is None: continue
            T = col.origin if col.origin is not None else np.eye(4)
            V = ((M @ T)[:3, :3] @ m.vertices.T + (M @ T)[:3, 3:4]).T
            out.append(((V - c) @ B.T * 1000)[m.faces])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def draw(ax, T, a, b, col, alpha):
    if not len(T): return
    o = np.argsort(T[:, :, 3 - a - b].mean(1))
    ax.add_collection(PolyCollection(T[o][:, :, [a, b]], facecolors=col, edgecolors="none", alpha=alpha))


def main():
    rows = []
    for name, ref in HANDS:
        s, r, B, c, js, sub = setup(ref); rows.append((name, ref, s, r, B, c, js, sub))
    ncol = max(len(x[6]) for x in rows)
    fig, axes = plt.subplots(2 * len(rows), ncol, figsize=(3.0 * ncol, 6.2 * len(rows)))
    cmap = plt.get_cmap("Oranges")
    for i, (name, ref, s, r, B, c, js, sub) in enumerate(rows):
        r.update_cfg({j: 0.0 for j in s.hand_joint_names})
        rest = tris(r, s, B, c, [l for l in r.link_map if l not in sub])
        for k in range(ncol):
            af, asd = axes[2 * i, k], axes[2 * i + 1, k]
            if k >= len(js):
                af.axis("off"); asd.axis("off"); continue
            J = js[k]
            draw(af, rest, 1, 2, "#bbbbbb", 0.8); draw(asd, rest, 2, 0, "#bbbbbb", 0.8)
            for t, q in enumerate(np.linspace(J.limit.lower, J.limit.upper, 5)):
                r.update_cfg({j: 0.0 for j in s.hand_joint_names} | {J.name: float(q)})
                T = tris(r, s, B, c, sub); col = cmap(0.3 + 0.17 * t)
                draw(af, T, 1, 2, col, 0.55); draw(asd, T, 2, 0, col, 0.55)
            af.set_title(f"{name}: {J.name}\n{np.degrees(J.limit.lower):.0f} .. {np.degrees(J.limit.upper):.0f} deg (light -> dark)", fontsize=7)
            af.set_xlim(-160, 110); af.set_ylim(-110, 180); asd.set_xlim(-110, 180); asd.set_ylim(-60, 160); asd.invert_yaxis()
            asd.add_patch(plt.Circle((0, 135), 6, color="#333"))
            for ax in (af, asd): ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=7)
            af.set_xlabel("w", fontsize=6); af.set_ylabel("l", fontsize=6); asd.set_xlabel("l", fontsize=6); asd.set_ylabel("n (pen below)", fontsize=6)
    fig.suptitle("What each thumb joint does: palm face-on (rows 1, 3) and side view with the pen below (rows 2, 4)", fontsize=9)
    fig.tight_layout(); fig.savefig(O / "thumb_joints.png", dpi=150); print("->", O / "thumb_joints.png")


if __name__ == "__main__":
    main()
