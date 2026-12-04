"""Human-like commercial hands vs our evolved hands, one figure (2 Dec 2026, the user's layout): left block = LEAP,
Allegro, Wuji, SHARPA; right block = evolved designs from very different niches; a short block = the most human-like
designs evolution found. Every hand drawn the same way from its own URDF collision geometry (vendor meshes; our boxes
and capsules) at rest, palm face-on (looking from the grasp side), all panels at ONE scale, shaded by surface normal.
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/fig_human_vs_evolved.py"""
import json, sys
from pathlib import Path
import numpy as np, trimesh, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), "/share/portal/kk837/one-phase-paper/figures_drafts"]
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
import paper_style as ps  # noqa: E402
H = "debug_outputs/coevolve/v15/evo_xsec/hands/"
HUMAN = [("LEAP", "leap_left_uniform_handonly_canoncmount_abd30"), ("Allegro", "allegro_left_uniform_handonly_canoncmount"),
         ("Wuji", "wuji2_left_uniform_handonly_canoncmount"), ("SHARPA", "sharpa_left_uniform_handonly_canonmount")]
OURS = [("6 fingers, wrap-around\n42.4 goals/ep", H + "g0016r04_063177/g0016r04_063177.spec.json"),
        ("6 fingers, curl joints\n40.3", H + "g0016r04_046519/g0016r04_046519.spec.json"),
        ("5 fingers, wrap-around\n39.7", H + "g0015r05_001054/g0015r05_001054.spec.json"),
        ("4 fingers, wrap-around\n38.9", H + "g0012r05_031480/g0012r05_031480.spec.json"),
        ("3 identical fingers\n8.9", H + "g0012r05_059602/g0012r05_059602.spec.json"),
        ("4 fingers, narrow spread\n15.5", H + "g0016r05_054454/g0016r05_054454.spec.json")]
CLOSEST = [("5 fingers, human-like niche\n32.6", H + "g0012r05_065282/g0012r05_065282.spec.json"),
           ("4 fingers, human-like niche\n26.6", H + "g0015r05_039709/g0015r05_039709.spec.json")]


def mesh_of(g, urdf):
    if g.mesh is not None:
        p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(urdf).parent / p
        m = trimesh.load(str(p), force="mesh")
        if g.mesh.scale is not None:
            m.apply_scale(np.array(g.mesh.scale))
        return m
    if g.box is not None:
        return trimesh.creation.box(extents=g.box.size)
    if g.cylinder is not None:
        return trimesh.creation.capsule(radius=g.cylinder.radius, height=g.cylinder.length, count=[10, 10])
    if g.sphere is not None:
        return trimesh.creation.icosphere(subdivisions=2, radius=g.sphere.radius)
    return None


def hand_triangles(ref):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]            # rows: n (grasp normal), w (across), l (along the fingers)
    c = kp[0] + e.sum(0) / 2
    tris = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = mesh_of(col.geometry, s.urdf_path)
            if m is None:
                continue
            T = col.origin if col.origin is not None else np.eye(4)
            V = (M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T
            V = (V - c) @ B.T * 1000                       # (n, w, l) in mm from the palm centre
            tris.append(V[m.faces])
    return np.concatenate(tris)


LIM = None


def draw(ax, tris, title, col):
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    shade = 0.45 + 0.55 * np.abs(nrm[:, 0])                # facing the viewer (along n) = bright
    order = np.argsort(tris[:, :, 0].mean(1))              # far (small n) first
    base = np.array(matplotlib.colors.to_rgb(col))
    ax.add_collection(PolyCollection(tris[order][:, :, [1, 2]], facecolors=np.clip(base[None] * shade[order, None] + 0.15 * (1 - shade[order, None]), 0, 1),
                                     edgecolors="none", antialiased=False))
    ax.set_xlim(*LIM[0]); ax.set_ylim(*LIM[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=6.5, pad=2)


def main():
    ps.configure(scale=1.0)
    fig = plt.figure(figsize=(ps.COLUMN_WIDTH * 2.2, 3.5))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 0.25, 1, 1, 1], wspace=0.04, hspace=0.02)   # 2 Dec: human-like block moved to fig_recover_human.py
    human_ax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    ours_ax = [fig.add_subplot(gs[i // 3, 3 + i % 3]) for i in range(6)]
    global LIM
    T = {ref: hand_triangles(ref) for _, ref in HUMAN + OURS}
    allp = np.concatenate([t.reshape(-1, 3) for t in T.values()])
    m = np.abs(allp[:, 1:]).max(0) * 1.03                   # one extent for every panel: true common scale
    LIM = ((-m[0], m[0]), (-m[1], m[1]))
    for ax, (t, ref) in zip(human_ax, HUMAN):
        draw(ax, T[ref], t, ps.COLORS["foil"])
    for ax, (t, ref) in zip(ours_ax, OURS):
        draw(ax, T[ref], t, ps.COLORS["hero"])
    for axs, label in ((human_ax, "Human-like commercial hands"), (ours_ax, "Evolved hands from diverse niches (ours)")):
        x0 = min(a.get_position().x0 for a in axs); x1 = max(a.get_position().x1 for a in axs)
        fig.text((x0 + x1) / 2, 0.985, label, ha="center", va="top", fontsize=8, weight="bold")
    fig.text(0.5, 0.005, "All hands at rest, palm face-on, same scale; our designs' own goals / episode (cap 50) under each.",
             ha="center", va="bottom", fontsize=6, color=ps.COLORS["muted_ink"])
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports/human_vs_evolved_hands", formats=("png",))


if __name__ == "__main__":
    main()
