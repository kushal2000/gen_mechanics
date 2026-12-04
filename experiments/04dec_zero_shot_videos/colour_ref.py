"""Independent reference for the vendor-colour check (4 Dec 2026): the traced VENDOR URDF alone at q = 0, its meshes
and colours as trimesh / yourdfpy load them from the vendor's own files (URDF rgba, .obj + .mtl, .dae materials),
drawn with matplotlib (flat Lambert shading). Nothing here goes through vendor_colours.py or Isaac, so a match with
render_zs.py --probe --zero-pose says the mapping is right.

    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/colour_ref.py [hand ...]   -> colour_check/<hand>_vendor_ref.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh
import yourdfpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vendor_colours import VENDOR_URDF  # noqa: E402

NAMES = {"wuji": "wuji2", "allegro": "allegro", "leap": "leap", "xhand": "xhand", "tesollo": "tesollo", "dex3": "dex3",
         "shadow": "shadow", "sharpa": "sharpa"}


def geom_colour(g) -> np.ndarray:
    """(F, 3) per-face rgb in [0, 1] from a trimesh geometry's own visual."""
    v = g.visual
    try:
        if v.kind == "texture" and getattr(v, "material", None) is not None:
            c = getattr(v.material, "main_color", None)
            if c is None and hasattr(v.material, "diffuse"):
                c = v.material.diffuse
            return np.tile(np.asarray(c, float)[:3] / 255.0, (len(g.faces), 1))
        fc = np.asarray(v.face_colors, float)[:, :3] / 255.0
        return fc
    except Exception:
        return np.full((len(g.faces), 3), 0.7)


def main() -> None:
    hands = sys.argv[1:] or list(NAMES)
    out = HERE / "colour_check"; out.mkdir(exist_ok=True)
    for h in hands:
        urdf = next(u for u in VENDOR_URDF[NAMES[h]] if u.exists())
        if h == "sharpa":                                   # the arm + hand URDF: keep the hand's links only
            keep = lambda name: "left_" in name or "hand" in name.lower()  # noqa: E731
        else:
            keep = lambda name: True  # noqa: E731
        u = yourdfpy.URDF.load(str(urdf), build_scene_graph=True, load_meshes=True, build_collision_scene_graph=False)
        sc = u.scene
        tris, cols = [], []
        for node in sc.graph.nodes_geometry:
            T, gname = sc.graph.get(node)
            g = sc.geometry[gname]
            if not isinstance(g, trimesh.Trimesh) or not keep(node):
                continue
            v = trimesh.transform_points(g.vertices, T)
            tris.append(v[g.faces]); cols.append(geom_colour(g))
        tris = np.concatenate(tris); cols = np.concatenate(cols)
        if len(tris) > 60000:
            idx = np.random.default_rng(0).choice(len(tris), 60000, replace=False); tris, cols = tris[idx], cols[idx]
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        c0 = tris.reshape(-1, 3).mean(0); ext = np.ptp(tris.reshape(-1, 3), 0).max() / 2
        fig = plt.figure(figsize=(9, 4.5), dpi=120)
        for k, (el, az) in enumerate([(25, -60), (25, 120)]):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            ax.view_init(el, az)
            el_r, az_r = np.radians(el), np.radians(az)
            light = np.array([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)])
            shade = 0.35 + 0.65 * np.abs(n @ light)
            pc = Poly3DCollection(tris, facecolors=np.clip(cols * shade[:, None], 0, 1), edgecolors="none")
            ax.add_collection3d(pc)
            for s, f in zip((c0[0], c0[1], c0[2]), (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                f(s - ext, s + ext)
            ax.set_box_aspect((1, 1, 1)); ax.axis("off")
        fig.suptitle(f"{h}: vendor URDF at q=0 ({urdf.relative_to(HERE.parents[1])}), its own mesh colours", fontsize=8)
        fig.savefig(out / f"{h}_vendor_ref.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
        print(h, "->", out / f"{h}_vendor_ref.png", len(tris), "faces", flush=True)


if __name__ == "__main__":
    main()
