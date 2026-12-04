"""Shared hand geometry for Fig. 3 drafts and the niche atlas (4 Dec 2026). Copied and adapted from
experiments/02dec_sharpa_kin/fig_human_vs_evolved.py (not imported, so that script stays untouched):
every hand drawn from its own URDF collision geometry at rest, in its palm frame (n = grasp normal, w = across,
l = along the fingers; mm from the palm centre), palm face-on (viewer looks along -n), shaded by surface normal.
Also the finger-by-finger descriptor of experiments/02dec_sharpa_kin/human_match_v2.py (base + tip per finger,
scale-free, + joint count)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
if str(R) not in sys.path:
    sys.path.insert(0, str(R))
STYLE = "/share/portal/kk837/one-phase-paper/figures_drafts"
if STYLE not in sys.path:
    sys.path.insert(0, STYLE)

# the 8 calibrated commercial hands (debug_outputs/recentre_03dec/cal2, grammar-frame mounts; SHARPA pinky CMC + thumb
# CMC_AA locked, Shadow as calibrated)
CAL2 = R / "debug_outputs/recentre_03dec/cal2"
COMMERCIAL = {"LEAP": "leap", "Allegro": "allegro", "Wuji": "wuji2", "SHARPA": "sharpa",
              "Shadow": "shadow", "Tesollo": "tesollo", "XHand": "xhand", "Dex3": "dex3"}


def commercial_spec(name: str) -> str:
    return str(CAL2 / f"{COMMERCIAL[name]}_gkc2.spec.json")


def _abs(spec: str) -> str:
    return spec if spec.startswith("/") else str(R / spec)


def _palm_frame(s):
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]            # rows: n (grasp normal), w (across), l (along the fingers)
    return B, kp[0] + e.sum(0) / 2


def _mesh_of(g, urdf, caps):
    import trimesh
    if g.mesh is not None:
        p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(urdf).parent / p
        m = trimesh.load(str(p), force="mesh")
        if g.mesh.scale is not None:
            m.apply_scale(np.array(g.mesh.scale))
        return m
    if g.box is not None:
        return trimesh.creation.box(extents=g.box.size)
    if g.cylinder is not None:
        return trimesh.creation.capsule(radius=g.cylinder.radius, height=g.cylinder.length, count=[caps, caps])
    if g.sphere is not None:
        return trimesh.creation.icosphere(subdivisions=1, radius=g.sphere.radius)
    return None


def hand_triangles(spec: str, caps: int = 10, max_faces: int | None = None, visual: bool = False) -> np.ndarray:
    """(T, 3, 3) float32 triangles, (n, w, l) mm from the palm centre, from the collision geometry (visual=True: the
    visual meshes, used for vendor hands so that every commercial hand is drawn from its real shape)."""
    import yourdfpy
    from isaacsimenvs.common.robots import get_robot_spec
    s = get_robot_spec(_abs(spec)); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    B, c = _palm_frame(s)
    tris = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in (L.visuals if visual else L.collisions):
            m = _mesh_of(col.geometry, s.urdf_path, caps)
            if m is None:
                continue
            if max_faces and len(m.faces) > max_faces:
                try:
                    m = m.simplify_quadric_decimation(face_count=max_faces)
                except Exception:  # noqa: BLE001  (no fast_simplification: keep the full mesh)
                    pass
            T = col.origin if col.origin is not None else np.eye(4)
            V = (M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T
            V = (V - c) @ B.T * 1000
            tris.append(V[m.faces])
    return np.concatenate(tris).astype(np.float32)


def shaded_polys(tris: np.ndarray, colour, offset=(0.0, 0.0)):
    """Painter-sorted 2D polygons (w, l) + face colours, far (small n) first."""
    import matplotlib.colors as mc
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    shade = 0.45 + 0.55 * np.abs(nrm[:, 0])
    order = np.argsort(tris[:, :, 0].mean(1))
    base = np.array(mc.to_rgb(colour))
    fc = np.clip(base[None] * shade[order, None] + 0.15 * (1 - shade[order, None]), 0, 1)
    return tris[order][:, :, [1, 2]] + np.asarray(offset, np.float32), fc


def draw(ax, tris, colour, lim=None, title=None, fontsize=6.5):
    from matplotlib.collections import PolyCollection
    P, fc = shaded_polys(tris, colour)
    ax.add_collection(PolyCollection(P, facecolors=fc, edgecolors="none", antialiased=False, rasterized=len(P) > 5000))   # vendor meshes: raster in the PDF
    if lim is not None:
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1])
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=fontsize, pad=2)


def common_lim(tri_list, pad=1.03):
    allp = np.concatenate([t.reshape(-1, 3) for t in tri_list])
    m = np.abs(allp[:, 1:]).max(0) * pad
    return ((-m[0], m[0]), (-m[1], m[1]))


# ------------------------------------------------------------------ finger-by-finger descriptor (human_match_v2)
def descriptor(spec: str):
    import yourdfpy
    from isaacsimenvs.common.robots import get_robot_spec
    s = get_robot_spec(_abs(spec)); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    B, c = _palm_frame(s)
    pf = lambda x: (np.asarray(x) - c) @ B.T                      # noqa: E731
    act = set(s.hand_joint_names); parent = {J.child: J for J in r.joint_map.values()}
    F = []
    for b, o in zip(s.fingertip_body_names, s.fingertip_offsets):
        chain, link = [], b
        while link in parent:
            J = parent[link]
            if J.name in act:
                chain.append(J)
            link = J.parent
        base = pf(r.get_transform(chain[-1].child, r.base_link)[:3, 3]) if chain else pf(r.get_transform(b, r.base_link)[:3, 3])
        tip = pf((r.get_transform(b, r.base_link) @ np.r_[o, 1.0])[:3])
        F.append((base, tip, len(chain)))
    sc = np.mean([np.linalg.norm(t) for _, t, _ in F])
    return np.array([b for b, _, _ in F]) / sc, np.array([t for _, t, _ in F]) / sc, np.array([n for _, _, n in F], float)


def match(h, d):
    """Mean per-finger cost after Hungarian pairing (same finger count) and the pairing itself."""
    from scipy.optimize import linear_sum_assignment
    (B1, T1, N1), (B2, T2, N2) = h, d
    C = (np.linalg.norm(B1[:, None] - B2[None], axis=-1) + np.linalg.norm(T1[:, None] - T2[None], axis=-1)
         + 0.1 * np.abs(N1[:, None] - N2[None]))
    i, j = linear_sum_assignment(C)
    return float(C[i, j].mean()), j


def save(fig, stem, dpi: int = 300):
    """Every figure as BOTH <stem>.png (~300 dpi) and <stem>.pdf, side by side (house rule, 4 Dec)."""
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=dpi, bbox_inches="tight", pad_inches=0.02, facecolor="white", edgecolor="none")
        print(stem.with_suffix(f".{ext}"))


def commercial_urdf(name: str) -> str:
    return str(CAL2 / f"{COMMERCIAL[name]}_gkc2.urdf")
