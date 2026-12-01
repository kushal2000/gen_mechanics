"""Side-by-side top views (30 Nov 2026): each commercial hand (calibrated vendor URDF), the best v14 design in its niche
and its v10 replica, all drawn the same way from the URDF collision geometry at q = 0, projected onto the palm plane
(viewed from the grasp side; x = palm width, y = toward the fingertips, mm from the palm centre), every link coloured by
the joint that moves it (vendor: descriptors_v3.joint_kinds F / A / R; grammar: its design kinds incl. skew); one mm
scale per row."""
import json, sys
from pathlib import Path
import numpy as np, trimesh, yourdfpy, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))
from hand_sampler.grammar import v3
v3.configure("v10")
from coevolution.evolution.descriptors_v3 import _frames, joint_kinds
from hand_sampler.design_space import joint_axes_and_link_vectors
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.finger_layout import finger_layout
COL = {"F": "#257de0", "A": "#ec4647", "S": "#6a4ce2", "R": "#00b894", "palm": "#a3a3a8"}


def link_points(r, link, urdf):
    pts = []
    for c in r.link_map[link].collisions:
        g = c.geometry; T = c.origin if c.origin is not None else np.eye(4)
        if g.mesh is not None:
            fn = g.mesh.filename; p = Path(fn) if Path(fn).is_absolute() else urdf.parent / fn
            m = trimesh.load(str(p), force="mesh"); V = m.vertices * (np.array(g.mesh.scale) if g.mesh.scale is not None else 1)
        elif g.box is not None:
            e = np.array(g.box.size) / 2; V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * e
        elif g.cylinder is not None:
            rr, L = g.cylinder.radius, g.cylinder.length; t = np.linspace(0, 2 * np.pi, 16)
            ring = np.stack([rr * np.cos(t), rr * np.sin(t), np.zeros_like(t)], 1)
            V = np.concatenate([ring + [0, 0, -L / 2 - rr], ring + [0, 0, L / 2 + rr]])     # capsule ends (approx)
        elif g.sphere is not None:
            V = trimesh.creation.icosphere(radius=g.sphere.radius, subdivisions=1).vertices
        else:
            continue
        pts.append((T[:3, :3] @ V.T).T + T[:3, 3])
    return np.concatenate(pts) if pts else None


def polys(ref):
    """[(2D polygon in mm (w, l), depth along the palm normal, colour)] and the hand's design kinds if a grammar hand."""
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    urdf = Path(s.urdf_path); urdf = urdf if urdf.is_absolute() else R / urdf
    r = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; n_ax, w_ax, l_ax = (e / np.linalg.norm(e, axis=1)[:, None])
    c = np.asarray(s.palm_center_offset)
    ax_l, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    colour = {}
    sp = json.loads((R / ref).read_text()) if ref.endswith(".spec.json") else {}
    design = v3.hand_from_dict(sp["design"]) if "design" in sp else None
    kids = {}
    for j in r.joint_map.values():
        kids.setdefault(j.parent, []).append((j.child, j.type))
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        base = pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]
        kinds = joint_kinds(s, pose, child_of, ax_l, joints, pad - base)
        if design is not None and fi < len(design.fingers):          # grammar hand: its own kinds (skew included)
            f = design.fingers[fi]
            kinds = [{"flex": "F", "abd": "A", "skew": "S", "roll": "R"}.get(v3.kind_of(f, jt), k) for jt, k in zip(f.joints, kinds)]
        for j, k in zip(joints, kinds):
            stack = [child_of[s.hand_joint_names[j]]]
            while stack:                                                # the joint's child and its fixed-joint descendants
                ln = stack.pop(); colour[ln] = COL.get(k, "#888")
                stack += [ch for ch, typ in kids.get(ln, []) if typ == "fixed"]
    out = []
    for ln in r.link_map:
        P = link_points(r, ln, urdf)
        if P is None: continue
        W = (pose(ln)[:3, :3] @ P.T).T + pose(ln)[:3, 3] - c if ln != s.palm_body_name else P - c
        xy = np.stack([W @ w_ax, W @ l_ax], 1) * 1000; dep = float((W @ n_ax).mean())
        if len(xy) < 3: continue
        try: hull = xy[ConvexHull(xy).vertices]
        except Exception: continue
        out.append((hull, dep, colour.get(ln, COL["palm"] if ln == s.palm_body_name else "#cfcfd4")))
    return out


def main():
    rows = json.loads(sys.argv[1]); outp = sys.argv[2]
    fig, axs = plt.subplots(len(rows), 3, figsize=(13.5, 4.6 * len(rows)), facecolor="white")
    for r_, row in enumerate(rows):
        P = [polys(ref) if ref else None for ref, _ in row["cols"]]
        allxy = np.concatenate([h for p in P if p for h, _, _ in p]); lo, hi = allxy.min(0) - 10, allxy.max(0) + 10
        for c_, ((ref, title), pl) in enumerate(zip(row["cols"], P)):
            ax = axs[r_, c_]; ax.set_aspect("equal"); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
            ax.tick_params(labelsize=7, colors="#666666"); ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
            ax.set_title(title, fontsize=9.5, loc="left", color="#191919")
            if not pl: ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", color="#888"); continue
            for hull, dep, col in sorted(pl, key=lambda t: t[1]):
                ax.add_patch(Polygon(hull, closed=True, facecolor=col, edgecolor="white", lw=0.6, alpha=0.85))
        axs[r_, 0].set_ylabel("mm toward the fingertips", fontsize=8, color="#666666")
    fig.suptitle("Commercial hands vs v14's best design in the same niche (and the v10 replica), viewed from the grasp side at rest\n"
                 "links coloured by their joint: flexion blue, abduction red, skew violet, twist green; palm grey; same mm scale per row",
                 fontsize=10.5, y=1.0)
    fig.tight_layout(); fig.savefig(outp, dpi=110, facecolor="white", bbox_inches="tight"); print("->", outp)


if __name__ == "__main__":
    main()
