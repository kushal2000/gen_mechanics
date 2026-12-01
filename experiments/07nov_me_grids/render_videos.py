"""MP4s from record_rollouts.py: one video per (arm, task), its hands side by side, an oblique view of each hand (links
coloured by joint kind: flexion blue, abduction red, palm grey), the pen (orange, red tip), the goal (translucent green)
and the table, with a live goal counter.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/render_videos.py <rollouts dir> <out dir> [--workers 12]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/06nov_coevolve_v2")]
ARM_NAMES = {"mome": "MOME", "mtme": "MT-ME", "mean": "Mean rule", "lexicase": "Lexicase",
             "mome_cap": "Capped MOME", "mome_cap_lp": "Capped + learning progress"}
EYE = np.array([0.55, -0.75, 0.42])                       # view direction, from the camera to the scene, reversed
FWD = -EYE / np.linalg.norm(EYE)
RIGHT = np.cross(FWD, [0, 0, 1.0]); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FWD)
LIGHT = np.array([0.3, -0.5, 0.8]); LIGHT /= np.linalg.norm(LIGHT)


def rot(xyzw):
    x, y, z, w = xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Hand:
    def __init__(self, spec_rel):
        import trimesh
        import yourdfpy
        from plot_morph_gallery import KIND_RGB, PALM_RGB
        if spec_rel.endswith(".json"):                   # a grammar hand: its design gives the joint kinds
            spec = json.loads((REPO / spec_rel).read_text())
            kinds = {f"f{i}_j{q}": ("flex" if (int(jt["axis"][0]) - int(f.get("roll", 0))) % 180 == 0 else "abd")
                     for i, f in enumerate(spec["design"]["fingers"]) for q, jt in enumerate(f["joints"])}
        else:                                            # a registered vendor hand (SHARPA): kinds from its geometry
            sys.path.insert(0, str(REPO / "experiments/23nov_replica_gap"))
            from isaacsimenvs.common.robots import get_robot_spec
            from make_sharpa_canon import kinds as vendor_kinds
            spec = {"urdf": get_robot_spec(spec_rel).urdf_path}
            kinds = {j: {"F": "flex", "A": "abd", "R": "roll"}[k] for j, k in vendor_kinds(spec_rel).items()}
        urdf = REPO / spec["urdf"] if not Path(spec["urdf"]).is_absolute() else Path(spec["urdf"])
        self.u = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=True, build_collision_scene_graph=False)
        parent_joint = {j.child: j.name for j in self.u.robot.joints if j.type != "fixed"}
        jparent = {j.child: j.parent for j in self.u.robot.joints}
        self.parts = []
        for link in self.u.robot.links:
            l, kind = link.name, None
            while l in jparent:
                if l in parent_joint:
                    kind = kinds.get(parent_joint[l], "flex")
                    break
                l = jparent[l]
            rgb = np.array(KIND_RGB.get(kind, PALM_RGB))
            for vis in link.visuals:
                g = vis.geometry
                if g.box is not None:
                    m = trimesh.creation.box(extents=g.box.size)
                elif g.cylinder is not None:
                    m = trimesh.creation.capsule(radius=g.cylinder.radius, height=g.cylinder.length, count=[10, 6])
                elif g.sphere is not None:
                    m = trimesh.creation.icosphere(radius=g.sphere.radius, subdivisions=1)
                elif g.mesh is not None:
                    fn = Path(g.mesh.filename); fn = fn if fn.is_absolute() else urdf.parent / fn
                    m = trimesh.load(str(fn), force="mesh")
                    if len(m.faces) > 2000:                  # vendor meshes (SHARPA: 218k faces): the hull draws fast
                        m = m.convex_hull
                    if g.mesh.scale is not None:
                        m.apply_scale(np.asarray(g.mesh.scale, float))
                else:
                    continue
                O = vis.origin if vis.origin is not None else np.eye(4)
                v = np.c_[m.vertices, np.ones(len(m.vertices))] @ O.T
                self.parts.append((link.name, v, m.faces, rgb))

    def tris(self, names, q, palm):
        self.u.update_cfg({n: v for n, v in zip(names, q) if n in self.u.actuated_joint_names})
        R, p = rot(palm[3:]), np.asarray(palm[:3])
        T, C = [], []
        for link, v, f, rgb in self.parts:
            w = (v @ self.u.get_transform(link).T)[:, :3] @ R.T + p
            T.append(w[f]); C.append(np.repeat(rgb[None], len(f), 0))
        return np.concatenate(T), np.concatenate(C)


def box_tris(length, d, pose):
    import trimesh
    m = trimesh.creation.box(extents=[length, d, d])
    w = m.vertices @ rot(pose[3:]).T + np.asarray(pose[:3])
    tri = w[m.faces]
    tip = (m.vertices[m.faces][..., 0].mean(1) > length / 2 - 1e-6)
    return tri, tip


def draw(ax, T, C, alpha=1.0, z=0):
    from matplotlib.collections import PolyCollection
    xy = np.stack([T @ RIGHT, T @ UP], -1)
    depth = (T @ FWD).mean(1)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    o = np.argsort(-depth)
    sh = (0.4 + 0.6 * np.abs(n @ LIGHT))[o, None]
    ax.add_collection(PolyCollection(xy[o] * 1000, facecolors=np.clip(C[o] * sh, 0, 1), edgecolors="none",
                                     alpha=alpha, zorder=z))


def render(path_out):
    path, out = path_out
    import imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads(Path(path).read_text())
    R = d["rollouts"]
    hands = [Hand(r["spec"]) for r in R]
    L, D = d["pen"]["length"], d["pen"]["diameter"]
    n = min(len(r["frames"]) for r in R)
    fig, axs = plt.subplots(1, len(R), figsize=(3.2 * len(R), 3.6), facecolor="white")
    writer = imageio.get_writer(out, fps=d["fps"], codec="libx264", quality=7, macro_block_size=8)
    centres = [np.asarray(r["frames"][0]["pen"][:3]) for r in R]
    tops = [r["frames"][0]["pen"][2] - D / 2 for r in R]
    for t in range(n):
        for k, (ax, r, h) in enumerate(zip(axs, R, hands)):
            ax.cla(); ax.set_axis_off()
            fr = r["frames"][t]
            c, top = centres[k], tops[k]
            g = np.array([[c[0] - .2, c[1] - .2, top], [c[0] + .2, c[1] - .2, top], [c[0] + .2, c[1] + .2, top],
                          [c[0] - .2, c[1] + .2, top]])
            draw(ax, np.stack([g[[0, 1, 2]], g[[0, 2, 3]]]), np.array([[0.88, 0.87, 0.84]] * 2), z=0)
            gt, gtip = box_tris(L, D, fr["goal"])
            draw(ax, gt, np.where(gtip[:, None], [0.2, 0.7, 0.3], [0.3, 0.8, 0.4]), alpha=0.35, z=1)
            pt, ptip = box_tris(L, D, fr["pen"])
            HT, HC = h.tris(fr["names"], fr["q"], fr["palm"])
            allT = np.concatenate([pt, HT]); allC = np.concatenate([np.where(ptip[:, None], [0.86, 0.16, 0.16],
                                                                            [0.93, 0.6, 0.1]), HC])
            draw(ax, allT, allC, z=2)
            cx, cy = c @ RIGHT * 1000, (c @ UP) * 1000 + 45
            ax.set_xlim(cx - 170, cx + 170); ax.set_ylim(cy - 170, cy + 170); ax.set_aspect("equal")
            ax.set_title(f"{r['label']}\ngoals: {int(fr['goals'])}", fontsize=8.5, color="#2b2b2b")
        fig.suptitle(f"{ARM_NAMES.get(d['name'].split('__')[0], d['name'])}  ·  {d['task']}  ·  t = {t / d['fps']:.1f} s", fontsize=11,
                     x=0.01, ha="left", fontweight="semibold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    writer.close()
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(Path(a.out) / (p.stem + ".mp4"))) for p in sorted(Path(a.src).glob("*__*.json"))
            if not p.stem.endswith("_manifest")
            if not (Path(a.out) / (p.stem + ".mp4")).exists()]
    with Pool(min(a.workers, max(1, len(jobs)))) as pool:
        for o in pool.imap_unordered(render, jobs):
            print("[render]", o, flush=True)


if __name__ == "__main__":
    main()
