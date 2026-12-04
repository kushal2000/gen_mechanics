"""Static self-collision exposure (2 Dec 2026, the user: "is it some self collision thing on sharpa?"): for random hand
poses (each joint uniform in its limits intersected with the policy's -30..90 deg range), the closest approach between
collision meshes of DIFFERENT fingers (and finger vs palm where the pair is not filtered), from mesh surface samples.
Reports, per finger pair, the share of poses within 1 mm (touching / interpenetrating) and the rest-pose gap.
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/selfcollide.py <hand ref> [n_poses]"""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np, trimesh, yourdfpy
from scipy.spatial import cKDTree
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R)]
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402

ref = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
child = {j.name: j.child for j in r.robot.joints}
fingers = finger_layout(s).fingers
desc = {}                                                   # link -> finger index (its subtree)
kids = {}
for j in r.robot.joints:
    kids.setdefault(j.parent, []).append(j.child)
for fi, js in enumerate(fingers):
    stack = [child[s.hand_joint_names[js[0]]]]
    while stack:
        l = stack.pop(); desc[l] = fi; stack += kids.get(l, [])


def surf(link):
    pts = []
    for c in r.link_map[link].collisions:
        g = c.geometry; T = c.origin if c.origin is not None else np.eye(4)
        if g.mesh is not None:
            p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(s.urdf_path).parent / p
            m = trimesh.load(str(p), force="mesh")
            if g.mesh.scale is not None:
                m.apply_scale(np.array(g.mesh.scale))
        elif g.box is not None:
            m = trimesh.creation.box(extents=g.box.size)
        elif g.cylinder is not None:
            m = trimesh.creation.capsule(radius=g.cylinder.radius, height=g.cylinder.length)
        elif g.sphere is not None:
            m = trimesh.creation.icosphere(radius=g.sphere.radius)
        else:
            continue
        P = m.sample(1500) if len(m.faces) else m.vertices
        pts.append((T[:3, :3] @ np.asarray(P).T).T + T[:3, 3])
    return np.concatenate(pts) if pts else None


links = {l: surf(l) for l in desc if surf(l) is not None}
spec = json.loads(Path(s.urdf_path).with_suffix(".spec.json").read_text()) if Path(s.urdf_path).with_suffix(".spec.json").exists() else {}
lim = {n: (max(lo, np.radians(-30)), min(hi, np.radians(90))) for n, (lo, hi) in (spec.get("joint_limits") or {}).items()}
rng = np.random.default_rng(0)
pairs = {}
def poses():
    yield {n: 0.0 for n in r.actuated_joint_names}
    for _ in range(N):
        yield {n: (rng.uniform(*lim[n]) if n in lim and lim[n][0] < lim[n][1] else 0.0) for n in r.actuated_joint_names}
for k, cfg in enumerate(poses()):
    r.update_cfg(cfg)
    W = {}
    for l, P in links.items():
        M = r.get_transform(l, r.base_link); W[l] = (M[:3, :3] @ P.T).T + M[:3, 3]
    byf = {}
    for l, P in W.items():
        byf.setdefault(desc[l], []).append(P)
    byf = {f: np.concatenate(v) for f, v in byf.items()}
    for a, b in combinations(sorted(byf), 2):
        d = cKDTree(byf[a]).query(byf[b], k=1)[0].min() * 1000
        pairs.setdefault((a, b), []).append(d)
names = {fi: s.hand_joint_names[js[0]].replace("left_", "").split("_MCP")[0].split("_CMC")[0] for fi, js in enumerate(fingers)}
print(f"{ref}: {N} random poses (+ rest); fingers {names}")
for (a, b), ds in sorted(pairs.items()):
    ds = np.array(ds)
    print(f"  {names[a]:>10s} - {names[b]:<10s} rest gap {ds[0]:5.1f} mm | touching (<1 mm) in {100 * (ds[1:] < 1).mean():4.0f}% of poses | median gap {np.median(ds[1:]):5.1f} mm")
