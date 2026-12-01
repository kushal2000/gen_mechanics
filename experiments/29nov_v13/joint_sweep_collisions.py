"""Which body pairs a hand's self-collision check would stop, joint by joint (29 Nov 2026; the user suspected the Wuji
replica's thumb abduction). From the URDF and spec.adjacent_links the sim loads: every collider as a convex point set
(box corners; a cylinder as the capsule the sim makes of it, replace_cylinders_with_capsules: its axis segment + radius;
a mesh as its vertices -- its convex hull, an over-estimate for a concave vendor mesh). Each joint is swept alone over
its limits (others at 0) in 1 deg steps; per direction, the first angle at which a NON-filtered pair of the hand's bodies
interpenetrates (GJK distance minus radii < -tol) is where the sim would stop that joint, and the pair. Also the pairs
already interpenetrating at q = 0 (the rest pose).

    .venv_isaacsim/bin/python experiments/29nov_v13/joint_sweep_collisions.py <spec.json or registered name> [--joints f0_j1 ...]
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import trimesh, yourdfpy
from hand_sampler.grammar.gjk_nb import gjk_distance

ap = argparse.ArgumentParser(); ap.add_argument("hand"); ap.add_argument("--joints", nargs="*")
ap.add_argument("--tol-mm", type=float, default=0.5); ap.add_argument("--step-deg", type=float, default=1.0)
a = ap.parse_args()
if a.hand.endswith(".spec.json"):
    spec = json.loads((R / a.hand).read_text()); urdf = R / spec["urdf"]
else:
    from isaacsimenvs.common.robots import get_robot_spec
    s = get_robot_spec(a.hand)
    spec = {"hand_joint_names": list(s.hand_joint_names), "joint_limits": {k: list(v) for k, v in s.joint_limits.items()},
            "adjacent_links": {k: list(v) for k, v in s.adjacent_links.items()},
            "replace_cylinders_with_capsules": getattr(s, "replace_cylinders_with_capsules", False)}
    urdf = Path(s.urdf_path); urdf = urdf if urdf.is_absolute() else R / urdf
robot = yourdfpy.URDF.load(str(urdf), build_scene_graph=True, load_meshes=False, build_collision_scene_graph=False)
caps = spec.get("replace_cylinders_with_capsules", False)

shapes = {}                                     # link -> [(points in link frame (n,3), radius)]
for ln, link in robot.link_map.items():
    for c in link.collisions:
        T = c.origin if c.origin is not None else np.eye(4)
        g = c.geometry
        if g.box is not None:
            e = np.array(g.box.size) / 2
            P = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * e; r = 0.0
        elif g.cylinder is not None:
            L, rr = g.cylinder.length, g.cylinder.radius
            if caps:
                P, r = np.array([[0, 0, -L / 2], [0, 0, L / 2]]), rr
            else:
                t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring = np.stack([rr * np.cos(t), rr * np.sin(t), np.zeros_like(t)], 1)
                P, r = np.concatenate([ring + [0, 0, -L / 2], ring + [0, 0, L / 2]]), 0.0
        elif g.sphere is not None:
            P, r = np.zeros((1, 3)), g.sphere.radius
        elif g.mesh is not None:
            fn = g.mesh.filename
            p = Path(fn) if Path(fn).is_absolute() else urdf.parent / fn
            m = trimesh.load(str(p), force="mesh")
            sc = np.array(g.mesh.scale) if g.mesh.scale is not None else np.ones(3)
            P, r = m.convex_hull.vertices * sc, 0.0
        else:
            continue
        P = (T[:3, :3] @ P.T).T + T[:3, 3]
        shapes.setdefault(ln, []).append((P.astype(np.float64), r))

adj = spec["adjacent_links"]
links = sorted(shapes)
def filtered(x, y):
    return y in adj.get(x, []) or x in adj.get(y, [])
pairs = [(x, y) for i, x in enumerate(links) for y in links[i + 1:] if not filtered(x, y)]
names = spec["hand_joint_names"]; lim = spec["joint_limits"]

def worst(q: dict):
    robot.update_cfg(q)
    W = {}
    for ln in links:
        T = robot.get_transform(ln)
        W[ln] = [((T[:3, :3] @ P.T).T + T[:3, 3], r) for P, r in shapes[ln]]
    out = []
    for x, y in pairs:
        d = min(gjk_distance(Pa, Pb) - ra - rb for Pa, ra in W[x] for Pb, rb in W[y])
        if d < -a.tol_mm / 1000:
            out.append((d, x, y))
    return sorted(out)

zero = {n: 0.0 for n in robot.actuated_joint_names}
rest = worst(zero)
print(f"{a.hand}: {len(links)} bodies, {len(pairs)} non-filtered pairs; interpenetrating at q=0: "
      + (", ".join(f"{x}-{y} {d * 1000:.1f} mm" for d, x, y in rest) or "none"))
rest_set = {(x, y) for _, x, y in rest}
for n in (a.joints or names):
    lo, hi = lim[n]
    res = []
    for sgn, end in ((-1, lo), (1, hi)):
        hit = None
        for deg in np.arange(a.step_deg, abs(math.degrees(end)) + 1e-9, a.step_deg):
            q = dict(zero); q[n] = sgn * math.radians(deg)
            new = [(d, x, y) for d, x, y in worst(q) if (x, y) not in rest_set]
            if new:
                hit = (sgn * deg, new[0]); break
        res.append(f"{'-' if sgn < 0 else '+'} to {math.degrees(end):+.0f}: " +
                   ("free" if hit is None else f"STOPS at {hit[0]:+.0f} ({hit[1][1]}-{hit[1][2]} {hit[1][0] * 1000:.1f} mm)"))
    print(f"  {n:28s} " + " | ".join(res))

# Filtered palm pairs: does a link the palm ignores pass through the palm? (deepest overlap over each joint's sweep)
palm = next((p for p in ("palm", "l_wrist", "palm_link", "base_link") if p in shapes), None)
if palm:
    fp = [l for l in links if l != palm and filtered(palm, l)]
    print(f"  palm ({palm}) filtered with {fp}: deepest overlap over each sweep (negative = inside the palm)")
    for n in (a.joints or names):
        lo, hi = lim[n]
        best = {}
        for deg in np.arange(math.degrees(lo), math.degrees(hi) + 1e-9, 2.0):
            q = dict(zero); q[n] = math.radians(deg); robot.update_cfg(q)
            Tp = robot.get_transform(palm)
            Wp = [((Tp[:3, :3] @ P.T).T + Tp[:3, 3], r) for P, r in shapes[palm]]
            for l in fp:
                T = robot.get_transform(l)
                d = min(gjk_distance(Pa, (T[:3, :3] @ Pb.T).T + T[:3, 3]) - ra - rb for Pa, ra in Wp for Pb, rb in shapes[l])
                if l not in best or d < best[l][0]:
                    best[l] = (d, deg)
        inside = {l: v for l, v in best.items() if v[0] < -a.tol_mm / 1000}
        if inside:
            print(f"    {n:26s} " + ", ".join(f"{l} {v[0] * 1000:.1f} mm at {v[1]:+.0f} deg" for l, v in inside.items()))
