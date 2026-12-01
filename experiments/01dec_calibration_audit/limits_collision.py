"""Are a vendor hand's joint limits collision-driven? (1 Dec 2026, the coordinator's question.) Each joint is swept alone
(others at 0) PAST its vendor limit out to the grammar's range end (flexion-type -30..90 deg, abduction-type +-30 deg;
types from the URDF-measured digit labels), and the first angle at which a non-filtered pair of the hand's bodies would
interpenetrate (GJK on convex hulls, as experiments/29nov_v13/joint_sweep_collisions.py) is recorded. "free" = no new
self-collision before the grammar's end: that limit is an actuator / mechanical stop, not a collision stop, and the
grammar-trained policy's habits past it are not prevented by the sim's self-collision. Convex hulls over-estimate concave
vendor meshes, so "collision at" errs toward collision-driven.
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/limits_collision.py <hand key> ...
"""
import json, math, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "experiments/30nov_v15_plan/analysis")]
import trimesh, yourdfpy
from hand_sampler.grammar.gjk_nb import gjk_distance
D = R / "assets/urdf/unified_dynamics_commercial_hands"
CAL = {h: ("canonmount" if h in ("shadow", "sharpa") else "canoncmount") for h in
       ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa")}
STEP = 2.0
TOL = 0.5e-3


def run(h):
    import niche_axes as na
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    ref = f"{h}_left_uniform_handonly_{CAL[h]}"
    spec = json.loads((D / h / f"{h}_left_{CAL[h]}.spec.json").read_text())
    urdf = R / spec["urdf"]
    s = get_robot_spec(ref); dg = na.measure(ref)
    kind = {}
    for d, js in zip(dg, finger_layout(s).fingers):
        for lab, j in zip(d["lab"], js):
            kind[s.hand_joint_names[j]] = lab
    robot = yourdfpy.URDF.load(str(urdf), build_scene_graph=True, load_meshes=False, build_collision_scene_graph=False)
    shapes = {}
    for ln, link in robot.link_map.items():
        for c in link.collisions:
            T = c.origin if c.origin is not None else np.eye(4); g = c.geometry
            if g.box is not None:
                e = np.array(g.box.size) / 2; P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * e; r = 0.0
            elif g.sphere is not None:
                P, r = np.zeros((1, 3)), g.sphere.radius
            elif g.cylinder is not None:
                L, rr = g.cylinder.length, g.cylinder.radius; t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring = np.stack([rr * np.cos(t), rr * np.sin(t), np.zeros_like(t)], 1); P, r = np.concatenate([ring + [0, 0, -L / 2], ring + [0, 0, L / 2]]), 0.0
            elif g.mesh is not None:
                p = Path(g.mesh.filename); p = p if p.is_absolute() else urdf.parent / p
                m = trimesh.load(str(p), force="mesh"); sc = np.array(g.mesh.scale) if g.mesh.scale is not None else np.ones(3)
                P, r = m.convex_hull.vertices * sc, 0.0
            else:
                continue
            shapes.setdefault(ln, []).append((((T[:3, :3] @ P.T).T + T[:3, 3]).astype(np.float64), r))
    adj = spec["adjacent_links"]; links = sorted(shapes)
    filt = lambda x, y: y in adj.get(x, []) or x in adj.get(y, [])      # noqa: E731
    pairs = [(x, y) for i, x in enumerate(links) for y in links[i + 1:] if not filt(x, y)]
    act = robot.actuated_joint_names

    def hits(q):
        robot.update_cfg(np.array([q.get(n, 0.0) for n in act]))
        W = {ln: [((robot.get_transform(ln)[:3, :3] @ P.T).T + robot.get_transform(ln)[:3, 3], r) for P, r in shapes[ln]] for ln in links}
        return [(x, y, d) for x, y in pairs for d in [min(gjk_distance(a, b) - ra - rb for a, ra in W[x] for b, rb in W[y])] if d < -TOL]
    rest = {(x, y) for x, y, _ in hits({})}
    lim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
           for j in __import__("xml.etree.ElementTree", fromlist=["x"]).parse(urdf).getroot().iter("joint") if j.find("limit") is not None}
    out = {}
    print(f"== {h}: {len(pairs)} non-filtered pairs; interpenetrating at rest: {len(rest)}", flush=True)
    for n in s.hand_joint_names:
        lo, hi = (math.degrees(v) for v in lim[n]); k = kind.get(n, "?")
        g_lo, g_hi = (-30.0, 30.0) if k == "A" else (-30.0, 90.0)
        row = {"kind": k, "vendor": [round(lo, 1), round(hi, 1)], "grammar": [g_lo, g_hi]}
        for side, start, end in (("lower", lo, g_lo), ("upper", hi, g_hi)):
            if (side == "lower" and start <= end) or (side == "upper" and start >= end):
                row[side] = "vendor reaches the grammar end"; continue
            stepdir = -STEP if side == "lower" else STEP; hit = None
            for deg in np.arange(start + stepdir, end + stepdir / 2, stepdir):
                new = [(x, y, d) for x, y, d in hits({n: math.radians(deg)}) if (x, y) not in rest]
                if new:
                    hit = (round(float(deg)), new[0][0], new[0][1]); break
            row[side] = "free to the grammar end (NOT collision-driven)" if hit is None else f"collides at {hit[0]:+d} ({hit[1]}-{hit[2]})"
        out[n] = row
        print(f"  {n:28s} {k} vendor [{lo:5.0f},{hi:5.0f}] | lower: {row['lower']} | upper: {row['upper']}", flush=True)
    return out


if __name__ == "__main__":
    res = {h: run(h) for h in sys.argv[1:]}
    p = R / "debug_outputs/calibration_audit/limits_collision.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res); p.write_text(json.dumps(old, indent=1))
