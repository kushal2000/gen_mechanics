"""Rest-pose self-collision audit (3 Dec 2026): for each finger-base-convention vendor hand, every pair of hand links
that is NOT collision-filtered (spec adjacent_links) and whose collision hulls interpenetrate at q = 0 by > 0.5 mm
(convex half-space test on surface samples, both directions). Such pairs push on each other from the first step.
    .venv_isaacsim/bin/python experiments/03dec_recentre/rest_overlap_audit.py  -> rest_overlaps.json"""
import itertools, json, sys
from pathlib import Path
import numpy as np, yourdfpy, trimesh
from scipy.spatial import ConvexHull
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
FB = R / "debug_outputs/recentre_03dec/fb"


def hulls(r, s):
    out = {}
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = F.mesh_of(col.geometry, s.urdf_path)
            if m is None or len(m.vertices) < 4: continue
            T = col.origin if col.origin is not None else np.eye(4)
            V = ((M @ T)[:3, :3] @ m.vertices.T + (M @ T)[:3, 3:4]).T
            try:
                h = ConvexHull(V)
            except Exception:
                continue
            tm = trimesh.Trimesh(vertices=V, faces=h.simplices)
            out.setdefault(link, []).append((h.equations, np.vstack([V, tm.sample(300)])))
    return out


def depth(A, B):
    d = 0.0
    for eqa, pa in A:
        for eqb, pb in B:
            for eq, P in ((eqa, pb), (eqb, pa)):
                sd = (P @ eq[:, :3].T + eq[:, 3]).max(1)
                if sd.min() < 0: d = max(d, -sd.min() * 1000)
    return d


def main():
    res = {}
    for f in sorted(FB.glob("*_fb.spec.json")):
        s = get_robot_spec(str(f)); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
        adj = {k: set(v) for k, v in dict(s.adjacent_links).items()}; H = hulls(r, s); bad = []
        for a, b in itertools.combinations(sorted(H), 2):
            if b in adj.get(a, set()) or a in adj.get(b, set()): continue
            d = depth(H[a], H[b])
            if d > 0.5: bad.append((a, b, round(d, 1)))
        res[f.name.replace("_fb.spec.json", "")] = bad
        print(f"{f.name.replace('_fb.spec.json',''):8s} {len(bad)} unfiltered pairs overlapping at rest" + "".join(f"\n    {a} <-> {b}: {d} mm" for a, b, d in bad))
    (R / "experiments/03dec_recentre/rest_overlaps.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
