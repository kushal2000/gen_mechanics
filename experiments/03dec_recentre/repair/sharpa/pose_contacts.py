"""Self-contact rate over random hand poses (3 Dec 2026, SHARPA repair). Each joint drawn uniformly in
(URDF limits ∩ the policy's window: flexion -30..90, abduction / roll +-30 deg, measured from q = 0); for every pair of
links NOT filtered by the spec's adjacent_links, convex-hull interpenetration > 1 mm counts as a contact.
Reports the share of poses with any finger-finger, thumb-finger, thumb-palm, finger-palm contact.
    .venv_isaacsim/bin/python pose_contacts.py <spec.json> ...  [N poses, default 300]"""
import itertools, math, sys, json
from pathlib import Path
import numpy as np, yourdfpy, trimesh
from scipy.spatial import ConvexHull
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
N = 200; np.random.seed(0)


def local_hulls(r, s):
    out = {}
    for link, L in r.link_map.items():
        for col in L.collisions:
            m = F.mesh_of(col.geometry, s.urdf_path)
            if m is None or len(m.vertices) < 4: continue
            T = col.origin if col.origin is not None else np.eye(4)
            V = (T[:3, :3] @ m.vertices.T + T[:3, 3:4]).T
            try: h = ConvexHull(V)
            except Exception: continue
            tm = trimesh.Trimesh(vertices=V, faces=h.simplices)
            out.setdefault(link, []).append((h.equations, np.vstack([V[h.vertices], tm.sample(150)])))
    return out


def world(H, M):
    out = []
    for eq, P in H:
        Pw = P @ M[:3, :3].T + M[:3, 3]
        n = eq[:, :3] @ M[:3, :3].T; d = eq[:, 3] - n @ M[:3, 3]
        out.append((np.c_[n, d], Pw))
    return out


def depth(A, B):
    d = 0.0
    for eqa, pa in A:
        for eqb, pb in B:
            for eq, P in ((eqa, pb), (eqb, pa)):
                sd = (P @ eq[:, :3].T + eq[:, 3]).max(1)
                if sd.min() < 0: d = max(d, -sd.min() * 1000)
    return d


def kind_window(name):
    n = name.lower()
    return (-30, 30) if ("aa" in n.split("_")[-1] or "abd" in n) else (-30, 90)


def group(link):
    l = link.lower()
    for f in ("thumb", "index", "middle", "ring", "pinky"):
        if f in l: return f
    return "palm"


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".json")]
    for f in files:
        s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
        adj = {k: set(v) for k, v in dict(s.adjacent_links).items()}; H = local_hulls(r, s)
        pairs = [(a, b) for a, b in itertools.combinations(sorted(H), 2) if not (b in adj.get(a, set()) or a in adj.get(b, set()))]
        rng = np.random.default_rng(0); cnt = {}; anyc = 0
        for _ in range(N):
            cfg = {}
            for j in s.hand_joint_names:
                J = r.joint_map[j]; w = np.radians(kind_window(j)); lo, hi = max(J.limit.lower, w[0]), min(J.limit.upper, w[1])
                cfg[j] = rng.uniform(lo, hi) if hi > lo else (lo + hi) / 2
            r.update_cfg(cfg); Wd = {k: world(v, r.get_transform(k, r.base_link)) for k, v in H.items()}
            hit = set()
            for a, b in pairs:
                ga, gb = group(a), group(b)
                if ga == gb and ga != "palm": continue          # same-finger pairs: skip (joint stops)
                if depth(Wd[a], Wd[b]) > 1.0: hit.add("-".join(sorted([ "finger" if g not in ("thumb", "palm") else g for g in (ga, gb)])) if not (ga not in ("thumb","palm") and gb not in ("thumb","palm")) else "finger-finger")
            for h in hit: cnt[h] = cnt.get(h, 0) + 1
            anyc += bool(hit)
        print(f"{Path(f).name:40s} any {anyc / N:.0%}  " + "  ".join(f"{k} {v / N:.0%}" for k, v in sorted(cnt.items())), flush=True)


if __name__ == "__main__":
    main()
