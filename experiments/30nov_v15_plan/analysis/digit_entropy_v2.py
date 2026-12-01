"""Digit entropy v2 (30 Nov 2026): every hand (vendor or grammar) measured the same way from its URDF at rest.
Digit signature = per joint, its axis in the digit's own frame (d = base -> fingertip pad, e_f = the last joint's axis
made square to d, e_a = d x e_f) with signs folded (|a.d|, |a.e_f|, |a.e_a|), so a mirrored digit matches; and its
segment lengths (joint origin -> next joint origin -> fingertip pad). Two digits match when the joint counts agree, every
joint pair is within AX_DEG and every segment pair within REL_TOL (floor FLOOR_MM). Types: the partition of digits into
groups whose every pair matches (no chaining) with the fewest groups, ties broken by total dissimilarity.
H = -sum p log2 p over type sizes. Labels F / A / R (within AX_DEG of e_f / e_a / d) else S are for display only."""
import json, sys, collections, itertools
from math import log2
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))
AX_DEG, REL_TOL, FLOOR_MM = 20.0, 0.20, 3.0
USE_LENGTHS = False      # 30 Nov, the user's pick: 'same digit' = same joint structure (count, order, axes); lengths ignored
COS = np.cos(np.radians(AX_DEG))


def sigs(ref):
    from coevolution.evolution.descriptors_v3 import _frames
    from hand_sampler.design_space import joint_axes_and_link_vectors
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    axl, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    out = []
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        P = [pose(child_of[s.hand_joint_names[j]])[:3, 3] for j in joints] + [pad]
        A = [pose(child_of[s.hand_joint_names[j]])[:3, :3] @ axl[j] for j in joints]; A = [a / np.linalg.norm(a) for a in A]
        d = pad - P[0]; d /= np.linalg.norm(d)
        ef = A[-1] - (A[-1] @ d) * d
        if np.linalg.norm(ef) < 1e-6: ef = np.cross(d, [0, 0, 1.0])
        ef /= np.linalg.norm(ef); ea = np.cross(d, ef)
        fold = [np.abs([a @ d, a @ ef, a @ ea]) for a in A]
        lab = "".join("R" if v[0] >= COS else "F" if v[1] >= COS else "A" if v[2] >= COS else "S" for v in fold)
        L = [float(np.linalg.norm(P[k + 1] - P[k]) * 1000) for k in range(len(joints))]
        out.append((lab, [v.tolist() for v in fold], L))
    return out


def dissim(x, y):
    """<= 1 means the digits match; max over joints / segments of (axis angle / AX_DEG, length diff / tolerance)."""
    if len(x[1]) != len(y[1]): return np.inf
    m = 0.0
    for a, b in zip(x[1], y[1]):
        m = max(m, np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))) / AX_DEG)
    if USE_LENGTHS:
        for p, q in zip(x[2], y[2]):
            m = max(m, abs(p - q) / max(REL_TOL * max(p, q), FLOOR_MM))
    return m


def set_partitions(items):
    if not items: yield []; return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for i in range(len(p)): yield p[:i] + [[first] + p[i]] + p[i + 1:]


def partition(sg):
    n = len(sg); D = [[dissim(sg[i], sg[j]) for j in range(n)] for i in range(n)]
    best = None
    for p in set_partitions(list(range(n))):
        if any(D[i][j] > 1 for g in p for i, j in itertools.combinations(g, 2)): continue
        key = (len(p), sum(D[i][j] for g in p for i, j in itertools.combinations(g, 2)))
        if best is None or key < best[0]: best = (key, p)
    return sorted((len(g) for g in best[1]), reverse=True)


def entropy(part):
    n = sum(part); return -sum(c / n * log2(c / n) for c in part)


def one(args):
    i, ref = args
    try:
        sg = sigs(ref); p = partition(sg); return i, p, "".join(x[0] + " " for x in sg)
    except Exception as e:
        return i, None, repr(e)


def bin_of(p):
    """Normalised entropy H / log2(n): modular <= 0.45 ([n], [n-1,1], [3,2], [4,2], [3,3]), diverse >= 0.8 (all distinct,
    [2,1,1,1], [2,1,1,1,1]), specialised in between ([2,1] for 3 fingers; [2,2], [2,1,1]; [3,1,1], [2,2,1]; ...)."""
    n = sum(p)
    h = 0.0 if n < 2 else entropy(p) / log2(n)
    return "modular" if h <= 0.45 else ("diverse" if h >= 0.8 else "specialised")


if __name__ == "__main__":
    print(f"settings: axis {AX_DEG} deg, length {REL_TOL:.0%} (floor {FLOOR_MM} mm), no chaining\n\nCOMMERCIAL")
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        ref = f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount")
        sg = sigs(ref); p = partition(sg)
        print(f"  {h:8s} {str(p):12s} H {entropy(p):.2f}  {bin_of(p):11s}  " + "  ".join(f"{x[0]}{[round(v) for v in x[2]]}" for x in sg))
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    res = {}
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]
        lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as pool:
            out = pool.map(one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16)
        bad = [o for o in out if o[1] is None]
        if bad: print(f"  gen {g}: {len(bad)} failed, e.g. {bad[0]}")
        res[g] = {i: (p, k) for i, p, k in out if p is not None}
        byn = collections.defaultdict(list)
        for i, (p, k) in res[g].items(): byn[sum(p)].append((bin_of(p), tuple(p), lab.get(i, [np.nan])[0], k))
        print(f"\nv14 gen {g} trained designs")
        for n in sorted(byn):
            v = byn[n]; tot = len(v)
            cells = []
            for b in ("modular", "specialised", "diverse"):
                s = [x[2] for x in v if x[0] == b]
                cells.append(f"{b} {len(s) / tot:4.0%} (own {np.nanmean(s) if s else float('nan'):.2f})")
            print(f"  {n} fingers ({tot:4d}): " + ", ".join(cells) + f";  top {collections.Counter(x[1] for x in v).most_common(3)}")
    lbl = collections.Counter(c for (p, k) in res[10].values() for c in k.replace(" ", ""))
    print("\ngen-10 joint labels (display): " + ", ".join(f"{c} {v / sum(lbl.values()):.0%}" for c, v in lbl.most_common()))
    json.dump({str(g): {i: v[0] for i, v in r.items()} for g, r in res.items()}, open(Path(__file__).with_name("digit_entropy_v2.json"), "w"))
