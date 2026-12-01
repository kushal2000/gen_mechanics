"""Digit entropy (30 Nov 2026): how alike a hand's digits are. A digit's signature is intrinsic (placement and direction on the
palm excluded): its joint-kind sequence (flexion F / abduction A / skew S / twist R, relative to the digit's own roll) and its
segment lengths. Two digits are the same type when the kind sequences match and every segment length is within TOL_MM.
Types = connected components; entropy H = -sum p log2 p over type shares (0 = all copies, log2 n = all distinct)."""
import json, sys, collections
from math import log2
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))
TOL_MM = 10.0
WITH_TILT = "--tilt" in sys.argv


def same(a, b):
    (ka, la), (kb, lb) = a, b
    return ka == kb and len(la) == len(lb) and all(abs(x - y) <= TOL_MM for x, y in zip(la, lb))


def partition(sigs):
    n = len(sigs); lab = list(range(n))
    def find(i):
        while lab[i] != i: i = lab[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if same(sigs[i], sigs[j]): lab[find(j)] = find(i)
    return sorted(collections.Counter(find(i) for i in range(n)).values(), reverse=True)


def entropy(part):
    n = sum(part); return -sum(c / n * log2(c / n) for c in part)


def grammar_sigs(design):
    from hand_sampler.grammar import v3
    h = v3.hand_from_dict(design); K = {"flex": "F", "abd": "A", "skew": "S", "roll": "R"}
    out = []
    for f in h.fingers:
        ks = "".join(K.get(v3.kind_of(f, j), "?") + (f"{(int(j.axis[0]) - v3.roll_of(f)) % 180}/{int(j.axis[1])}" if v3.kind_of(f, j) == "skew" else "") for j in f.joints)
        out.append((ks + (f"|t{f.tilt}" if WITH_TILT else ""), [j.length for j in f.joints]))
    return out


def urdf_sigs(ref):
    from coevolution.evolution.descriptors_v3 import _frames, joint_kinds
    from hand_sampler.design_space import joint_axes_and_link_vectors
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    axl, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    out = []
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        P = [pose(child_of[s.hand_joint_names[j]])[:3, 3] for j in joints] + [pad]
        L = [np.linalg.norm(P[k + 1] - P[k]) * 1000 for k in range(len(joints))]
        out.append(("".join(joint_kinds(s, pose, child_of, axl, joints, pad - P[0])), [round(x) for x in L]))
    return out


if __name__ == "__main__":
    from hand_sampler.grammar import v3
    v3.configure("v10")
    print("COMMERCIAL (kinds | segment lengths mm -> type partition, entropy bits)")
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        sg = urdf_sigs(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount"))
        p = partition(sg); print(f"  {h:8s} {p}  H {entropy(p):.2f} / max {log2(len(sg)):.2f}   " + "  ".join(f"{k}{l}" for k, l in sg))
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]
        lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        byn = collections.defaultdict(list)
        for i in ids:
            sg = grammar_sigs(reg[i]["design"]); p = partition(sg); n = len(sg)
            byn[n].append((entropy(p) / log2(n), tuple(p), lab.get(i, [np.nan])[0]))
        print(f"\nv14 gen {g} trained designs: normalised entropy H / log2(n)")
        for n in sorted(byn):
            v = byn[n]; e = np.array([x[0] for x in v]); s = np.array([x[2] for x in v])
            parts = collections.Counter(x[1] for x in v).most_common(3)
            lo, mid, hi = e <= 0.34, (e > 0.34) & (e < 0.99), e >= 0.99
            print(f"  {n} fingers ({len(v)}): copies-ish H<=0.34 {lo.mean():.0%} (own {np.nanmean(s[lo]) if lo.any() else float('nan'):.2f}), "
                  f"mid {mid.mean():.0%} (own {np.nanmean(s[mid]) if mid.any() else float('nan'):.2f}), all distinct {hi.mean():.0%} "
                  f"(own {np.nanmean(s[hi]) if hi.any() else float('nan'):.2f});  top partitions {parts}")
