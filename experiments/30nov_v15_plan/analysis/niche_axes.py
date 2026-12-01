"""Candidate niche axes (30 Nov 2026), every hand measured the same way from its URDF at rest:
  digit entropy  - see digit_entropy_v2.py (types = no-chaining groups of matching digits; bins on H / log2 n)
  symmetry       - digits as (base point in the palm plane, in-plane direction, out-of-plane elevation, type); bilateral
                   if a mirror line through the base centroid maps each digit onto a same-type digit within POS_MM and
                   ANG_DEG; radial if a rotation by 360/k (k >= 2, no mirror; or k >= 3) does; else asymmetric
  joint plan     - per digit, 'mobility' joints = axis more than AX_DEG off the digit's last joint axis (not part of the
                   distal hinge chain); mobility extent = position of the farthest one along the digit (0 base .. 1 tip);
                   hand value = max over digits (-1 when there is none: hinges only)."""
import json, sys, collections, itertools
from math import log2
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from digit_entropy_v2 import dissim, set_partitions, entropy, AX_DEG
POS_MM, ANG_DEG = 10.0, 20.0
COS = np.cos(np.radians(AX_DEG))


def measure(ref):
    from coevolution.evolution.descriptors_v3 import _frames
    from hand_sampler.design_space import joint_axes_and_link_vectors
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    axl, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; n_ax, w_ax, l_ax = (e / np.linalg.norm(e, axis=1)[:, None])
    digits = []
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        P = [pose(child_of[s.hand_joint_names[j]])[:3, 3] for j in joints] + [pad]
        A = [pose(child_of[s.hand_joint_names[j]])[:3, :3] @ axl[j] for j in joints]; A = [a / np.linalg.norm(a) for a in A]
        d = pad - P[0]; d /= np.linalg.norm(d)
        ef = A[-1] - (A[-1] @ d) * d
        if np.linalg.norm(ef) < 1e-6: ef = np.cross(d, n_ax)
        ef /= np.linalg.norm(ef); ea = np.cross(d, ef)
        fold = [np.abs([a @ d, a @ ef, a @ ea]).tolist() for a in A]
        L = [float(np.linalg.norm(P[k + 1] - P[k]) * 1000) for k in range(len(joints))]
        cum = np.concatenate([[0], np.cumsum(L)])[:-1] / max(sum(L), 1e-9)
        mob = [cum[k] for k, a in enumerate(A) if abs(a @ A[-1]) < COS]
        kn = max([k for k, a in enumerate(A) if abs(a @ A[-1]) < COS], default=0)      # knuckle: where base mobility ends
        lab = "".join("R" if v[0] >= COS else "F" if v[1] >= COS else "A" if v[2] >= COS else "S" for v in fold)
        dd = pad - P[0]
        digits.append(dict(lab=lab, fold=fold, L=L, base=[float((P[0] @ w_ax) * 1000), float((P[0] @ l_ax) * 1000)],
                           knuckle=[float((P[kn] @ w_ax) * 1000), float((P[kn] @ l_ax) * 1000)],
                           theta=float(np.degrees(np.arctan2(dd @ w_ax, dd @ l_ax))),
                           elev=float(np.degrees(np.arcsin(np.clip(d @ n_ax, -1, 1)))), mob=float(max(mob)) if mob else -1.0))
    return digits


def types(digits):
    sg = [(d["lab"], d["fold"], d["L"]) for d in digits]; n = len(sg)
    D = [[dissim(sg[i], sg[j]) for j in range(n)] for i in range(n)]; best = None
    for p in set_partitions(list(range(n))):
        if any(D[i][j] > 1 for g in p for i, j in itertools.combinations(g, 2)): continue
        key = (len(p), sum(D[i][j] for g in p for i, j in itertools.combinations(g, 2)))
        if best is None or key < best[0]: best = (key, p)
    t = [0] * n
    for k, g in enumerate(best[1]):
        for i in g: t[i] = k
    return t, sorted((len(g) for g in best[1]), reverse=True)


def _angdiff(a, b): return abs((a - b + 180) % 360 - 180)


def _fits(B, TH, EL, T, B2, TH2):
    """max normalised error of the best type-respecting assignment of transformed digits onto the originals"""
    n = len(T); C = np.full((n, n), 1e6)
    for i in range(n):
        for j in range(n):
            if T[i] != T[j]: continue
            C[i, j] = max(np.linalg.norm(B2[i] - B[j]) / POS_MM, _angdiff(TH2[i], TH[j]) / ANG_DEG, abs(EL[i] - EL[j]) / ANG_DEG)
    r, c = linear_sum_assignment(C)
    return float(C[r, c].max())


def symmetry(digits, t):
    B = np.array([d["base"] for d in digits]); TH = np.array([d["theta"] for d in digits]); EL = np.array([d["elev"] for d in digits])
    c = B.mean(0); X = B - c; n = len(digits)
    mir = min(_fits(B, TH, EL, t, c + X @ np.array([[np.cos(2 * f), np.sin(2 * f)], [np.sin(2 * f), -np.cos(2 * f)]]).T,
                    # mirror across the line at angle phi (palm coords x = w, y = l); a direction theta measured from +l
                    # toward +w mirrors to (2 * (90 - phi_deg) - theta)
                    2 * (90 - np.degrees(f)) - TH) for f in np.radians(np.arange(0, 180, 2)))
    rot = {}
    for k in range(2, n + 1):
        a = 2 * np.pi / k; Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        # rotating palm coords (w, l) by +a turns a direction measured from +l toward +w by -a
        rot[k] = _fits(B, TH, EL, t, c + X @ Rm.T, TH - np.degrees(a))
    k_rad = max([k for k, v in rot.items() if v <= 1], default=0)
    if k_rad >= 3 or (k_rad == 2 and mir > 1): cls = "radial"
    elif mir <= 1: cls = "bilateral"
    else: cls = "asymmetric"
    return cls, mir, k_rad


def plan(digits, base_frac=0.5):
    m = max(d["mob"] for d in digits)
    return ("hinges only" if m < 0 else "base mobility" if m <= base_frac else "distributed"), m


def ent_bin(p):
    """Structural digit-identity bins (30 Nov): uniform = one digit type; modular = a module of identical digits covering at
    least half the hand (and >= 2 digits) plus specialists; mosaic = no such module."""
    n = sum(p)
    if len(p) == 1: return "uniform"
    return "modular" if p[0] >= max(2, n / 2) else "mosaic"


def describe(ref):
    try:
        dg = measure(ref); t, p = types(dg); sym, mir, k = symmetry(dg, t); pl, m = plan(dg)
        return dict(fingers=len(dg), partition=p, entropy=ent_bin(p), symmetry=sym, mirror_err=round(mir, 2), rot_k=k,
                    plan=pl, mobility=round(m, 2), mob_per_digit=[round(d["mob"], 2) for d in dg], labels=[d["lab"] for d in dg])
    except Exception as e:
        return {"error": repr(e)}


def _one(a): return a[0], describe(a[1])


if __name__ == "__main__":
    print("COMMERCIAL")
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        d = describe(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount"))
        print(f"  {h:8s} {d['entropy']:11s} {d['symmetry']:10s} (mirror err {d['mirror_err']:5.2f}, C{d['rot_k']})  {d['plan']:13s} "
              f"mobility {d['mobility']:5.2f} per digit {d['mob_per_digit']}  {d['labels']}")
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json")); out = {}
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]
        lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as pool: res = dict(pool.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16))
        for i in res: res[i]["own"] = lab.get(i, [None])[0]
        out[g] = res
    json.dump(out, open(Path(__file__).with_name("niche_axes_v14.json"), "w"))
    print("-> niche_axes_v14.json")
