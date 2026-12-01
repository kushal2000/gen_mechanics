"""Symmetry v2 (30 Nov 2026): layout only (digit types are category 1, not counted again), each digit placed at its knuckle
(the last joint off the distal hinge chain's axis, or joint 0), with its in-palm direction and elevation. Ladder:
radial (a rotation by 360/k, k >= 2, maps the digits onto themselves; k = 2 only without a mirror) > bilateral (a mirror
line through the knuckle centroid does) > one-digit-broken (bilateral after removing one digit; >= 3 digits) > asymmetric.
Tolerances POS_MM / ANG_DEG (1.0 = at tolerance)."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
import niche_axes as na
POS_MM, ANG_DEG = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0, float(sys.argv[2]) if len(sys.argv) > 2 else 20.0


def _err(B, TH, EL, B2, TH2):
    n = len(B); C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = max(np.linalg.norm(B2[i] - B[j]) / POS_MM, na._angdiff(TH2[i], TH[j]) / ANG_DEG, abs(EL[i] - EL[j]) / ANG_DEG)
    r, c = linear_sum_assignment(C); return float(C[r, c].max())


def mirror(B, TH, EL):
    c = B.mean(0); X = B - c
    return min(_err(B, TH, EL, c + X @ np.array([[np.cos(2 * f), np.sin(2 * f)], [np.sin(2 * f), -np.cos(2 * f)]]).T,
                    2 * (90 - np.degrees(f)) - TH) for f in np.radians(np.arange(0, 180, 2)))


def rotation(B, TH, EL):
    c = B.mean(0); X = B - c; ok = []
    for k in range(2, len(B) + 1):
        a = 2 * np.pi / k; Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        if _err(B, TH, EL, c + X @ Rm.T, TH - np.degrees(a)) <= 1: ok.append(k)
    return max(ok, default=0)


def classify(dg):
    B = np.array([d["knuckle"] for d in dg]); TH = np.array([d["theta"] for d in dg]); EL = np.array([d["elev"] for d in dg]); n = len(dg)
    m = mirror(B, TH, EL); k = rotation(B, TH, EL)
    m1 = min((mirror(B[[i for i in range(n) if i != j]], TH[[i for i in range(n) if i != j]], EL[[i for i in range(n) if i != j]]), j)
             for j in range(n)) if n >= 3 else (np.inf, -1)
    if k >= 3 or (k == 2 and m > 1): cls = "radial"
    elif m <= 1: cls = "bilateral"
    elif m1[0] <= 1: cls = "one-digit-broken"
    else: cls = "asymmetric"
    return dict(cls=cls, mirror=round(m, 2), mirror_minus_one=round(float(m1[0]), 2), dropped=dg[m1[1]]["lab"] if m1[1] >= 0 else None, rot_k=k)


def _one(a):
    try: return a[0], classify(na.measure(a[1]))
    except Exception as e: return a[0], {"cls": "error", "e": repr(e)}


if __name__ == "__main__":
    print(f"tolerance {POS_MM} mm / {ANG_DEG} deg; layout only, knuckle positions")
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        v = classify(na.measure(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount")))
        print(f"  {h:8s} {v['cls']:16s} mirror {v['mirror']:5.2f}  minus one {v['mirror_minus_one']:5.2f} (drop {v['dropped']})")
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]; lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as pool: res = dict(pool.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16))
        print(f"gen {g}")
        for n in range(2, 7):
            v = [(res[i]["cls"], lab.get(i, [np.nan])[0]) for i in ids if len(reg[i]["design"]["fingers"]) == n]
            c = collections.Counter(x[0] for x in v)
            print(f"  {n}: " + ", ".join(f"{k} {c[k] / len(v):4.0%}" + (f" ({np.mean([s for x, s in v if x == k]):.2f})" if c[k] and g == 10 else "")
                                       for k in ("radial", "bilateral", "one-digit-broken", "asymmetric")) + (f", errors {c['error']}" if c["error"] else ""))
        json.dump(res, open(Path(__file__).with_name(f"symmetry_v2_g{g}_{int(POS_MM)}mm.json"), "w"))
