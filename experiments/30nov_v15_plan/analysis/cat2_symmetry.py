"""Category 2 (symmetry), gen 10 vs commercial (30 Nov 2026). For the best mirror line (and the best rotation), which term
breaks the match: digit type (no same-type partner), base position (POS_MM), direction (ANG_DEG) or elevation (ANG_DEG).
Digit types = structure-only identity (digit_entropy_v2.USE_LENGTHS = False)."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from niche_axes import measure, types, symmetry, POS_MM, ANG_DEG, _angdiff


def best(B, TH, EL, T, maps):
    """min over transforms of the max normalised error; returns (err, cause, err_ignoring_types)"""
    out, out_nt = (np.inf, None), np.inf
    for B2, TH2 in maps:
        n = len(T); C = np.zeros((n, n, 3))
        for i in range(n):
            for j in range(n):
                C[i, j] = [np.linalg.norm(B2[i] - B[j]) / POS_MM, _angdiff(TH2[i], TH[j]) / ANG_DEG, abs(EL[i] - EL[j]) / ANG_DEG]
        M = C.max(2)
        r, c = linear_sum_assignment(M); out_nt = min(out_nt, M[r, c].max())
        Mt = np.where(np.equal.outer(T, T), M, 1e6); r, c = linear_sum_assignment(Mt); e = Mt[r, c].max()
        if e < out[0]:
            k = int(np.argmax(Mt[r, c])); cause = "type" if e >= 1e6 else ["position", "direction", "elevation"][int(np.argmax(C[r[k], c[k]]))]
            out = (e, cause)
    return out[0], out[1], out_nt


def analyse(ref):
    dg = measure(ref); t, p = types(dg); cls, _, k = symmetry(dg, t)
    B = np.array([d["base"] for d in dg]); TH = np.array([d["theta"] for d in dg]); EL = np.array([d["elev"] for d in dg])
    c = B.mean(0); X = B - c; T = np.array(t)
    mir = [(c + X @ np.array([[np.cos(2 * f), np.sin(2 * f)], [np.sin(2 * f), -np.cos(2 * f)]]).T, 2 * (90 - np.degrees(f)) - TH)
           for f in np.radians(np.arange(0, 180, 2))]
    rot = []
    for kk in range(2, len(dg) + 1):
        a = 2 * np.pi / kk; Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); rot.append((c + X @ Rm.T, TH - np.degrees(a)))
    me, mc, mnt = best(B, TH, EL, T, mir); re, rc, rnt = best(B, TH, EL, T, rot)
    # with the most different digit removed (does the rest of the hand mirror?)
    rest = None
    if len(dg) >= 3:
        errs = []
        for drop in range(len(dg)):
            keep = [i for i in range(len(dg)) if i != drop]; Bk = B[keep]; ck = Bk.mean(0); Xk = Bk - ck
            mk = [(ck + Xk @ np.array([[np.cos(2 * f), np.sin(2 * f)], [np.sin(2 * f), -np.cos(2 * f)]]).T, 2 * (90 - np.degrees(f)) - TH[keep])
                  for f in np.radians(np.arange(0, 180, 2))]
            errs.append(best(Bk, TH[keep], EL[keep], T[keep], mk)[0])
        rest = float(min(errs))
    return dict(n=len(dg), cls=cls, mirror=float(me), mirror_cause=mc, mirror_layout=float(mnt), rot=float(re), rot_cause=rc,
                mirror_minus_one=rest, partition=p)


def _one(a): return a[0], analyse(a[1])


if __name__ == "__main__":
    com = {h: analyse(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount"))
           for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa")}
    print("COMMERCIAL  (errors: 1 = at tolerance, 10 mm / 20 deg)")
    for h, v in com.items():
        print(f"  {h:8s} {v['cls']:10s} mirror {min(v['mirror'], 99):5.2f} broken by {v['mirror_cause'] or '-':9s} | layout-only mirror {v['mirror_layout']:5.2f}"
              f" | mirror after dropping one digit {v['mirror_minus_one']:5.2f}")
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    ids = [x["id"] for x in json.load(open(RUN / "gen_0010/manifest.json"))["hands"]]
    lab = json.load(open(RUN / "gen_0010/labels.json"))
    with Pool(10) as pool: g = dict(pool.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16))
    json.dump({"commercial": com, "gen10": g}, open(Path(__file__).with_name("cat2_symmetry.json"), "w"))
    for n in range(2, 7):
        v = [x for x in g.values() if x["n"] == n]; cl = collections.Counter(x["cls"] for x in v)
        cause = collections.Counter(x["mirror_cause"] for x in v if x["mirror"] > 1)
        lay = np.mean([x["mirror_layout"] <= 1 for x in v])
        m1 = np.mean([x["mirror_minus_one"] is not None and x["mirror_minus_one"] <= 1 for x in v])
        print(f"gen 10, {n} fingers ({len(v)}): " + ", ".join(f"{k} {cl[k] / len(v):.0%}" for k in ("radial", "bilateral", "asymmetric"))
              + f" | mirror broken by: " + ", ".join(f"{k} {c / max(1, sum(cause.values())):.0%}" for k, c in cause.most_common())
              + f" | layout-only bilateral {lay:.0%} | bilateral after dropping one digit {m1:.0%}")
