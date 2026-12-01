"""Category 1 (digit identity), gen 10 vs commercial (30 Nov 2026): group sizes, why digits fail to match (joint count /
axis / length), how close the nearest other digit is, and whether the odd digit out points sideways like a thumb."""
import json, sys, collections, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from niche_axes import measure, types
from digit_entropy_v2 import AX_DEG, REL_TOL, FLOOR_MM


def why(a, b):
    if len(a["L"]) != len(b["L"]): return "joint count"
    ax = max(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1))) for x, y in zip(a["fold"], b["fold"])) / AX_DEG
    ln = max(abs(p - q) / max(REL_TOL * max(p, q), FLOOR_MM) for p, q in zip(a["L"], b["L"]))
    if ax <= 1 and ln <= 1: return "match"
    return "axes only" if ln <= 1 else ("lengths only" if ax <= 1 else "axes + lengths")


def analyse(ref):
    dg = measure(ref); t, p = types(dg); n = len(dg)
    reasons = collections.Counter(why(dg[i], dg[j]) for i, j in itertools.combinations(range(n), 2))
    # odd digits: types of size 1 when the largest type has >= 2 digits; their direction vs the largest type's mean direction
    big = collections.Counter(t).most_common(1)[0]
    odd_dev = []
    if big[1] >= 2:
        ref_th = np.degrees(np.angle(np.mean([np.exp(1j * np.radians(d["theta"])) for d, k in zip(dg, t) if k == big[0]])))
        odd_dev = [abs((d["theta"] - ref_th + 180) % 360 - 180) for d, k in zip(dg, t) if collections.Counter(t)[k] == 1]
    lens = [sum(d["L"]) for d in dg]; nj = [len(d["L"]) for d in dg]
    return dict(n=n, p=p, reasons=dict(reasons), odd_dev=odd_dev, len_cv=float(np.std(lens) / np.mean(lens)),
                nj=nj, labels=[d["lab"] for d in dg])


def _one(a): return a[0], analyse(a[1])


if __name__ == "__main__":
    out = {"commercial": {}}
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        out["commercial"][h] = analyse(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount"))
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    ids = [x["id"] for x in json.load(open(RUN / "gen_0010/manifest.json"))["hands"]]
    with Pool(10) as pool: out["gen10"] = dict(pool.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16))
    json.dump(out, open(Path(__file__).with_name("cat1_digit_identity.json"), "w"))
    for name, S in (("COMMERCIAL (8)", list(out["commercial"].values())), ("GEN 10, 4-5 fingers", [v for v in out["gen10"].values() if v["n"] in (4, 5)])):
        rs = collections.Counter(); [rs.update(v["reasons"]) for v in S]; tot = sum(rs.values())
        big = [v["p"][0] / v["n"] for v in S]; odd = [x for v in S for x in v["odd_dev"]]
        njd = collections.Counter(len(set(v["nj"])) for v in S)
        print(f"\n{name}: {len(S)} hands")
        print(f"  digit pairs: " + ", ".join(f"{k} {rs[k] / tot:.0%}" for k in ("match", "lengths only", "axes only", "axes + lengths", "joint count")))
        print(f"  largest group of identical digits, share of the hand: median {np.median(big):.0%}; hands with a group of >= 3: {np.mean([v['p'][0] >= 3 for v in S]):.0%}")
        print(f"  hands where all digits have the same joint count: {njd[1] / len(S):.0%}; digit length spread (CV) median {np.median([v['len_cv'] for v in S]):.2f}")
        if odd: print(f"  odd digits out: {len(odd)}; direction vs the main group: median {np.median(odd):.0f} deg, >= 45 deg (thumb-like) {np.mean(np.array(odd) >= 45):.0%}")
