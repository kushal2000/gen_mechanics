"""Category 3 (joint plan), gen 10 vs commercial (30 Nov 2026). Per digit from the URDF (niche_axes.measure): joints; hinge
joints (axis within AX_DEG of the digit's last joint axis) vs mobility joints (off it: abduction / twist / skew); where the
mobility sits. Hand-level candidates: joints per digit, mobility joints per digit, share of digits with any mobility joint,
hinges per digit, total joints, skew share."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
import niche_axes as na


def feats(ref):
    dg = na.measure(ref); n = len(dg)
    nj = [len(d["L"]) for d in dg]
    mob = [sum(1 for v, lab in zip(d["fold"], d["lab"]) if lab != "F") for d in dg]     # display labels: F = hinge
    skew = sum(d["lab"].count("S") for d in dg)
    return dict(n=n, joints=sum(nj), jpd=sum(nj) / n, mob_pd=sum(mob) / n, mob_digits=sum(m > 0 for m in mob) / n,
                hinge_pd=(sum(nj) - sum(mob)) / n, skew=skew / sum(nj), per_digit=[f"{d['lab']}" for d in dg])


def _one(a):
    try: return a[0], feats(a[1])
    except Exception as e: return a[0], None


if __name__ == "__main__":
    print(f"{'hand':9s} {'F':>2s} {'J':>3s} {'J/digit':>7s} {'hinge/d':>7s} {'mob/d':>6s} {'digits w/ mob':>13s} {'skew':>5s}  digits")
    com = {}
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        f = feats(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount")); com[h] = f
        print(f"{h:9s} {f['n']:2d} {f['joints']:3d} {f['jpd']:7.2f} {f['hinge_pd']:7.2f} {f['mob_pd']:6.2f} {f['mob_digits']:13.0%} {f['skew']:5.0%}  {f['per_digit']}")
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json"))
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]; lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as pool: res = {i: v for i, v in pool.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16) if v}
        print(f"\ngen {g} ({len(res)} designs): quantiles 10 / 50 / 90 %   [commercial range]")
        for k, rng in (("jpd", "2.3-4.4"), ("hinge_pd", ""), ("mob_pd", ""), ("mob_digits", ""), ("skew", "")):
            a = np.array([v[k] for v in res.values()]); c = np.array([v[k] for v in com.values()])
            print(f"  {k:10s} {np.quantile(a, .1):5.2f} / {np.quantile(a, .5):5.2f} / {np.quantile(a, .9):5.2f}   [{c.min():.2f} - {c.max():.2f}]")
        jp = collections.Counter(round(v["jpd"] * 2) / 2 for v in res.values())
        print("  joints/digit histogram (0.5 bins): " + ", ".join(f"{k}: {jp[k] / len(res):.0%}" for k in sorted(jp)))
        if g == 10:
            for k, edges in (("jpd", (2.5, 3.5)), ("mob_digits", (0.5, 0.99))):
                a = [(v[k], lab.get(i, [np.nan])[0]) for i, v in res.items()]
                lo = [s for x, s in a if x <= edges[0]]; mid = [s for x, s in a if edges[0] < x <= edges[1]]; hi = [s for x, s in a if x > edges[1]]
                print(f"  own score by {k}: <= {edges[0]}: n {len(lo)} ({np.mean(lo) if lo else float('nan'):.2f}); mid: n {len(mid)} ({np.mean(mid) if mid else float('nan'):.2f}); > {edges[1]}: n {len(hi)} ({np.mean(hi) if hi else float('nan'):.2f})")
