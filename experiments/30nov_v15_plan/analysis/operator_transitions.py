"""Which mutation operators move designs between digit-identity bins (uniform / modular / mosaic)? For every design in v14's
registry born in gens 6-11 (a sample), its bin and its parent's bin, both measured from the URDF (30 Nov 2026)."""
import json, sys, collections, random
from pathlib import Path
from multiprocessing import Pool
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from niche_axes import measure, types, ent_bin


def bin_of(spec):
    try:
        dg = measure(spec); _, p = types(dg); return len(dg), ent_bin(p)
    except Exception:
        return None


def _one(a):
    i, cs, ps = a; return i, bin_of(cs), bin_of(ps)


if __name__ == "__main__":
    reg = json.load(open(R / "debug_outputs/coevolve/v14/k5_allf/designs.json"))
    kids = [i for i, v in reg.items() if v.get("parent") in reg and v.get("operator") and v.get("spec") and reg[v["parent"]].get("spec")]
    random.seed(0); kids = random.sample(kids, min(6000, len(kids)))
    with Pool(10) as pool:
        res = pool.map(_one, [(i, str(R / reg[i]["spec"]), str(R / reg[reg[i]["parent"]]["spec"])) for i in kids], chunksize=16)
    T = collections.defaultdict(collections.Counter)
    for i, c, p in res:
        if c and p: T[reg[i]["operator"]][(p[1], c[1])] += 1
    order = ["uniform", "modular", "mosaic"]
    print(f"{len(res)} parent -> child pairs; rows: operator, share of its children in each (parent -> child) transition")
    for op, c in sorted(T.items(), key=lambda x: -sum(x[1].values())):
        n = sum(c.values()); same = sum(v for (a, b), v in c.items() if a == b)
        up = sum(v for (a, b), v in c.items() if order.index(b) < order.index(a))       # toward uniform
        dn = sum(v for (a, b), v in c.items() if order.index(b) > order.index(a))       # toward mosaic
        print(f"  {op:13s} n {n:5d}: stays {same / n:4.0%}, toward uniform {up / n:4.0%}, toward mosaic {dn / n:4.0%}   "
              + ", ".join(f"{a[:3]}->{b[:3]} {v}" for (a, b), v in sorted(c.items()) if a != b))
