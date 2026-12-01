"""Proposed v15 niche space (30 Nov 2026, agreed with the user one axis at a time), every hand measured from its URDF:
  fingers 2..6
  digit identity  uniform / modular / mosaic       (structure-only digit types; modular = a group >= max(2, n/2))
  spread          s60 / s120 / s240 / s360         (360 - largest gap between in-palm digit directions at rest)
  prehension      curl / balanced / steer          (hinge share >= 0.8 / (0.5, 0.8) / <= 0.5)
  size            tiny / mid / large               (descriptors_v3 reach edges 120 / 175 mm)
  base type       kn1dof / knFA / knAF             (descriptors_v3, unchanged)"""
import json, sys, collections, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
import niche_axes as na

AXES = {"identity": ("uniform", "modular", "mosaic"), "spread": ("s60", "s120", "s240", "s360"),
        "prehension": ("curl", "balanced", "steer"), "size": ("tiny", "mid", "large"), "base": ("kn1dof", "knFA", "knAF")}


def cell(ref):
    from coevolution.evolution import descriptors_v3 as d3
    dg = na.measure(ref); _, p = na.types(dg); n = len(dg)
    th = np.sort(np.mod([d["theta"] for d in dg], 360)); sp = round(float(360 - np.diff(np.concatenate([th, th[:1] + 360])).max()), 1)   # 0.1 deg: grid designs sit exactly on bin edges
    nj = sum(len(d["L"]) for d in dg); hs = sum(d["lab"].count("F") for d in dg) / nj
    f = d3.features(ref); c = d3.cell(f)
    return dict(fingers=n, identity=na.ent_bin(p),
                spread="s60" if sp <= 60 else "s120" if sp <= 120 else "s240" if sp <= 240 else "s360",
                prehension="curl" if hs >= 0.8 else "steer" if hs <= 0.5 else "balanced",
                size=d3.REACH_NAMES[int(np.searchsorted(d3.REACH_EDGES, f["reach_mm"], side="right") - 1)],
                base=c.split("_")[-2] if c else "mixed", spread_deg=round(float(sp)), hinge_share=round(hs, 2), reach_mm=round(f["reach_mm"]))


def key(c): return (c["fingers"], c["identity"], c["spread"], c["prehension"], c["size"], c["base"])


def _one(a):
    try: return a[0], cell(a[1])
    except Exception as e: return a[0], None


if __name__ == "__main__":
    allc = [k for k in itertools.product(range(2, 7), *AXES.values()) if not (k[0] == 2 and k[1] == "modular")]
    print(f"cells: {5 * 3 * 4 * 3 * 3 * 3} in the product, {len(allc)} after removing 2-finger modular")
    print("COMMERCIAL")
    com = {}
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        c = cell(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount")); com[h] = c
        print(f"  {h:8s} {key(c)}   spread {c['spread_deg']} hinge share {c['hinge_share']} reach {c['reach_mm']}")
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json")); out = {}
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]; lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as p: res = {i: v for i, v in p.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16) if v}
        for i in res: res[i]["own"] = lab.get(i, [None])[0]
        out[g] = res
        occ = collections.Counter(key(v) for v in res.values())
        ccells = {key(c) for c in com.values()}
        print(f"\ngen {g}: {len(res)} designs fill {len(occ)} of {len(allc)} cells ({len(occ) / len(allc):.0%}); "
              f"cells with >= 5 designs: {sum(v >= 5 for v in occ.values())}; designs with base 'mixed': {sum(v['base'] == 'mixed' for v in res.values())}")
        print(f"  designs in a commercial hand's cell: {sum(occ[c] for c in ccells)}  (" + ", ".join(f"{h} {occ[key(c)]}" for h, c in com.items()) + ")")
        for a, opts in AXES.items():
            cc = collections.Counter(v[a] for v in res.values())
            print(f"  {a:10s} " + ", ".join(f"{o} {cc[o] / len(res):.0%}" for o in opts + (("mixed",) if a == "base" else ())))
    json.dump({"commercial": com, **{str(g): v for g, v in out.items()}}, open(Path(__file__).with_name("niche_space_v15.json"), "w"))
