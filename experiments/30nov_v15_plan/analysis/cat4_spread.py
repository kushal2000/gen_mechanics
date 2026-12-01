"""Category 4 (spread), gen 0 / 10 vs commercial (30 Nov 2026): spread = 360 - the largest gap between the digits' in-palm
directions (base -> fingertip pad at rest), from the URDF for every hand (niche_axes.measure)."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
import niche_axes as na


def spread(ref):
    th = np.sort(np.mod([d["theta"] for d in na.measure(ref)], 360))
    return float(360 - np.diff(np.concatenate([th, th[:1] + 360])).max())


def _one(a):
    try: return a[0], spread(a[1])
    except Exception: return a[0], None


if __name__ == "__main__":
    com = {h: spread(f"{h}_left_uniform_handonly_" + ("canonmount" if h in ("shadow", "sharpa") else "canoncmount"))
           for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa")}
    print("commercial: " + ", ".join(f"{h} {v:.0f}" for h, v in sorted(com.items(), key=lambda x: x[1])))
    RUN = R / "debug_outputs/coevolve/v14/k5_allf"; reg = json.load(open(RUN / "designs.json")); out = {}
    for g in (0, 10):
        ids = [x["id"] for x in json.load(open(RUN / f"gen_{g:04d}/manifest.json"))["hands"]]; lab = json.load(open(RUN / f"gen_{g:04d}/labels.json"))
        with Pool(10) as p: res = {i: v for i, v in p.map(_one, [(i, str(R / reg[i]["spec"])) for i in ids], chunksize=16) if v is not None}
        out[g] = res
        for n in (3, 4, 5, 6):
            a = np.array([v for i, v in res.items() if len(reg[i]["design"]["fingers"]) == n])
            print(f"gen {g:2d}, {n} fingers: quantiles 10/25/50/75/90 {np.round(np.quantile(a, [.1, .25, .5, .75, .9])).astype(int)}; "
                  f"<= 60 {np.mean(a <= 60):.0%}, 60-120 {np.mean((a > 60) & (a <= 120)):.0%}")
        if g == 10:
            a = np.array([res[i] for i in res if len(reg[i]["design"]["fingers"]) >= 4]); s = np.array([lab[i][0] for i in res if len(reg[i]["design"]["fingers"]) >= 4])
            h = collections.OrderedDict()
            for lo in range(0, 360, 30):
                m = (a > lo) & (a <= lo + 30)
                if m.any(): h[f"{lo}-{lo + 30}"] = (m.mean(), s[m].mean())
            print("  gen 10, 4-6 fingers, 30-deg bins: " + ", ".join(f"{k}: {v[0]:.0%} ({v[1]:.2f})" for k, v in h.items()))
    json.dump({str(k): v for k, v in out.items()}, open(Path(__file__).with_name("cat4_spread.json"), "w"))
