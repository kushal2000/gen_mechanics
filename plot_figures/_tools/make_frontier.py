"""Package plot_figures/03_diversity/<tag>_frontier_gen<G>/ for any run (generalised make_v16_frontier.py, 3 Dec); (intro-figure style, our designs only, top 5 per motor count) for any scored
v16 generation, from plot_figures/_archive/v16_frontier_gen10 as the template (2 Dec 2026).
    .venv_isaacsim/bin/python plot_figures/_tools/make_frontier.py v15/evo_xsec_lp v15lp 9      (from the repo root)"""
import csv, json, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())   # repo root, whatever the folder depth
RUN, TAG = sys.argv[1], sys.argv[2]; G = int(sys.argv[3]); GD = R / f"debug_outputs/coevolve/{RUN}/gen_{G:04d}"
OUT = R / f"plot_figures/03_diversity/{TAG}_frontier_gen{G}"; TPL = R / "plot_figures/_archive/v16_frontier_gen10"
(OUT / "data").mkdir(parents=True, exist_ok=True); (OUT / "urdfs").mkdir(exist_ok=True)
m = json.load(open(GD / "manifest.json"))["hands"]; lab = json.load(open(GD / "labels.json"))
cache = {}
for f in (GD / "motor_counts.json",):
    if f.exists():
        cache.update(json.load(open(f)))
todo = [h for h in m if h["id"] in lab and h["id"] not in cache]
def cnt(h):
    s = json.load(open(R / h["spec"])); return h["id"], [len(s["hand_joint_names"]), len(s["fingertip_body_names"])]
with ThreadPoolExecutor(64) as ex:
    cache.update(dict(ex.map(cnt, todo)))
rows = [dict(id=h["id"], motors=cache[h["id"]][0], fingers=cache[h["id"]][1], goals_per_episode=round(lab[h["id"]][0], 4),
             episodes=lab[h["id"]][1], niche=h.get("cell", h.get("niche"))) for h in m if h["id"] in lab]   # v14 manifests: niche only
with open(OUT / f"data/all_designs_{TAG}_gen{G}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
M = np.array([r["motors"] for r in rows]); Y = np.array([r["goals_per_episode"] for r in rows])
sel = [i for mm in sorted(set(M)) for i in np.flatnonzero(M == mm)[np.argsort(-Y[M == mm])[:5]]]
spec = {h["id"]: h["spec"] for h in m}; top = []
for i in sel:
    r = dict(rows[i]); hid = r["id"]; dst = OUT / "urdfs" / hid
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree((R / spec[hid]).parent, dst); r["urdf"] = f"urdfs/{hid}/{hid}.urdf"; top.append(r)
with open(OUT / "data/top5_per_motor_count.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(top[0])); w.writeheader(); w.writerows(top)
(OUT / "plot.py").write_text((TPL / "plot.py").read_text().replace("v16_frontier_gen10", f"{TAG}_frontier_gen{G}"))
(OUT / "README.md").write_text((TPL / "README.md").read_text().replace("generation 10", f"generation {G}")
                               .replace("gen10", f"gen{G}").replace("gen_0010", f"gen_{G:04d}").replace("(105 designs)", f"({len(top)} designs)"))
subprocess.run([sys.executable, str(OUT / "plot.py")], check=True)
order = np.lexsort((-Y, M)); best = -1
for k in order:
    if Y[k] > best:
        best = Y[k]; print(f"front: {M[k]:2d} motors, {rows[k]['fingers']} fingers, {Y[k]:5.1f}")
print("->", OUT)
