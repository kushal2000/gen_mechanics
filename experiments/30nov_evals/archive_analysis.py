"""Archive / diversity analysis of a co-evolution run (30 Nov 2026, paper: "co-evolution keeps diversity"): per generation,
from gen_<G>/archive.json (cell -> members), labels.json and designs.json --
  occupied cells, archive size, members born this generation (turnover), mean member age;
  finger-count mix of the archive and of the 4096 trained designs;
  the best design's lineage (parent chain: generation, operator, label);
written to debug_outputs/coevolve/<campaign>/analysis/<run>_archive.{json,png}.

    .venv_isaacsim/bin/python experiments/30nov_evals/archive_analysis.py --run debug_outputs/coevolve/v12/k5_allf
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
R = Path(a.run); reg = json.loads((R / "designs.json").read_text())
cells_all = json.loads(Path(json.loads((R / "config.json").read_text())["cells"]).read_text())["cells"]
nf = lambda i: len(reg[i]["design"]["fingers"])
born = lambda i: int(str(reg[i].get("born", 0)) or 0)
rows, mixes, tmix = [], [], []
gens = sorted(int(p.name[4:]) for p in R.glob("gen_*") if (p / "archive.json").exists())
for g in gens:
    arc = json.loads((R / f"gen_{g:04d}/archive.json").read_text())
    mem = [i for v in arc.values() for i in v]
    lab = json.loads((R / f"gen_{g:04d}/labels.json").read_text()) if (R / f"gen_{g:04d}/labels.json").exists() else {}
    man = json.loads((R / f"gen_{g:04d}/manifest.json").read_text())["hands"]
    rows.append({"gen": g, "occupied": sum(bool(v) for v in arc.values()), "cells": len(cells_all), "size": len(mem),
                 "new": sum(born(i) == g for i in mem), "mean_age": float(np.mean([g - born(i) for i in mem])),
                 "own_mean": float(np.mean([x[0] for x in lab.values()])) if lab else None})
    mixes.append(Counter(nf(i) for i in mem)); tmix.append(Counter(nf(h["id"]) for h in man if h["id"] in reg))
# lineage of the last generation's best trained design
g = max(x for x in gens if (R / f"gen_{x:04d}/labels.json").exists()); lab = json.loads((R / f"gen_{g:04d}/labels.json").read_text())
best = max(lab, key=lambda i: lab[i][0]); chain, i = [], best
while i and i != "None" and i in reg:
    chain.append({"id": i, "born": born(i), "operator": reg[i].get("operator"), "niche": reg[i]["niche"], "fingers": nf(i)}); i = reg[i].get("parent")
out = R.parents[0] / "analysis"; out.mkdir(exist_ok=True)
(out / f"{R.name}_archive.json").write_text(json.dumps({"per_gen": rows, "finger_mix_archive": [dict(m) for m in mixes],
                                                       "finger_mix_trained": [dict(m) for m in tmix], "best_lineage": chain}, indent=1))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), facecolor="white")
G = [r["gen"] for r in rows]
ax[0].plot(G, [r["occupied"] for r in rows], "o-", color="#2a78d6", label="occupied cells")
ax[0].axhline(len(cells_all), color="#888", ls="--", lw=1); ax[0].set_title("archive cells occupied (dashed: all)", loc="left", fontsize=10)
ax[1].plot(G, [r["new"] for r in rows], "o-", color="#eb6834", label="new members"); ax2 = ax[1].twinx()
ax2.plot(G, [r["mean_age"] for r in rows], "s--", color="#1baf7a", label="mean age"); ax[1].set_title("turnover: new members (orange), mean age in gens (green)", loc="left", fontsize=10)
for n in range(2, 7):
    ax[2].plot(G, [m.get(n, 0) / max(sum(m.values()), 1) for m in mixes], "o-", label=f"{n} fingers")
ax[2].set_title("archive finger-count mix", loc="left", fontsize=10); ax[2].legend(frameon=False, fontsize=8)
for x in ax: x.set_xlabel("generation"); [x.spines[s].set_visible(False) for s in ("top", "right")]
fig.suptitle(f"{R.parent.name}/{R.name}: archive diversity", x=0.01, ha="left", fontsize=11); fig.tight_layout()
fig.savefig(out / f"{R.name}_archive.png", dpi=120, facecolor="white")
print(json.dumps(rows[-1]), "\nlineage of", best, ":", " <- ".join(f"g{c['born']}:{c['operator']}({c['fingers']}f)" for c in chain[:12]))
print("->", out / f"{R.name}_archive.png")
