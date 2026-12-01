"""Exp 1 prelim (1 Dec 2026): best design's goals/episode by generation (1.02 B env steps each).
Ours: v14 (k5_allf) training-label peak (goals/ep over the last 25% of each generation's training).
EvoDex: per-generation best by training fitness (line) and the top 10 re-evaluated, 100 eps (markers).
HoD: from-scratch MAP-Elites search with the frozen HoD (v15/noevo_xsec) gen-G policy's value net, top 10 re-evaluated
with that policy (100 eps, sampled actions; experiments/01dec_exp1/hod_search.py + eval_designs.py)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
D = R / "debug_outputs/coevolve"
ours = {int(f.parent.name[4:]): max(v[0] for v in json.load(open(f)).values())
        for f in (D / "v14/k5_allf").glob("gen_*/labels.json")}
evo_tr = {}
for f in (D / "evodex/latent_v15").glob("gen_*/summary.json"):
    evo_tr[int(f.parent.name[4:])] = max(v["fitness"] for v in json.load(open(f))["designs"].values())
evo_ev = {g: max(v["goals_per_episode"] for v in json.load(open(D / f"v15/exp1_evodex/eval_g{g}.json")).values())
          for g in range(5) if (D / f"v15/exp1_evodex/eval_g{g}.json").exists()}
hod = {}
for g in range(5):
    t, e = D / f"v15/exp1_hod_search/g{g}/top10.json", D / f"v15/exp1_hod_search/g{g}/eval.json"
    if e.exists():
        ids = [r["id"] for r in json.load(open(t))["top10"]]; ev = json.load(open(e))
        hod[g] = max(ev[i]["goals_per_episode"] for i in ids if i in ev)
print("ours", {k: round(ours[k], 3) for k in sorted(ours)}); print("evodex train", evo_tr); print("evodex eval", evo_ev); print("hod", hod)
ps.configure(scale=1.0)
fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.4)); ps.style_axis(ax)
G = sorted(ours); l1, = ax.plot(G, [ours[g] for g in G], "-o", color=ps.COLORS["hero"], lw=1.6, ms=3, markeredgecolor="white", markeredgewidth=0.5)
G = sorted(evo_ev); l2, = ax.plot(G, [evo_ev[g] for g in G], "-o", color=ps.COLORS["foil"], lw=1.4, ms=3, markeredgecolor="white", markeredgewidth=0.5)
G = sorted(hod); l4, = ax.plot(G, [hod[g] for g in G], "-s", color=ps.COLORS["neutral"], lw=1.4, ms=3, markeredgecolor="white", markeredgewidth=0.5)
ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(0, 60)
ax.set_yticks([0, 0.1, 1, 10, 50]); ax.set_yticklabels(["0", "0.1", "1", "10", "50"])
ax.set_xlabel("Generation (1.02 B env steps each)"); ax.set_ylabel("Best design: goals / episode")
ps.bottom_legend(fig, [l1, l2, l4], ["CoEvolve (ours)", "EvoDexBots", "House of Dextra"], y=-0.02, ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
ps.save_figure(fig, D / "reports/exp1_prelim_peak_fitness", formats=("png",))
