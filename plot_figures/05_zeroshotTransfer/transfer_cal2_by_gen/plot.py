"""Zero-shot transfer vs generation on the 8 calibrated commercial hands (cal2 gk set, SHARPA = mcpaa lock), 300 envs
per hand, sampled actions: ours (v15 MAP-Elites, v15/evo_xsec) vs No-Evolution (House of Dextra, v15/noevo_xsec).
4 Dec 2026. Data: debug_outputs/recentre_03dec/cal2/by_gen/results_g*.json.
    .venv_isaacsim/bin/python plot_figures/05_zeroshotTransfer/transfer_cal2_by_gen/plot.py      (repo root)"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
D = R / "debug_outputs/recentre_03dec/cal2/by_gen"
RUNS = [("Ours (MAP-Elites)", "v15/evo_xsec", ps.COLORS["hero"]),
        ("No evolution (House of Dextra)", "v15/noevo_xsec", ps.COLORS["foil"])]
ps.configure(); fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.7)); rows = {}
for name, run, col in RUNS:
    G, M, S = [], [], []
    for f in sorted((f for f in D.glob("results_g*.json") if f.stem[9:].isdigit()), key=lambda p: int(p.stem[9:])):   # seed 7400 only
        g = int(f.stem.split("_g")[1]); d = json.load(open(f)); p = f"{run}:{g}"
        v = np.array([x["policies"][p]["goals_per_episode"] for x in d.values() if p in x["policies"]])
        G.append(g); M.append(v.mean()); S.append(v.std(ddof=1) / np.sqrt(len(v)))
    G, M, S = map(np.array, (G, M, S)); rows[name] = dict(zip(G.tolist(), M.round(3).tolist()))
    ax.plot(G, M, color=col, lw=1.8, label=name); ax.fill_between(G, M - S, M + S, color=col, alpha=ps.BAND_ALPHA, lw=0)
ax.set_xlabel("Generation"); ax.set_ylabel("Zero-shot goals / episode"); ps.style_axis(ax)
h, l = ax.get_legend_handles_labels(); fig.subplots_adjust(bottom=0.3, left=0.16); ps.bottom_legend(fig, h, l, ncol=1, y=0.0)   # band: s.e.m. across the 8 hands
ps.save_figure(fig, HERE / "transfer_cal2_by_gen"); json.dump(rows, open(HERE / "data.json", "w"), indent=1)
