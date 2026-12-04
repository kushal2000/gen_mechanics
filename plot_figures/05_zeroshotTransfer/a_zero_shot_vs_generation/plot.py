"""Fig. 5a draft (4 Dec 2026): zero-shot goals/episode (mean of the 8 calibrated commercial hands, cal2 set) vs
generation -- ours (v15 MAP-Elites) vs House of Dextra (no evolution) vs CoEvolve-greedy (no MAP-Elites).
Line: mean over the evaluation samples of the 8-hand mean. Error bars only at generations with >= 2 repeat evaluations
of the same policy (independent hand orders): +-1 sd over those repeats. No band across hands (the hands differ by
design, Wuji ~3 vs Dex3 ~0.2 goals/ep; that spread is not uncertainty).
Data: plot_figures/data/zero_shot_transfer/zero_shot/mean_by_generation.csv (rebuild with ../../data/zero_shot_transfer/_build/build_all.sh).
    python3 plot_figures/05_zeroshotTransfer/a_zero_shot_vs_generation/plot.py      (repo root)"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(R / "plot_figures/data/zero_shot_transfer/zero_shot/mean_by_generation.csv")))
METHODS = [("ours", "Ours (MAP-Elites)", ps.COLORS["hero"]), ("hod", "House of Dextra (no evolution)", ps.COLORS["foil"]),
           ("greedy", "CoEvolve-greedy (no MAP-Elites)", ps.COLORS["third"])]
ps.configure(); fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.6)); ps.style_axis(ax)
handles = []
for m, name, col in METHODS:
    r = sorted((x for x in rows if x["method"] == m), key=lambda x: int(x["generation"]))
    if not r:
        continue
    G = np.array([int(x["generation"]) for x in r]); M = np.array([float(x["mean_goals_8hands"]) for x in r])
    h, = ax.plot(G, M, color=col, lw=1.6); handles.append((h, name))
    rep = [(int(x["generation"]), float(x["mean_goals_8hands"]), float(x["sd_over_samples"])) for x in r if x["sd_over_samples"]]
    if rep:
        g, mu, sd = map(np.array, zip(*rep))
        ax.errorbar(g, mu, yerr=sd, fmt="o", ms=2.5, color=col, elinewidth=0.8, capsize=1.5)
ax.axvline(19, color=ps.COLORS["neutral"], lw=0.6, ls=":")
ax.text(18.8, ax.get_ylim()[1] * 0.97, "baselines end", ha="right", fontsize=6, color=ps.COLORS["muted_ink"], va="top")
ax.set_xlabel("Generation"); ax.set_ylabel("Zero-shot goals / episode")
ax.set_ylim(bottom=0); ax.set_xlim(0, None)
ns = sorted({int(x["n_samples"]) for x in rows if x["method"] in [m for m, _, _ in METHODS] and int(x["n_samples"]) > 1})
nrange = f"{ns[0]}" if len(ns) == 1 else f"{ns[0]}-{ns[-1]}"
ax.text(0.02, 0.97, f"error bars: $\\pm$1 sd over {nrange} independent\nevaluations (hand orders) of one policy", transform=ax.transAxes,
        fontsize=5.5, color=ps.COLORS["muted_ink"], va="top")
fig.subplots_adjust(bottom=0.34, left=0.17)
ps.bottom_legend(fig, [h for h, _ in handles], [n for _, n in handles], ncol=1, y=0.0)
for ext, dpi in (("png", 300), ("pdf", None)):     # user rule: PNG (300 dpi) + PDF side by side, same name
    fig.savefig(HERE / "zero_shot_vs_generation.{}".format(ext), dpi=dpi or "figure", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    print(HERE / "zero_shot_vs_generation.{}".format(ext))
