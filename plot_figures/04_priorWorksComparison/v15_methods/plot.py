"""v15 design-search ablation (3 Dec 2026): fitness MAP-Elites (v15/evo_xsec), learning-progress MAP-Elites
(v15/evo_xsec_lp) and greedy without MAP-Elites (v15/noniche_greedy). Left: Pareto frontier (best own goals / episode
with at most M motors); right: how many of the generation's 4,096 trained designs have each motor count.
    .venv_isaacsim/bin/python plot_figures/04_priorWorksComparison/v15_methods/plot.py [gen fitness] [gen LP] [gen greedy]   (repo root)"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
g = [int(a) for a in sys.argv[1:4]] or [12, 10, 12]
RUNS = [("Fitness, MAP-Elites", "v15/evo_xsec", g[0], "#2C7BB6"), ("Learning progress, MAP-Elites", "v15/evo_xsec_lp", g[1], "#9970AB"),
        ("Greedy, no MAP-Elites", "v15/noniche_greedy", g[2], "#E08214")]


def load(run, gen):
    G = R / f"debug_outputs/coevolve/{run}/gen_{gen:04d}"
    C = json.load(open(G / "motor_counts.json")); lab = json.load(open(G / "labels.json"))
    return np.array([C[i][0] for i in lab if i in C]), np.array([lab[i][0] for i in lab if i in C])


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "savefig.dpi": 300})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1]))
    allm = np.arange(4, 25)
    for k, (name, run, gen, col) in enumerate(RUNS):
        M, Y = load(run, gen)
        fr = [max([Y[M <= m].max()] if (M <= m).any() else [np.nan]) for m in allm]
        a.step(-allm, fr, where="mid", color=col, lw=1.8, label=f"{name} (gen {gen})")
        cnt = np.array([(M == m).sum() for m in allm])
        b.bar(-allm + (k - 1) * 0.28, cnt, width=0.28, color=col, label=f"{name} (gen {gen})")
    for ax in (a, b):
        ax.set_xlim(-24.8, -3.2); ax.set_xticks(np.arange(-24, -3, 4)); ax.set_xticklabels([str(-t) for t in np.arange(-24, -3, 4)])
        ax.set_xlabel("Motors  (simpler →)")
    a.set_ylabel("Best goals / episode (at most M motors)"); a.set_ylim(-1, 45); a.set_title("Pareto frontier", loc="left", fontsize=8.5)
    b.set_ylabel("Designs trained this generation"); b.set_yscale("log"); b.set_ylim(0.8, 5000)
    b.set_title("Where the 4,096 designs are", loc="left", fontsize=8.5)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"v15_methods_frontier.{ext}", bbox_inches="tight")
    print("->", HERE / "v15_methods_frontier.png")


if __name__ == "__main__":
    main()
