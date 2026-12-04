"""Pareto frontiers: v14 (final, gen 30), ours (v15 MAP-Elites, gen G15) and v16 (gen G16) (4 Dec 2026), one plot.
Frontier = best own goals / episode with at most M motors (training labels of that generation's 4,096 designs).
    .venv_isaacsim/bin/python plot_figures/03_diversity/frontier_v14_v15_v16_latest/plot.py [v15 gen] [v16 gen]   (from the repo root)"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
G = int(sys.argv[1]) if len(sys.argv) > 1 else 24; G16 = int(sys.argv[2]) if len(sys.argv) > 2 else 23
RUNS = [("v14 (final, gen 30)", "v14/k5_allf", 30, "#E08214"),
        (f"Ours, v15 (gen {G})", "v15/evo_xsec", G, "#2C7BB6"), (f"v16 (gen {G16})", "v16/evo_shell_motor", G16, "#9970AB")]


def front(run, g):
    G = R / f"debug_outputs/coevolve/{run}/gen_{g:04d}"
    if (G / "motor_counts.json").exists():
        C = json.load(open(G / "motor_counts.json"))
    else:                                   # gens past the cached ones: the counts make_frontier.py wrote for this gen
        tag = run.split("/")[0]
        with open(R / f"plot_figures/03_diversity/{tag}_frontier_gen{g}/data/all_designs_{tag}_gen{g}.csv") as fh:
            C = {r["id"]: [int(r["motors"]), int(r["fingers"])] for r in csv.DictReader(fh)}
    lab = json.load(open(G / "labels.json"))
    best = {}
    for i, v in lab.items():
        if i in C:
            best[C[i][0]] = max(best.get(C[i][0], 0.0), v[0])
    out, r = {}, 0.0
    for m in sorted(best):
        r = max(r, best[m]); out[m] = r
    return out


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    rows = []
    for name, run, g, col in RUNS:
        f = front(run, g); m = np.array(sorted(f)); y = np.array([f[k] for k in m])
        keep = np.r_[True, np.diff(y) > 0]                     # the front's corners
        fx, fy = -m[keep][::-1], y[keep][::-1]
        xs = np.linspace(fx.min(), fx.max(), 300)
        xf = np.r_[np.linspace(-24.4, fx[0], 40), xs]; yf = np.r_[np.full(40, fy[0]), PchipInterpolator(fx, fy)(xs)]
        ax.plot(xf, yf, color=col, lw=2.0, label=name, zorder=3)
        ax.scatter(fx, fy, s=14, color=col, edgecolor="white", lw=0.5, zorder=4)
        rows += [dict(run=name, motors=int(k), best_goals_per_episode_with_at_most_this_many_motors=round(float(f[k]), 3)) for k in m]
    ax.set_xlim(-25, -3); ax.set_ylim(-1, 52)
    ax.set_xticks(np.arange(-24, -3, 2)); ax.set_xticklabels([str(-t) for t in np.arange(-24, -3, 2)])
    ax.set_xlabel("Motors  (simpler →)"); ax.set_ylabel("Best goals / episode")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"frontier_v14_v15_v16.{ext}", bbox_inches="tight")
    with open(HERE / "data/frontiers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for name, run, g, _ in RUNS:
        f = front(run, g); val = lambda M: max([v for k, v in f.items() if k <= M] or [0])  # noqa: E731
        print(f"{name:42s}", " ".join(f"{M}:{val(M):4.1f}" for M in (6, 8, 9, 10, 11, 12, 14, 16, 20, 24)))


if __name__ == "__main__":
    main()
