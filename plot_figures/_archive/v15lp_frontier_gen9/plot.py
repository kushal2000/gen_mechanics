"""Performance vs simplicity (Pareto front over motor count). Standalone: reads only ./data/*.csv.
    python plot.py            -> v15lp_frontier_gen9.png / .pdf next to this file
Needs numpy, scipy, matplotlib."""
import csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
OURS, FOIL, NAVY, LABEL = "#2C7BB6", "#E08214", "#1B3A5C", "#8A4B08"
TOPK = 5


def read(name):
    with open(HERE / "data" / name) as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.9, "savefig.dpi": 300})
    d = read("top5_per_motor_count.csv")
    M = np.array([int(r["motors"]) for r in d]); Y = np.array([float(r["goals_per_episode"]) for r in d])
    X = -M                                                                   # simplicity: fewer motors to the right
    order = np.lexsort((-Y, M)); front, best = [], -1.0                      # Pareto front: best at <= M motors
    for k in order:
        if Y[k] > best:
            front.append(k); best = Y[k]
    front = np.array(front)

    fig, ax = plt.subplots(figsize=(4.4, 2.75))
    fx, fy = X[front][::-1], Y[front][::-1]
    xs = np.linspace(fx.min(), fx.max(), 400)
    xf = np.r_[np.linspace(-24.4, fx[0], 60), xs]; yf = np.r_[np.full(60, fy[0]), PchipInterpolator(fx, fy)(xs)]
    for k, a in enumerate(np.linspace(0.16, 0.0, 14)):                      # soft fade under the frontier
        ax.fill_between(xf, yf - k * 0.064 * Y.max(), yf - (k + 1) * 0.064 * Y.max(), color=OURS, alpha=a, lw=0, zorder=1)
    ax.plot(xf, yf, color=NAVY, lw=1.8, zorder=3, solid_capstyle="round")
    jit = np.random.default_rng(1).uniform(-0.2, 0.2, len(X))
    ax.scatter(X + jit, Y, s=17, color=OURS, edgecolor="white", lw=0.45, alpha=0.95, zorder=4,
               label=f"Evolved designs (ours), top {TOPK} per motor count")
    ax.text(-15.0, 0.62 * Y.max(), "Pareto frontier", fontsize=6.5, color=NAVY, ha="left", style="italic")
    xhi = max(-5, -M.min() + 1.0)
    ax.set_xlim(-25, xhi); ax.set_ylim(-0.02 * Y.max(), Y.max() * 1.12)
    ax.set_xticks(np.arange(-24, int(xhi) + 1, 2)); ax.set_xticklabels([str(-t) for t in np.arange(-24, int(xhi) + 1, 2)])
    step = next(t for t in (0.2, 0.5, 1, 2, 5, 10, 20) if Y.max() * 1.12 / t <= 7); ax.set_yticks(np.arange(0, Y.max() * 1.12, step))
    ax.set_xlabel("Motors  (simpler →)"); ax.set_ylabel("Goals / episode")
    h, lb = ax.get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=1, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"v15lp_frontier_gen9.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    main()
