"""Performance vs simplicity in the style of Fig. 1 (left) of arXiv 2605.22817 (VPO), 2 Dec 2026, the user's request.
x = simplicity (fewer motors to the right), y = own goals / episode. Ours: v14 gen 30's 4,096 designs (training labels):
the Pareto front (black curve through the front designs, blue dots), a blue band = each motor count's top quartile up to
its best, every design as a faint dot. Commercial hands: each trained FROM SCRATCH on its own (single-hand runs, latest
point, 1.9-3.7 B steps; experiments/30nov_wuji/finetune_numbers_2dec.json), black dots in a grey dashed region.
    .venv_isaacsim/bin/python experiments/30nov_evals/plot_pareto_vpo_style.py"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.interpolate import PchipInterpolator, splprep, splev
from scipy.spatial import ConvexHull
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
RUN = sys.argv[1] if len(sys.argv) > 1 else "v14/k5_allf"       # 2 Dec: any run / generation
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 30
GD = R / f"debug_outputs/coevolve/{RUN}/gen_{GEN:04d}"
BLUE, BLUE_DOT, BLUE_FILL, EDGE = "#1F77B4", "#4A9BD1", "#D6E6F4", "#2B5D8A"
NM = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "dex3": "Dex3", "tesollo": "Tesollo",
      "shadow": "Shadow", "sharpa": "SHARPA"}


def blob(P, pad, sx, sy, n=300):
    """Smooth closed outline around points P (x, y), padded by `pad` in axis-normalised units (sx, sy = axis spans)."""
    Q = np.c_[P[:, 0] / sx, P[:, 1] / sy]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    Q = np.concatenate([Q + pad * np.c_[np.cos(a) * np.ones(len(Q)), np.sin(a) * np.ones(len(Q))] for a in ang])
    H = Q[ConvexHull(Q).vertices]
    H = np.r_[H, H[:1]]
    tck, _ = splprep([H[:, 0], H[:, 1]], s=0.002 * len(H), per=True)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.c_[np.array(x) * sx, np.array(y) * sy]


def main():
    man = json.load(open(GD / "manifest.json"))["hands"]; lab = json.load(open(GD / "labels.json"))
    C = json.load(open(GD / "motor_counts.json"))
    ids = [h["id"] for h in man if h["id"] in lab]
    M = np.array([C[i][0] for i in ids]); F = np.array([C[i][1] for i in ids]); Y = np.array([lab[i][0] for i in ids])
    X = -M                                                       # simplicity
    order = np.lexsort((-Y, M)); front, best = [], -1.0
    for k in order:
        if Y[k] > best:
            front.append(k); best = Y[k]
    front = np.array(front)
    FT = json.load(open(R / "experiments/30nov_wuji/finetune_numbers_2dec.json"))
    cx = np.array([-v["motors"] for v in FT.values()], float); cy = np.array([v["scratch"]["last"] for v in FT.values()])
    print("commercial (scratch, latest):", {h: (v["motors"], v["scratch"]["last"], v["scratch"]["end_B"]) for h, v in FT.items()})

    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH * 1.3, 2.75))
    xlo, xhi, ylo, yhi = -25, max(-5, -M.min() + 1.0), -1.5, 53
    NAVY, OURS, FOIL = "#1B3A5C", ps.COLORS["hero"], ps.COLORS["foil"]
    # frontier: smooth monotone curve through the best design at each budget, flat to the left of the best overall
    fx, fy = X[front][::-1], Y[front][::-1]
    xs = np.linspace(fx.min(), fx.max(), 400)
    xf = np.r_[np.linspace(-24.4, fx[0], 60), xs]; yf = np.r_[np.full(60, fy[0]), PchipInterpolator(fx, fy)(xs)]
    for k, a_ in enumerate(np.linspace(0.16, 0.0, 14)):            # soft fade under the frontier
        ax.fill_between(xf, yf - k * 3.2, yf - (k + 1) * 3.2, color=OURS, alpha=a_, lw=0, zorder=1)
    ax.plot(xf, yf, color=NAVY, lw=1.8, zorder=3, solid_capstyle="round")
    # ours: the top TOPK designs at every motor count
    TOPK = 5
    sel = np.concatenate([np.flatnonzero(M == m)[np.argsort(-Y[M == m])[:TOPK]] for m in sorted(set(M))])
    jit = np.random.default_rng(1).uniform(-0.2, 0.2, len(sel))
    ax.scatter(X[sel] + jit, Y[sel], s=17, color=OURS, edgecolor="white", lw=0.45, alpha=0.95, zorder=4,
               label=f"Evolved designs (ours), top {TOPK} per motor count")
    # commercial hands, each trained from scratch
    ax.scatter(cx, cy, s=30, marker="D", color=FOIL, edgecolor="white", lw=0.6, zorder=6,
               label="Commercial hands, each trained from scratch")
    # labels: the crowded top cluster gets leader lines into the empty space below it
    TXT = {"shadow": (-23.4, 39.0), "wuji": (-20.6, 39.0), "allegro": (-17.4, 37.0), "leap": (-14.9, 35.0)}
    off = {"tesollo": (0, 7, "center"), "xhand": (0, 7, "center"), "sharpa": (0, -10, "center"), "dex3": (7, 0, "left")}
    for (h, v), x, y in zip(FT.items(), cx, cy):
        if h in TXT:
            ax.annotate(NM[h], (x, y), xytext=TXT[h], ha="center", va="center", fontsize=6, color="#8A4B08", zorder=7,
                        arrowprops=dict(arrowstyle="-", color="#C98A3E", lw=0.5, shrinkA=1.5, shrinkB=3.5))
        else:
            dx, dy, ha = off[h]
            ax.annotate(NM[h], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=6,
                        color="#8A4B08", zorder=7)
    ax.text(-10.75, 30, "Pareto frontier", fontsize=6.5, color=NAVY, ha="left", style="italic")
    ps.style_axis(ax)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xticks(np.arange(-24, int(xhi) + 1, 2)); ax.set_xticklabels([str(-t) for t in np.arange(-24, int(xhi) + 1, 2)])
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Motors  (simpler \u2192)"); ax.set_ylabel("Goals / episode")
    h, lb = ax.get_legend_handles_labels()
    ps.bottom_legend(fig, h, lb, y=-0.01, ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    ps.save_figure(fig, R / ("debug_outputs/coevolve/reports/pareto_motors_vpo_style" + ("" if RUN == "v14/k5_allf" and GEN == 30 else f"_{RUN.split('/')[0]}_g{GEN}")), formats=("png",))


if __name__ == "__main__":
    main()
