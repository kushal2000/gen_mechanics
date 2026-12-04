"""Performance vs simplicity: the Pareto frontier of our evolved designs, with rendered hands circled above it (the
middle panel of Fig. 1). Standalone: reads only ./data/*.csv and ./renders/*.png.
    python plot.py        -> pareto_frontier_insets.png (300 dpi) + .pdf next to this file
Which corners get an inset: data/insets.csv, column shown_in_plot (edit it, or pass --all for every corner).
Needs numpy, scipy, matplotlib, pillow."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, ConnectionPatch
from PIL import Image
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
OURS, FOIL, NAVY, LABEL, INK, SPINE = "#2C7BB6", "#E08214", "#1B3A5C", "#8A4B08", "#222222", "#333333"
TOPK = 5
# commercial-hand label offsets (points) from each diamond; the leader line is drawn when the offset is long
LABEL_OFF = {"Shadow": (-4, -16), "SHARPA": (6, -26), "Wuji": (-2, -16), "Tesollo": (14, -30), "Allegro": (-6, -20),
             "LEAP": (12, -26), "XHand": (0, 9), "Dex3": (8, 0)}


def read(name):
    with open(HERE / "data" / name) as f:
        return list(csv.DictReader(f))


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": SPINE, "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SPINE,
        "ytick.color": SPINE, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8,
        "ytick.major.width": 0.8, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true", help="an inset for every corner")
    a = ap.parse_args(); style()
    d = read("top5_per_motor_count.csv")
    M = np.array([int(r["motors"]) for r in d]); Y = np.array([float(r["goals_per_episode"]) for r in d])
    fr = [r for r in read("frontier.csv") if r["is_corner"] == "1"]
    fx = -np.array([int(r["motors"]) for r in fr], float); fy = np.array([float(r["best_goals_per_episode_at_most_this_many_motors"]) for r in fr])
    ins = [r for r in read("insets.csv") if a.all or r["shown_in_plot"] == "1"]
    c = read("commercial_hands_scratch.csv")
    cx = -np.array([int(r["motors"]) for r in c], float); cy = np.array([float(r["scratch_goals_per_episode"]) for r in c])
    xmin = -max(M.max(), int(cx.min() * -1)) - 0.6; xmax = -M.min() + 0.6

    fig = plt.figure(figsize=(4.4, 3.7))
    ax = fig.add_axes([0.115, 0.20, 0.865, 0.56]); ax.patch.set_visible(False)   # connectors show through
    # frontier: monotone curve through the corners, flat to the left edge, soft fade under it
    o = np.argsort(fx); fx, fy = fx[o], fy[o]
    xs = np.linspace(fx.min(), fx.max(), 500); ys = PchipInterpolator(fx, fy)(xs)
    xf = np.r_[np.linspace(xmin, fx[0], 40), xs]; yf = np.r_[np.full(40, fy[0]), ys]
    for k, al in enumerate(np.linspace(0.15, 0.0, 14)):
        ax.fill_between(xf, np.maximum(yf - k * 3.6, 0), np.maximum(yf - (k + 1) * 3.6, 0), color=OURS, alpha=al, lw=0, zorder=1)
    ax.plot(xf, yf, color=NAVY, lw=1.7, zorder=3, solid_capstyle="round")
    jit = np.random.default_rng(1).uniform(-0.18, 0.18, len(M))
    ax.scatter(-M + jit, Y, s=15, color=OURS, edgecolor="white", lw=0.45, alpha=0.95, zorder=4)
    ax.scatter(cx, cy, s=24, marker="D", color=FOIL, edgecolor="white", lw=0.6, zorder=6)
    for r, x, y in zip(c, cx, cy):
        dx, dy = LABEL_OFF.get(r["hand"], (6, 0)); far = abs(dx) + abs(dy) > 12
        ax.annotate(r["hand"], (x, y), textcoords="offset points", xytext=(dx, dy), ha="center" if abs(dx) < 8 else ("left" if dx > 0 else "right"),
                    va="center", fontsize=6.3, color=LABEL, zorder=7,
                    arrowprops=dict(arrowstyle="-", color="#C98A3E", lw=0.45, shrinkA=1.0, shrinkB=2.5) if far else None)
    ax.set_xlim(xmin, xmax); ax.set_ylim(-1.5, 52)
    ticks = np.arange(-24, -5, 2); ax.set_xticks(ticks); ax.set_xticklabels([str(-t) for t in ticks])
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Number of motors  (simpler $\\rightarrow$)"); ax.set_ylabel("Goals per episode")
    # circled insets, evenly spaced in a row above the axes, ordered like their points
    ins = sorted(ins, key=lambda r: -int(r["motors"])); n = len(ins)
    pos = ax.get_position(); fw, fh = fig.get_size_inches()
    gap = 0.012; w = min((pos.width - gap * (n - 1)) / n, 0.29 * fh / fw); h = w * fw / fh
    x0 = pos.x0 + (pos.width - (n * w + (n - 1) * gap)) / 2; y0 = 0.975 - h
    for i, r in enumerate(ins):
        iax = fig.add_axes([x0 + i * (w + gap), y0, w, h]); iax.set_xlim(0, 1); iax.set_ylim(0, 1); iax.axis("off")
        im = Image.open(HERE / r["render"]).convert("RGBA")           # composite on white, then downsample in PIL
        flat = Image.new("RGBA", im.size, (255, 255, 255, 255)); flat.alpha_composite(im)
        px = int(w * fw * 600); flat = flat.convert("RGB").resize((px, px), Image.LANCZOS)
        art = iax.imshow(np.asarray(flat), extent=(0.03, 0.97, 0.03, 0.97), zorder=2, interpolation="none")
        art.set_clip_path(Circle((0.5, 0.5), 0.48, transform=iax.transAxes))
        iax.add_patch(Circle((0.5, 0.5), 0.48, transform=iax.transAxes, facecolor="none", edgecolor=OURS, lw=1.6, zorder=3))
        x, y = -int(r["motors"]), float(r["goals_per_episode"])
        ax.scatter([x], [y], s=62, facecolor="none", edgecolor=NAVY, lw=1.2, zorder=8)
        fig.add_artist(ConnectionPatch(xyA=(0.5, 0.02), coordsA=iax.transAxes, xyB=(x, y), coordsB=ax.transData,
                                       color=OURS, lw=0.8, zorder=0, shrinkB=3.2))
        iax.text(0.5, -0.04, f"{r['fingers']} fingers", transform=iax.transAxes, ha="center", va="top", fontsize=6.3,
                 color=NAVY, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=NAVY, lw=1.7),
          Line2D([], [], marker="o", ls="", color=OURS, markeredgecolor="white", markersize=4.5),
          Line2D([], [], marker="D", ls="", color=FOIL, markeredgecolor="white", markersize=4)]
    leg = fig.legend(hs, ["Pareto frontier (ours)", f"Evolved designs (ours, top {TOPK} per motor count)",
                          "Commercial hands (from scratch)"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                     frameon=False, handlelength=1.2, columnspacing=0.8, handletextpad=0.3, fontsize=6.6)
    gen = (HERE / "data/GENERATION").read_text().strip() if (HERE / "data/GENERATION").exists() else ""
    print("generation:", gen)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"pareto_frontier_insets.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
        print(HERE / f"pareto_frontier_insets.{ext}")


if __name__ == "__main__":
    main()
