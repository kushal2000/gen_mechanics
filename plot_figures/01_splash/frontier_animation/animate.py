"""Pareto-frontier growth across co-evolution generations, v14 (left) vs v16 (right), intro-figure style
(2 Dec 2026). One frame per generation: the 5 best designs at each motor count, the current frontier (best design at
<= M motors, smoothed), and earlier generations' frontiers as faint lines. A run past its latest scored generation
holds its last frame. Reads data/frontier_by_gen.csv (build_data.py); needs numpy, scipy, matplotlib, pillow, opencv.
    python animate.py      -> frontier_growth.mp4 / .gif and frontier_growth_final.png"""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
OURS, NAVY = "#2C7BB6", "#1B3A5C"
STEP_B = 1.024                                              # env steps per generation (B)
FPS, HOLD_END = 3, 6                                        # frames per second, extra frames on the last generation
TITLES = {"v14": "v14", "v16": "v16 (+ finger shells, joints-per-finger niche)"}


def load():
    D = defaultdict(lambda: defaultdict(list))
    with open(HERE / "data/frontier_by_gen.csv") as f:
        for r in csv.DictReader(f):
            D[r["run"]][int(r["gen"])].append((int(r["motors"]), float(r["goals_per_episode"])))
    return {k: {g: np.array(v) for g, v in d.items()} for k, d in D.items()}


def frontier(P, x0=-24.4, x1=-3.6):
    M, Y = P[:, 0], P[:, 1]
    order = np.lexsort((-Y, M)); fm, fy, best = [], [], -1.0
    for k in order:
        if Y[k] > best:
            fm.append(M[k]); fy.append(Y[k]); best = Y[k]
    fx, fy = -np.array(fm, float)[::-1], np.array(fy)[::-1]
    if len(fx) == 1:
        return np.array([x0, fx[0]]), np.array([fy[0], fy[0]])
    xs = np.linspace(fx.min(), fx.max(), 300)
    return np.r_[np.linspace(x0, fx[0], 40), xs], np.r_[np.full(40, fy[0]), PchipInterpolator(fx, fy)(xs)]


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.9})


def draw(fig, axes, D, g):
    for ax, run in zip(axes, ("v14", "v16")):
        ax.cla()
        gens = sorted(D[run]); gg = min(g, gens[-1])
        for h in gens:                                        # earlier frontiers, fading with age
            if h >= gg:
                break
            xf, yf = frontier(D[run][h])
            ax.plot(xf, yf, color=NAVY, lw=0.8, alpha=0.08 + 0.25 * (h / max(gg, 1)), zorder=2)
        P = D[run][gg]; xf, yf = frontier(P)
        for k, a in enumerate(np.linspace(0.16, 0.0, 14)):
            ax.fill_between(xf, yf - k * 3.2, yf - (k + 1) * 3.2, color=OURS, alpha=a, lw=0, zorder=1)
        ax.plot(xf, yf, color=NAVY, lw=1.8, zorder=3)
        jit = np.random.default_rng(gg).uniform(-0.2, 0.2, len(P))
        ax.scatter(-P[:, 0] + jit, P[:, 1], s=16, color=OURS, edgecolor="white", lw=0.4, zorder=4)
        ax.set_xlim(-25, -3); ax.set_ylim(-1, 52)
        ax.set_xticks(np.arange(-24, -3, 4)); ax.set_xticklabels([str(-t) for t in np.arange(-24, -3, 4)])
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Motors  (simpler →)")
        held = g > gens[-1]
        ax.set_title(f"{TITLES[run]}\ngeneration {gg}  ({(gg + 1) * STEP_B:.0f} B env steps)" + ("  latest" if held else ""),
                     loc="left", fontsize=8.5, color="#555555" if held else "#222222")
        ax.text(0.98, 0.95, f"best {P[:, 1].max():.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=NAVY)
    axes[0].set_ylabel("Goals / episode")


def main():
    style()
    D = load()
    G = max(max(d) for d in D.values())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True, dpi=150)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.83, wspace=0.08)
    frames = []
    for g in list(range(G + 1)) + [G] * HOLD_END:
        draw(fig, axes, D, g)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    fig.savefig(HERE / "frontier_growth_final.png", dpi=200)
    from PIL import Image
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(HERE / "frontier_growth.gif", save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)
    import cv2
    h, w = frames[0].shape[:2]; h, w = h - h % 2, w - w % 2
    vw = cv2.VideoWriter(str(HERE / "frontier_growth.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(np.ascontiguousarray(f[:h, :w]), cv2.COLOR_RGB2BGR))
    vw.release()
    print("frames", len(frames), "->", HERE)


if __name__ == "__main__":
    main()
