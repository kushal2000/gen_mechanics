"""v15 design space, three methods by generation (1 Dec 2026; the user's paper style): ours (v15/evo_xsec, co-evolution),
House of Dextra (v15/noevo_xsec, shared policy, no design search) and EvoDexBots (evodex/latent_v15, latent CMA-ES, a
fresh MLP per design). Linear axes (the user: log scale hides the gap). Left: the best design's own goals / episode; right: the population mean. Ours / HoD: training
labels (goals / episode over the last 25% of each generation, ~6 envs per design); EvoDex: each design's own training
(2,048 envs). Every generation is 1.02 B env steps for every method. One run each.

    .venv_isaacsim/bin/python experiments/01dec_exp1/plot_v15_methods.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
D = R / "debug_outputs/coevolve"


def labels(run: str) -> dict:
    out = {}
    for f in glob.glob(str(D / run / "gen_*/labels.json")):
        x = np.array([v[0] for v in json.load(open(f)).values()])
        out[int(Path(f).parent.name[4:])] = (x.max(), x.mean())
    return out


def evodex() -> dict:
    out = {}
    for f in glob.glob(str(D / "evodex/latent_v15/gen_*/summary.json")):
        x = np.array([v["goals"] for v in json.load(open(f))["designs"].values()])
        out[int(Path(f).parent.name[4:])] = (x.max(), x.mean())
    return out


def main() -> None:
    M = {"CoEvolve (ours)": (labels("v15/evo_xsec"), ps.COLORS["hero"], "o"),
         "EvoDexBots": (evodex(), ps.COLORS["foil"], "o"),
         "House of Dextra": (labels("v15/noevo_xsec"), ps.COLORS["neutral"], "s")}
    for k, (d, *_) in M.items():
        print(k, {g: (round(b, 3), round(m, 3)) for g, (b, m) in sorted(d.items())})
    ps.configure(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(ps.COLUMN_WIDTH * 2, 2.3))
    lines = []
    for j, (ax, title) in enumerate(zip(axes, ("Best design", "Population mean"))):
        ps.style_axis(ax)
        for name, (d, col, mk) in M.items():
            G = sorted(d); y = [d[g][j] for g in G]
            ln, = ax.plot(G, y, "-" + mk, color=col, lw=1.6, ms=3, markeredgecolor="white", markeredgewidth=0.5)
            if j == 0:
                lines.append(ln)
            ax.annotate(f"{y[-1]:.2f}", (G[-1], y[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=6.5, color=col)
        ax.set_ylim(0, None)
        ax.set_xlabel("Generation (1.02 B env steps each)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Own goals / episode")
    ps.bottom_legend(fig, lines, list(M), y=-0.02, ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    ps.save_figure(fig, D / "reports/v15_methods_by_gen", formats=("png",))


if __name__ == "__main__":
    main()
