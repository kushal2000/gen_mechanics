"""Exp 1 prelim under six y scalings, side by side, to pick one (2 Dec 2026, the user: "try different scaling factors")."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import plot_exp1_v15 as P  # noqa: E402
ps = P.ps
M = [("CoEvolve (ours, v15)", P.labels("v15/evo_xsec"), ps.COLORS["hero"], "o"), ("EvoDexBots", P.evodex(), ps.COLORS["foil"], "o"),
     ("House of Dextra", P.labels("v15/noevo_xsec"), ps.COLORS["neutral"], "s")]
f_sqrt = (lambda y: np.sqrt(np.clip(y, 0, None)), lambda y: y ** 2)
f_log1p = (lambda y: np.log10(1 + 10 * np.clip(y, 0, None)), lambda y: (10 ** y - 1) / 10)
SC = [("log (0.005-70)", lambda ax: (ax.set_yscale("log"), ax.set_ylim(0.005, 70)), [0.01, 0.1, 1, 10, 50]),
      ("log (0.05-70), floor at 0.05", lambda ax: (ax.set_yscale("log"), ax.set_ylim(0.05, 70)), [0.1, 1, 10, 50]),
      ("symlog, linear below 0.1", lambda ax: (ax.set_yscale("symlog", linthresh=0.1, linscale=0.6), ax.set_ylim(0, 70)), [0, 0.1, 1, 10, 50]),
      ("asinh (linear width 0.2)", lambda ax: (ax.set_yscale("asinh", linear_width=0.2), ax.set_ylim(0, 70)), [0, 0.2, 1, 5, 20, 50]),
      ("log10(1 + 10y)", lambda ax: (ax.set_yscale("function", functions=f_log1p), ax.set_ylim(0, 70)), [0, 0.1, 1, 10, 50]),
      ("square root", lambda ax: (ax.set_yscale("function", functions=f_sqrt), ax.set_ylim(0, 50)), [0, 1, 5, 10, 20, 40])]
ps.configure(scale=1.0)
fig, axes = plt.subplots(2, 3, figsize=(ps.COLUMN_WIDTH * 2.2, 4.4))
lines = []
for ax, (title, setup, ticks) in zip(axes.flat, SC):
    ps.style_axis(ax)
    for name, d, col, mk in M:
        G = sorted(d); x = [(g + 1) * P.STEP for g in G]; y = [max(d[g], 1e-4) for g in G]
        ln, = ax.plot(x, y, "-" + mk, color=col, lw=1.3, ms=2.2, markeredgecolor="white", markeredgewidth=0.4)
        if ax is axes.flat[0]:
            lines.append(ln)
    setup(ax)
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.set_xlim(0, P.CAP * P.STEP + 0.5); ax.set_title(title, loc="left", fontsize=7)
for ax in axes[1]:
    ax.set_xlabel("Environment steps (B)")
for ax in axes[:, 0]:
    ax.set_ylabel("Peak design fitness")
ps.bottom_legend(fig, lines, [m[0] for m in M], y=-0.01, ncol=3)
fig.tight_layout(rect=(0, 0.06, 1, 1))
ps.save_figure(fig, P.D / "reports/exp1_v15_scale_options", formats=("png",))
