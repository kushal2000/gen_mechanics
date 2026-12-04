"""Fine-tune vs scratch on each of the 8 vendor hands, every step logged so far (2 Dec 2026; the user: "make the
finetunability plot with all the data we have from all 8 hands"). One panel per hand (runs joined with their
continuations, restart warm-up skipped: plot_finetune_vs_scratch.runs), the user's paper style; a hand render in each
panel's corner. Runs are being continued to 5 B steps; re-run to refresh.
    .venv_isaacsim/bin/python experiments/30nov_wuji/plot_finetune_grid.py"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
sys.path[:0] = [str(HERE)]
import plot_finetune_vs_scratch as P  # noqa: E402
ps = P.ps
ORDER = ["wuji", "allegro", "leap", "tesollo", "xhand", "shadow", "sharpa", "dex3"]


def main():
    R = P.runs()
    ps.configure(scale=1.0)
    fig, axes = plt.subplots(2, 4, figsize=(ps.COLUMN_WIDTH * 2, 4.0), sharey=True)
    xmax = max(v[0][-1] for v in R.values())
    l1 = l2 = None
    for ax, h in zip(axes.flat, ORDER):
        ps.style_axis(ax)
        for m, col in (("finetune", ps.COLORS["hero"]), ("scratch", ps.COLORS["foil"])):
            if f"{h}_{m}" not in R:
                continue
            x, y = R[f"{h}_{m}"]
            k = max(1, len(x) // 300)
            ln, = ax.plot(x[::k], y[::k], color=col, lw=1.3)
            ax.annotate(f"{y[-1]:.0f}", (x[-1], y[-1]), textcoords="offset points", xytext=(2, 0), va="center", fontsize=5.5, color=col)
            if m == "finetune":
                l1 = ln
            else:
                l2 = ln
        ax.axhline(50, color=ps.COLORS["neutral"], lw=0.5, ls=":")
        ax.set_xlim(0, xmax * 1.08); ax.set_ylim(-2, 55)
        ax.set_title(P.NAME[h], loc="left", fontsize=8)
        ia = ax.inset_axes([0.74, 0.97, 0.26, 0.34]); ia.imshow(P.icon(h)); ia.set_xticks([]); ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_color(ps.COLORS["neutral"]); sp.set_linewidth(0.4)
    for ax in axes[1]:
        ax.set_xlabel("Env steps on the hand (B)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Goals / episode")
    ps.bottom_legend(fig, [l1, l2], ["Fine-tune co-evolved policy (Ours)", "From scratch"], y=-0.01, ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    ps.save_figure(fig, P.REPO / "debug_outputs/coevolve/reports/finetune_vs_scratch_grid", formats=("png",))
    for h in ORDER:
        print(h, {m: (round(R[f"{h}_{m}"][0][-1], 2), round(float(R[f"{h}_{m}"][1][-1]), 1)) for m in ("finetune", "scratch") if f"{h}_{m}" in R})


if __name__ == "__main__":
    main()
