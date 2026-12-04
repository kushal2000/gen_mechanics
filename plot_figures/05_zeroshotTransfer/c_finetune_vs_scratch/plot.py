"""Fig. 5c draft (4 Dec 2026): single-hand training on each commercial hand, fine-tuning a co-evolved policy vs training
from scratch (goals/episode vs environment steps on the target hand; 0.02 B-step bin means of the wandb training log).
CAVEAT: the fine-tune starts from v14 gen 10 (fresh critic), NOT from ours (v15/evo_xsec); hands are the 30 Nov
calibration (_canoncmount), not the cal2 set of panels a/b. Last panel: mean over the 8 hands, up to the earliest
point where any run ends (so no hand drops out of the average).
Data: plot_figures/data/zero_shot_transfer/finetune/finetune_curves.csv.
    python3 plot_figures/05_zeroshotTransfer/c_finetune_vs_scratch/plot.py      (repo root)"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
C = defaultdict(list)
for r in csv.DictReader(open(R / "plot_figures/data/zero_shot_transfer/finetune/finetune_curves.csv")):
    C[(r["hand"], r["mode"])].append((float(r["steps_B"]), float(r["goals_per_episode"])))
C = {k: np.array(v).T for k, v in C.items()}
HANDS = ["wuji", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]
NAME = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "tesollo": "Tesollo", "dex3": "Dex3",
        "shadow": "Shadow", "sharpa": "SHARPA"}
COL = {"finetune": ps.COLORS["hero"], "scratch": ps.COLORS["foil"]}
XMAX = 5.0
ps.configure(scale=0.9)
fig, axes = plt.subplots(3, 3, figsize=(ps.TEXT_WIDTH * 0.75, 4.6), sharex=True, sharey=True)
for ax, h in zip(axes.flat, HANDS + ["mean"]):
    ps.style_axis(ax); ax.axhline(50, color=ps.COLORS["neutral"], lw=0.5, ls=":")
    if h == "mean":       # mean over the hands where BOTH arms have data, up to the earliest end (no jumps from drop-outs)
        both = [k for k in HANDS if (k, "finetune") in C and (k, "scratch") in C]
        g = np.linspace(0, min(min(C[(k, m)][0][-1] for m in ("finetune", "scratch")) for k in both), 400)
        for m in ("finetune", "scratch"):
            ax.plot(g, np.mean([np.interp(g, *C[(k, m)]) for k in both], 0), color=COL[m], lw=1.4)
        ax.text(0.97, 0.55, f"mean of {len(both)} hands\n(to {g[-1]:.2f} B, the earliest\nrun end)", transform=ax.transAxes,
                ha="right", va="center", fontsize=5.5, color=ps.COLORS["muted_ink"])
        ax.set_title("Mean", fontsize=8, fontweight="bold")
    else:
        for m in ("finetune", "scratch"):
            if (h, m) in C:
                ax.plot(*C[(h, m)], color=COL[m], lw=1.1)
        ax.set_title(NAME[h], fontsize=8)
    ax.set_xlim(0, XMAX); ax.set_ylim(-2, 53)
for ax in axes[-1]:
    ax.set_xlabel("Steps on target hand (B)")
for ax in axes[:, 0]:
    ax.set_ylabel("Goals / episode")
hs = [plt.Line2D([], [], color=COL[m], lw=1.6) for m in ("finetune", "scratch")]
fig.tight_layout(rect=(0, 0.06, 1, 1))
ps.bottom_legend(fig, hs, ["Fine-tune co-evolved policy (v14 gen 10, fresh critic)", "From scratch"], y=0.0, ncol=2)
for ext, dpi in (("png", 300), ("pdf", None)):     # user rule: PNG (300 dpi) + PDF side by side, same name
    fig.savefig(HERE / "finetune_vs_scratch.{}".format(ext), dpi=dpi or "figure", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    print(HERE / "finetune_vs_scratch.{}".format(ext))
