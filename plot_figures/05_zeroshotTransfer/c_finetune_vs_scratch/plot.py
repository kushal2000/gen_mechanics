"""Fig. 5c draft (4 Dec 2026): single-hand training on each commercial hand, fine-tuning a co-evolved policy vs training
from scratch (goals/episode vs environment steps on the target hand; 0.02 B-step bin means of the wandb training log).
CAVEAT: the fine-tune starts from v14 gen 10 (fresh critic), NOT from ours (v15/evo_xsec); hands are the 30 Nov
calibration (_canoncmount), not the cal2 set of panels a/b. Last panel: mean over the 8 hands out to 5 B. A run that ended
before 5 B is held at its final value (mean of its last 2% of logged points) if it had plateaued (build_finetune.py:
plateau()); those parts are thin dashed lines in the per-hand panels and `extrapolated` = True in the CSV.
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
C, E = defaultdict(list), defaultdict(list)       # real (logged) points / carried-forward points
for r in csv.DictReader(open(R / "plot_figures/data/zero_shot_transfer/finetune/finetune_curves.csv")):
    (E if r.get("extrapolated") == "True" else C)[(r["hand"], r["mode"])].append((float(r["steps_B"]), float(r["goals_per_episode"])))
C = {k: np.array(v).T for k, v in C.items()}; E = {k: np.array(v).T for k, v in E.items()}
FULL = {k: np.concatenate([C[k], E[k]], axis=1) if k in E else C[k] for k in C}      # real + carried, for the mean
HANDS = ["wuji", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]
NAME = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "tesollo": "Tesollo", "dex3": "Dex3",
        "shadow": "Shadow", "sharpa": "SHARPA"}
COL = {"finetune": ps.COLORS["hero"], "scratch": ps.COLORS["foil"]}
XMAX = float(__import__("os").environ.get("FT_MAX_B", 5.0))   # FT_MAX_B=4: plot to 4 B
ps.configure(scale=0.9)
fig, axes = plt.subplots(3, 3, figsize=(ps.TEXT_WIDTH * 0.75, 4.6), sharex=True, sharey=True)
for ax, h in zip(axes.flat, HANDS + ["mean"]):
    ps.style_axis(ax); ax.axhline(50, color=ps.COLORS["neutral"], lw=0.5, ls=":")
    if h == "mean":       # mean over the 8 hands to 5 B; runs that ended early (and had plateaued) held at their final value
        both = [k for k in HANDS if (k, "finetune") in FULL and (k, "scratch") in FULL]
        g = np.linspace(0, XMAX, 500)
        cover = np.array([g <= min(FULL[(k, m)][0][-1] + 0.011 for m in ("finetune", "scratch")) for k in both])
        nh = cover.sum(0)
        for m in ("finetune", "scratch"):
            y = np.sum([np.where(cover[i], np.interp(g, *FULL[(k, m)]), 0) for i, k in enumerate(both)], 0) / np.maximum(nh, 1)
            ax.plot(g[nh > 0], y[nh > 0], color=COL[m], lw=1.4)
        held = sorted({NAME[k] for (k, m) in E})
        note = f"mean of {nh.max()} hands" + ("\nruns that ended early\nheld at final value\n(dashed): " + ",\n".join(", ".join(held[k:k + 2]) for k in range(0, len(held), 2)) if held else "")
        if nh[nh > 0].min() < nh.max():
            note += f"\n({nh[nh > 0].min()} hands at the end)"
        ax.text(0.97, 0.06, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color=ps.COLORS["muted_ink"])
        ax.set_title("Mean", fontsize=8, fontweight="bold")
    else:
        for m in ("finetune", "scratch"):
            if (h, m) in C:
                ax.plot(*C[(h, m)], color=COL[m], lw=1.1)
            if (h, m) in E:            # carried-forward part: thin dashed, from the last logged point
                ax.plot(np.r_[C[(h, m)][0][-1], E[(h, m)][0]], np.r_[E[(h, m)][1][0], E[(h, m)][1]], color=COL[m], lw=0.7, ls=(0, (3, 2)))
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
