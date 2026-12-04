"""Fig. 5b draft (4 Dec 2026): zero-shot goals/episode per commercial hand (cal2 calibrated set) at each method's
headline generation: ours at gen 19 (= the baselines' final generation, matched budget) and at its latest evaluated
generation, House of Dextra gen 19, CoEvolve-greedy gen 19. Bars: mean over evaluation samples (independent hand
orders); error bars: sd over samples (none when n = 1). "Mean" = the 8-hand mean.
Data: plot_figures/data/zero_shot_transfer/zero_shot/headline.csv.
    python3 plot_figures/05_zeroshotTransfer/b_per_hand_headline/plot.py      (repo root)"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()); HERE = Path(__file__).resolve().parent
rows = [r for r in csv.DictReader(open(R / "plot_figures/data/zero_shot_transfer/zero_shot/headline.csv"))
        if r["generation"].isdigit()]          # single generations only (the 3-gen window rows are "G0-G2")
HANDS = ["wuji", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa", "ALL"]
NAME = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "tesollo": "Tesollo", "dex3": "Dex3",
        "shadow": "Shadow", "sharpa": "SHARPA", "ALL": "Mean"}
ours_g = sorted({int(r["generation"]) for r in rows if r["method"] == "ours"})
BARS = [("ours", ours_g[0], f"Ours (MAP-Elites), gen {ours_g[0]}", ps.COLORS["hero"])]
if len(ours_g) > 1:
    BARS.append(("ours", ours_g[-1], f"Ours (MAP-Elites), gen {ours_g[-1]}", ps.COLORS["hero_light"]))
BARS += [("hod", 19, "House of Dextra, gen 19", ps.COLORS["foil"]), ("greedy", 19, "CoEvolve-greedy, gen 19", ps.COLORS["third"])]
BARS = [b for b in BARS if any(r["method"] == b[0] and int(r["generation"]) == b[1] for r in rows)]
ps.configure(); fig, ax = plt.subplots(figsize=(ps.TEXT_WIDTH * 0.62, 2.3)); ps.style_axis(ax)
w = 0.8 / len(BARS); x = np.arange(len(HANDS), dtype=float); x[-1] += 0.4; hs = []
for k, (m, g, name, col) in enumerate(BARS):
    d = {r["hand"]: r for r in rows if r["method"] == m and int(r["generation"]) == g}
    mu = np.array([float(d[h]["goals_mean"]) if h in d else np.nan for h in HANDS])
    sd = np.array([float(d[h]["goals_sd"]) if h in d and d[h]["goals_sd"] else 0.0 for h in HANDS])
    n = d["ALL"]["n_samples"] if "ALL" in d else "?"
    hs.append((ax.bar(x + (k - (len(BARS) - 1) / 2) * w, mu, w * 0.92, color=col, alpha=ps.BAR_ALPHA,
                      yerr=sd, error_kw=dict(elinewidth=0.7, capsize=1.2, ecolor=ps.COLORS["spine"])), f"{name} (n={n})"))
ax.axvline((x[-2] + x[-1]) / 2, color=ps.COLORS["neutral"], lw=0.6, ls=":")
ax.set_xticks(x); ax.set_xticklabels([NAME[h] for h in HANDS], fontsize=6.5); ax.set_ylabel("Zero-shot goals / episode")
fig.subplots_adjust(bottom=0.3)
ps.bottom_legend(fig, [h for h, _ in hs], [n for _, n in hs], ncol=2, y=0.0)
for ext, dpi in (("png", 300), ("pdf", None)):     # user rule: PNG (300 dpi) + PDF side by side, same name
    fig.savefig(HERE / "per_hand_headline.{}".format(ext), dpi=dpi or "figure", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    print(HERE / "per_hand_headline.{}".format(ext))
