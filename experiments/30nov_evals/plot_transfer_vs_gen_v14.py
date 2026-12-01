"""v14 zero-shot transfer to the calibrated vendor hands, by generation (updated 1 Dec 2026 with gens 12-16; the user's
paper style, one-phase-paper/figures_drafts/paper_style.py).

Mean goals / episode over the 8-hand headline set: Wuji, LEAP (finger abduction clipped to +-30 deg, the headline asset
since the 1 Dec calibration audit), Allegro, Dex3, Tesollo, XHand, Shadow, SHARPA. Source: v14's transfer monitor
(experiments/29nov_v14/results/transfer.json; 50 episodes per hand, sampled actions; the monitor backfilled the clipped
LEAP and SHARPA for every generation). One run.

    .venv_isaacsim/bin/python experiments/30nov_evals/plot_transfer_vs_gen_v14.py
"""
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

HANDS = ["wuji2_left_uniform_handonly_canoncmount", "leap_left_uniform_handonly_canoncmount_abd30",
         "allegro_left_uniform_handonly_canoncmount", "dex3_left_uniform_handonly_canoncmount",
         "tesollo_left_uniform_handonly_canoncmount", "xhand_left_uniform_handonly_canoncmount",
         "shadow_left_uniform_handonly_canonmount", "sharpa_left_uniform_handonly_canonmount"]


def main() -> None:
    T = json.load(open(R / "experiments/29nov_v14/results/transfer.json"))
    per = {}
    for h in HANDS:
        for lab, p in T[h]["policies"].items():
            if lab.startswith("v14/k5_allf:") and not lab.endswith(":mean"):
                per.setdefault(int(lab.split(":")[1]), {})[h] = p["goals_per_episode"]
    G = sorted(g for g, c in per.items() if all(h in c for h in HANDS))
    mean = np.array([np.mean([per[g][h] for h in HANDS]) for g in G])
    print({g: round(float(m), 3) for g, m in zip(G, mean)})

    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.3))
    ps.style_axis(ax)
    ax.plot(G, mean, "-o", color=ps.COLORS["hero"], lw=1.6, ms=3.2, markeredgecolor="white", markeredgewidth=0.6)
    ax.annotate(f"{mean[-1]:.2f}", (G[-1], mean[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7.5)
    ax.set_xticks(G[::2]); ax.set_xlim(-0.5, G[-1] + 1.3); ax.set_ylim(0, max(mean) * 1.15)
    ax.set_xlabel("Co-evolution generation (1.02 B env steps each)")
    ax.set_ylabel("Zero-shot goals / episode")
    ax.set_title("Transfer to 8 commercial hands (mean)", loc="left")
    fig.tight_layout()
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports/transfer_vs_gen_v14", formats=("png",))


if __name__ == "__main__":
    main()
