"""v14 only (30 Nov 2026, the user: the transfer-vs-generation plot without baselines): zero-shot transfer of each
v14/k5_allf generation's policy to the CALIBRATED vendor hands, mean goals / episode over the 7 original vendor hands
(SHARPA excluded: not scored for every generation), against generation. Source: v14's transfer monitor
(experiments/29nov_v14/results/transfer.json, 50 episodes per hand, sampled actions). Same numbers as the v14 line of
plot_transfer_vs_gen.py.

    .venv_isaacsim/bin/python experiments/30nov_evals/plot_transfer_vs_gen_v14.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
H7 = ["wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow"]
rows = {}
for h, v in json.load(open(R / "experiments/29nov_v14/results/transfer.json")).items():
    k = h.split("_left")[0]
    if k not in H7 or not (h.endswith("_canoncmount") or h.endswith("_canonmount")): continue
    for lab, p in v["policies"].items():
        if lab.startswith("v14/k5_allf:") and not lab.endswith(":mean"):
            rows.setdefault(int(lab.split(":")[1]), {})[k] = p["goals_per_episode"]
tr = {g: float(np.mean([c[h] for h in H7])) for g, c in rows.items() if all(h in c for h in H7)}
print(tr)
INK, INK2, GRID, COL = "#191919", "#666666", "#e6e6e6", "#257de0"
fig, a = plt.subplots(1, 1, figsize=(7.5, 4.5), facecolor="white")
G = sorted(tr)
a.plot(G, [tr[g] for g in G], "-o", color=COL, lw=2, ms=6, markeredgecolor="white", markeredgewidth=1.5)
a.annotate(f"{tr[G[-1]]:.2f}", (G[-1], tr[G[-1]]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=INK)
a.set_title("v14 co-evolution: zero-shot transfer to calibrated vendor hands, by generation", loc="left", fontsize=11, color=INK)
a.set_xlabel("generation (1.02 B env steps each)", color=INK2); a.set_ylabel("goals / episode, mean of 7 vendor hands", color=INK2)
a.set_xticks(G); a.set_ylim(bottom=0)
a.grid(axis="y", color=GRID); a.set_axisbelow(True)
for s in ("top", "right"): a.spines[s].set_visible(False)
for s in ("left", "bottom"): a.spines[s].set_color("#bdbdbd")
a.tick_params(colors=INK2)
fig.text(0.01, 0.015, "Wuji, LEAP, Allegro, Dex3, Tesollo, XHand, Shadow; calibrated = grammar joint signs + palm-centre origin;\n"
         "sampled actions; 50 episodes per hand (transfer monitor); one run.", fontsize=7, color=INK2, wrap=True)
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = R / "debug_outputs/coevolve/reports/transfer_vs_gen_v14.png"; out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor="white"); print(out)
