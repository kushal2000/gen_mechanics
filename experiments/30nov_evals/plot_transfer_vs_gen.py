"""Zero-shot transfer to the CALIBRATED vendor hands by generation, v12 vs v14 (30 Nov 2026): left, mean goals / episode
over the 7 original vendor hands (SHARPA excluded: not scored for every generation) against generation (each = 1.02 B env
steps); right, the same against each policy's own-design skill (log x), i.e. at matched competence. Sampled actions.
Sources: v14's transfer monitor (50 episodes per hand); v12's calibrated evals (gens 8, 16 at 100; others 50).

    .venv_isaacsim/bin/python experiments/30nov_evals/plot_transfer_vs_gen.py
"""
import glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
H7 = ["wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow"]
def own(run):
    return {int(Path(f).parent.name[4:]): float(np.mean([x[0] for x in json.load(open(f)).values()]))
            for f in glob.glob(str(R / f"debug_outputs/coevolve/{run}/gen_*/labels.json"))}
def cal(files, prefix):
    rows = {}
    for f in files:
        f = R / f
        if not f.exists(): continue
        for h, v in json.load(open(f)).items():
            k = h.split("_left")[0]
            if k not in H7 or not (h.endswith("_canoncmount") or h.endswith("_canonmount")): continue
            for lab, p in v["policies"].items():
                if lab.startswith(prefix) and not lab.endswith(":mean"):
                    rows.setdefault(int(lab.split(":")[1]), {})[k] = p["goals_per_episode"]
    return {g: float(np.mean([c[h] for h in H7])) for g, c in rows.items() if all(h in c for h in H7)}
runs = {"v12 (grammar v9)": (cal(["experiments/28nov_v12/results/calibrated_vendor_early.json", "experiments/28nov_v12/results/calibrated_vendor_traj.json",
                                  "experiments/28nov_v12/results/calibrated_vendor.json"], "v12/k5_allf:"), own("v12/k5_allf"), "#f47230"),
        "v14 (grammar v10)": (cal(["experiments/29nov_v14/results/transfer.json"], "v14/k5_allf:"), own("v14/k5_allf"), "#257de0")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
fig, a = plt.subplots(1, 1, figsize=(7.5, 4.5), facecolor="white")
for name, (tr, ow, col) in runs.items():
    G = sorted(tr)
    a.plot(G, [tr[g] for g in G], "-o", color=col, lw=2, ms=6, label=name, markeredgecolor="white", markeredgewidth=1.5)
    a.annotate(f"{tr[G[-1]]:.2f}", (G[-1], tr[G[-1]]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=INK)
a.set_title("zero-shot transfer to calibrated vendor hands, by generation", loc="left", fontsize=11, color=INK)
a.set_xlabel("generation (1.02 B env steps each)", color=INK2); a.set_ylabel("goals / episode, mean of 7 vendor hands", color=INK2)
for ax in (a,):
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc="upper left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)
fig.text(0.01, 0.015, "Wuji, LEAP, Allegro, Dex3, Tesollo, XHand, Shadow; calibrated = grammar joint signs + palm-centre origin;\nsampled actions; "
         "50-100 episodes per hand; one run each.", fontsize=7, color=INK2, wrap=True)
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = R / "debug_outputs/coevolve/reports/transfer_vs_gen_v12_v14.png"; out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, facecolor="white"); print(out)
for name, (tr, ow, _) in runs.items(): print(name, {g: round(tr[g], 3) for g in sorted(tr)})
