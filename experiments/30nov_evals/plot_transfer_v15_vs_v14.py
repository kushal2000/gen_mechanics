"""Zero-shot transfer by generation, v16 / v15 (evolutionary niches) / v14 (1 Dec 2026; the user's paper style).

Mean goals / episode over the 8 calibrated vendor hands (Wuji, LEAP with abduction clipped to +-30 deg, Allegro, Dex3,
Tesollo, XHand, Shadow, SHARPA). One evaluator for both runs: zero_shot_multi.py (all 8 hands in one scene, 100 envs per
hand, each env's first episode, sampled actions). Only results whose LEAP is the clipped asset are used (v14 gens 10-12
were re-scored for that in multi_test_v14v15_fill.json). One run each.

    .venv_isaacsim/bin/python experiments/30nov_evals/plot_transfer_v15_vs_v14.py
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

HANDS = ["wuji2_left_uniform_handonly_canoncmount", "leap_left_uniform_handonly_canoncmount_abd30",
         "allegro_left_uniform_handonly_canoncmount", "dex3_left_uniform_handonly_canoncmount",
         "tesollo_left_uniform_handonly_canoncmount", "xhand_left_uniform_handonly_canoncmount",
         "shadow_left_uniform_handonly_canonmount", "sharpa_left_uniform_handonly_canonmount"]
RUNS = {"v16/evo_shell_motor": "v16: + finger shells, joints-per-finger niche", "v15/evo_xsec": "v15: evolutionary niches", "v14/k5_allf": "v14"}


def collect() -> dict:
    out = {r: {} for r in RUNS}
    for f in sorted(glob.glob(str(R / "experiments/30nov_evals/results/multi_test_v1[456]*.json"))):
        d = json.load(open(f))
        labs = {lab for h in d for lab in d[h]["policies"]}
        for lab in labs:
            run, g = lab.split(":")
            if run not in out or g.endswith("mean"):
                continue
            # 2 Dec (the user): pinky CMC always locked -- prefer <hand>_lockpinky for Shadow / SHARPA where scored
            # later 2 Dec (the user: "fix the thumb + pinky locked"): Shadow _lockcmcfe, SHARPA _lockcmcaa, else _lockpinky
            def best(h):
                for suf in {"shadow": ("_lockcmcfe", "_lockpinky"), "sharpa": ("_lockcmcaa", "_lockpinky")}.get(h.split("_")[0], ()):
                    if h + suf in d and lab in d[h + suf]["policies"]:
                        return h + suf
                return h
            pick = [best(h) for h in HANDS]
            if all(h in d and lab in d[h]["policies"] for h in pick):
                out[run][int(g)] = float(np.mean([d[h]["policies"][lab]["goals_per_episode"] for h in pick]))
    return out


def main() -> None:
    data = collect()
    for r, v in data.items():
        print(r, {g: round(x, 3) for g, x in sorted(v.items())})
    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.8))
    ps.style_axis(ax)
    lines = []
    for r, col in (("v16/evo_shell_motor", ps.BLUE_RAMP[0]), ("v15/evo_xsec", ps.BLUE_RAMP[2]), ("v14/k5_allf", ps.COLORS["foil"])):
        if not data[r]:
            continue
        G = sorted(data[r]); y = [data[r][g] for g in G]
        ln, = ax.plot(G, y, "-o", color=col, lw=1.6, ms=3.2, markeredgecolor="white", markeredgewidth=0.6)
        ax.annotate(f"{y[-1]:.2f}", (G[-1], y[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7, color=col)
        lines.append(ln)
    gmax = max(max(v) for v in data.values() if v)
    ax.set_xlim(min(min(v) for v in data.values() if v) - 0.5, gmax + 1.3)
    ax.set_ylim(0, max(max(v.values()) for v in data.values() if v) * 1.18)
    ax.set_xlabel("Co-evolution generation (1.02 B env steps each)")
    ax.set_ylabel("Zero-shot goals / episode")
    ax.set_title("Transfer to 8 commercial hands (mean)", loc="left")
    ps.bottom_legend(fig, lines, [RUNS[r] for r in ("v16/evo_shell_motor", "v15/evo_xsec", "v14/k5_allf") if data[r]], y=-0.02, ncol=1)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports/transfer_v14_v15_v16", formats=("png",))


if __name__ == "__main__":
    main()
