"""Exp 1 on the v15 design space, PRELIMINARY (2 Dec 2026): peak design fitness (goals / episode) vs cumulative env steps
(1.02 B per generation) for ours (v15/evo_xsec), EvoDexBots (evodex/latent_v15) and House of Dextra (v15/noevo_xsec).
Prelim sources: ours and HoD = the best TRAINING label of each generation's trained designs (~6 envs per design);
EvoDex = the best design's own training fitness (2,048 envs). The final version replaces all three with the best of each
generation's top 100 re-evaluated over 100 episodes (HoD: its from-scratch search with the frozen policy), in progress.
    .venv_isaacsim/bin/python experiments/01dec_exp1/plot_exp1_v15.py"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
D = R / "debug_outputs/coevolve"; STEP = 1.024; CAP = 20


def labels(run):
    out = {}
    for f in glob.glob(str(D / run / "gen_*/labels.json")):
        g = int(Path(f).parent.name[4:])
        if g < CAP:
            out[g] = max(v[0] for v in json.load(open(f)).values())
    return out


def evodex():
    out = {}
    for f in glob.glob(str(D / "evodex/latent_v15/gen_*/summary.json")):
        g = int(Path(f).parent.name[4:])
        if g < CAP:
            out[g] = max(v["goals"] for v in json.load(open(f))["designs"].values())
    return out


def reeval(pattern, rx):
    """FINAL (2 Dec): best re-evaluated design per generation (100 episodes each). Ours: each gen's top 100 by training
    label; HoD: the from-scratch search's top 100 + its top 10 trained (frozen gen-G policy); EvoDex: every design."""
    import re
    out = {}
    for f in glob.glob(str(D / pattern)):
        g = int(re.search(rx, f).group(1))
        if g < CAP:
            out[g] = max(x["goals_per_episode"] for x in json.load(open(f)).values())
    return out


FINAL = "--prelim" not in sys.argv


def main():
    if FINAL:
        M = [("CoEvolve (ours, v15)", reeval("v15/exp1_ours/top100_eval_g*.json", r"_g(\d+)\.json"), ps.COLORS["hero"], "o"),
             ("EvoDexBots", reeval("v15/exp1_evodex/all_eval_g*.json", r"_g(\d+)\.json"), ps.COLORS["foil"], "o"),
             ("House of Dextra", reeval("v15/exp1_hod_search/g*/eval.json", r"/g(\d+)/"), ps.COLORS["neutral"], "s")]
    else:
        M = [("CoEvolve (ours, v15)", labels("v15/evo_xsec"), ps.COLORS["hero"], "o"),
             ("EvoDexBots", evodex(), ps.COLORS["foil"], "o"),
             ("House of Dextra", labels("v15/noevo_xsec"), ps.COLORS["neutral"], "s")]
    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.4)); ps.style_axis(ax)
    lines = []
    for name, d, col, mk in M:
        G = sorted(d); x = [(g + 1) * STEP for g in G]; y = [d[g] for g in G]
        print(name, {g: round(d[g], 2) for g in G})
        ln, = ax.plot(x, y, "-" + mk, color=col, lw=1.5, ms=2.8, markeredgecolor="white", markeredgewidth=0.5); lines.append(ln)
        ax.annotate(f"{y[-1]:.2f}" if y[-1] < 10 else f"{y[-1]:.0f}", (x[-1], y[-1]), textcoords="offset points", xytext=(4, {"EvoDexBots": -5, "House of Dextra": 5}.get(name, 0)),
                    va="center", fontsize=6.5, color=col)
    # 2 Dec: y on log10(1 + 10 y) -- ~linear below 0.1, logarithmic above; an honest 0 without a symlog kink (picked from
    # experiments/01dec_exp1/plot_exp1_v15_scales.py's six options; the user preferred it over a linear axis + inset)
    f = (lambda y: np.log10(1 + 10 * np.clip(y, 0, None)), lambda y: (10 ** y - 1) / 10)
    ax.set_yscale("function", functions=f); ax.set_ylim(0, 70)
    ax.set_yticks([0, 0.1, 1, 10, 50]); ax.set_yticklabels(["0", "0.1", "1", "10", "50"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(0, CAP * STEP + 1.5)
    ax.set_xlabel("Environment steps (B)"); ax.set_ylabel("Peak design fitness (goals / episode)")
    ax.set_title("Best design per generation, re-evaluated (100 episodes)" if FINAL else "Prelim: best design per generation (training labels)",
                 loc="left", fontsize=7.5)
    ps.bottom_legend(fig, lines, [m[0] for m in M], y=-0.02, ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    ps.save_figure(fig, D / ("reports/exp1_v15_peak_vs_steps" if FINAL else "reports/exp1_v15_peak_vs_steps_prelim"), formats=("png",))


if __name__ == "__main__":
    main()
