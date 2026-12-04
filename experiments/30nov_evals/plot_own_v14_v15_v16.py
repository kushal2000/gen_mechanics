"""Own-design skill by generation, v14 / v15 / v16 (2 Dec 2026; the user's paper style, linear axes): the population's
mean goals / episode on its own designs (training labels: last 25% of each generation, ~6 envs per design) and the share
of designs reaching 1 goal / episode. One run each.
    .venv_isaacsim/bin/python experiments/30nov_evals/plot_own_v14_v15_v16.py"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
# 2 Dec: all three search designs on FITNESS (goals / episode; config label "goals"), so the legend names what differs
RUNS = [("v16/evo_shell_motor", "v16: v15 + finger shells, joints-per-finger niche", ps.BLUE_RAMP[0]),
        ("v15/evo_xsec", "v15: 1,512 evolutionary niches, random link cross-sections", ps.BLUE_RAMP[2]),
        ("v14/k5_allf", "v14: 153 niches", ps.COLORS["foil"])]
# end-label offsets (points) per panel, so labels clear the other lines
OFF = {("v16/evo_shell_motor", 1): (-4, 8, "right"), ("v15/evo_xsec", 1): (2, -10, "left")}


def own(run):
    out = {}
    for f in glob.glob(str(R / f"debug_outputs/coevolve/{run}/gen_*/labels.json")):
        x = np.array([v[0] for v in json.load(open(f)).values()])
        out[int(Path(f).parent.name[4:])] = (x.mean(), (x >= 1).mean() * 100)
    return out


def main():
    ps.configure(scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(ps.COLUMN_WIDTH * 2, 2.4))
    lines = []
    for j, (ax, title, yl) in enumerate(zip(axes, ("Population mean", "Designs at >= 1 goal / episode"),
                                            ("Own goals / episode", "% of designs"))):
        ps.style_axis(ax)
        for run, label, col in RUNS:
            d = own(run); G = sorted(d); y = [d[g][j] for g in G]
            print(run, j, {g: round(v, 2) for g, v in zip(G, y)}) if j == 0 else None
            ln, = ax.plot(G, y, "-o", color=col, lw=1.6, ms=2.8, markeredgecolor="white", markeredgewidth=0.5)
            dx, dy, ha = OFF.get((run, j), (4, 0, "left"))
            ax.annotate(f"{y[-1]:.1f}" if j == 0 else f"{y[-1]:.0f}%", (G[-1], y[-1]), textcoords="offset points",
                        xytext=(dx, dy), va="center", ha=ha, fontsize=6.5, color=col)
            if j == 0:
                lines.append(ln)
        ax.set_ylim(0, None); ax.set_xlabel("Co-evolution generation (1.02 B env steps each)"); ax.set_ylabel(yl)
        ax.set_title(title, loc="left")
    ps.bottom_legend(fig, lines, [r[1] for r in RUNS], y=-0.02, ncol=3)
    fig.text(0.5, -0.07, "All three search designs on fitness (own goals / episode); one run each.", ha="center", fontsize=6.5,
             color=ps.COLORS["muted_ink"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports/own_skill_v14_v15_v16", formats=("png",))


if __name__ == "__main__":
    main()
