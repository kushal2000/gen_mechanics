"""Zero-shot transfer by generation on the v15 design space: ours (v15/evo_xsec, co-evolution) vs House of Dextra
(v15/noevo_xsec, the same seeds and learner, no design search) -- Exp 2's "no design evolution" baseline (2 Dec 2026;
the user's paper style). Mean goals / episode over the 8 calibrated vendor hands, one-scene eval (zero_shot_multi.py,
100 envs per hand, sampled actions). ASSETS = "orig" (Shadow / SHARPA as originally calibrated) or "locked" (Shadow
_lockcmcfe, SHARPA _lockcmcaa: the headline since 2 Dec); a generation is plotted only where all 8 are scored.
    .venv_isaacsim/bin/python experiments/30nov_evals/plot_transfer_hod_vs_ours.py [orig|locked]"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402
ASSETS = sys.argv[1] if len(sys.argv) > 1 else "orig"
H = ["wuji2_left_uniform_handonly_canoncmount", "leap_left_uniform_handonly_canoncmount_abd30",
     "allegro_left_uniform_handonly_canoncmount", "dex3_left_uniform_handonly_canoncmount",
     "tesollo_left_uniform_handonly_canoncmount", "xhand_left_uniform_handonly_canoncmount",
     "shadow_left_uniform_handonly_canonmount" + ("_lockcmcfe" if ASSETS == "locked" else ""),
     "sharpa_left_uniform_handonly_canonmount" + ("_lockcmcaa" if ASSETS == "locked" else "")]
RUNS = [("v15/evo_xsec", "CoEvolve (ours)", ps.COLORS["hero"], "o"), ("v15/noevo_xsec", "House of Dextra (no design search)", ps.COLORS["neutral"], "s")]


def collect():
    rows = {}                                    # (run, gen) -> {hand: goals}
    for f in sorted(glob.glob(str(R / "experiments/30nov_evals/results/multi_test_*.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        for h, v in d.items():
            if not isinstance(v, dict) or "policies" not in v:
                continue
            for lab, m in v["policies"].items():
                run, _, g = lab.partition(":")
                if any(run == r[0] for r in RUNS) and g.isdigit():
                    rows.setdefault((run, int(g)), {})[h] = m["goals_per_episode"]
    return {r[0]: {g: float(np.mean([v[h] for h in H])) for (run, g), v in rows.items() if run == r[0] and all(h in v for h in H)} for r in RUNS}


def main():
    data = collect()
    for k, v in data.items():
        print(k, {g: round(x, 3) for g, x in sorted(v.items())})
    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.4)); ps.style_axis(ax)
    lines = []
    for run, label, col, mk in RUNS:
        G = sorted(data[run]); y = [data[run][g] for g in G]
        ln, = ax.plot(G, y, "-" + mk, color=col, lw=1.6, ms=3, markeredgecolor="white", markeredgewidth=0.5); lines.append(ln)
        ax.annotate(f"{y[-1]:.2f}", (G[-1], y[-1]), textcoords="offset points", xytext=(4, 0), va="center", fontsize=7, color=col)
    ax.set_ylim(0, None); ax.set_xlim(3.5, 20); ax.set_xticks([4, 8, 12, 16, 20])
    ax.set_xlabel("Generation (1.02 B env steps each)"); ax.set_ylabel("Zero-shot goals / episode")
    ax.set_title("Zero-shot transfer to 8 commercial hands", loc="left", fontsize=7.5)
    ps.bottom_legend(fig, lines, [r[1] for r in RUNS], y=-0.02, ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    ps.save_figure(fig, R / f"debug_outputs/coevolve/reports/transfer_hod_vs_ours_{ASSETS}", formats=("png",))


if __name__ == "__main__":
    main()
