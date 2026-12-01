"""Live training curves of the four arms, from the per-episode records every iteration writes every 100 epochs.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/live_plot.py [--out experiments/07nov_me_grids/plots/live.png]

Per arm, per task: mean goals per episode and mean episode return over the episodes in each record dump (all trained
hands), against environment steps from the start of gen 0 (1.024B steps an iteration). Gen 0 (shared) in gray.
Vertical lines mark iteration boundaries, where each arm's search swaps in new hands. Prints the latest point per arm.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CAMP = Path("debug_outputs/me_grids/campaign_ptn")
LOGS = Path("debug_outputs/train_logs/me_grids/campaign_ptn")
GEN0 = Path("debug_outputs/me_grids/conflict_ptn")
ARMS = [("mtme", "MT-ME (per-task elites)", "#2a78d6"), ("mome", "MOME (Pareto front)", "#eb6834"),
        ("lexicase", "Lexicase (no cells)", "#1baf7a"), ("mean", "ME on the task mean (control)", "#eda100"),
        ("mome_cap", "MOME, 1 replacement/cell/round", "#7a3fc4"), ("mome_cap_lp", "MOME capped, learning progress", "#c2338a")]
INK, MUTED, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
STEPS_PER_ITER = 2604 * 16 * 24576
ENVS = 24576


def curve(design_stats: Path, T: int, offset: float, remap=None):
    """[(steps B, goals[T], return[T])] per dump. remap: the run's task index -> this plot's column (a one-task run)."""
    out = []
    for f in sorted(design_stats.glob("step_*.npz")):
        try:
            z = np.load(f)
            task, goals, ret = z["task"].astype(int), z["goals"].astype(float), z["return"].astype(float)
        except Exception:                                  # noqa: BLE001 (a dump being written)
            continue
        if len(task) == 0:
            continue
        if remap is not None:
            task = np.asarray([remap[k] for k in task])
        n = np.bincount(task, minlength=T)
        g = np.bincount(task, goals, minlength=T) / np.maximum(n, 1)
        r = np.bincount(task, ret, minlength=T) / np.maximum(n, 1)
        steps = offset + int(f.stem.split("_")[1]) * ENVS
        out.append((steps / 1e9, g, r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/07nov_me_grids/plots/live.png")
    a = ap.parse_args()
    tasks = json.loads((GEN0 / "tasks.json").read_text())
    T = len(tasks)
    g0 = next(Path("debug_outputs/train_logs/me_grids", GEN0.name).rglob("design_stats"), None)  # live, before train_run.txt
    series = {"gen0": curve(g0, T, 0.0) if g0 else []}
    old = next(Path("debug_outputs/train_logs/me_grids/conflict").rglob("design_stats"), None)
    ref = curve(old, T, 0.0) if old else []             # gen 0 before per-task reward normalization
    for rule, *_ in ARMS:
        pts = []
        for gd in sorted((LOGS / rule).glob("gen_*")):
            g = int(gd.name.split("_")[1])
            ds = next(gd.rglob("design_stats"), None)
            if ds is not None:
                pts += curve(ds, T, g * STEPS_PER_ITER)
        series[rule] = pts
    kv = []                                            # Kushal's v3, unchanged: pen_repose only
    for gd in sorted(Path("debug_outputs/train_logs/me_grids/kushal_v3/k5").glob("gen_*")):
        ds = next(gd.rglob("design_stats"), None)
        if ds is not None:
            kv += curve(ds, T, int(gd.name.split("_")[1]) * STEPS_PER_ITER, remap={0: tasks.index("pen_repose")})
    series["kushal_v3"] = kv
    fig, axes = plt.subplots(2, T, figsize=(4.0 * T, 6.6), sharex=True)
    for r, (name, k) in enumerate([("goals / episode", 1), ("episode return", 2)]):
        for t, task in enumerate(tasks):
            ax = axes[r, t]
            if ref:
                ax.plot([p[0] for p in ref], [p[k][t] for p in ref], color=GRAY, lw=1.5, ls="--",
                        label="gen 0, no reward normalization")
            if series["gen0"]:
                ax.plot([p[0] for p in series["gen0"]], [p[k][t] for p in series["gen0"]], color=GRAY, lw=2,
                        label="gen 0 (shared)")
            if kv and task == "pen_repose":
                ax.plot([p[0] for p in kv], [p[k][t] for p in kv], color="#6250d6", lw=2,
                        label="Kushal v3 (repose only, mean rule)")
            for rule, label, col in ARMS:
                pts = series[rule]
                if pts:
                    ax.plot([p[0] for p in pts], [p[k][t] for p in pts], color=col, lw=2, label=label)
            top = max([p[0] for s in series.values() for p in s] + [1.1])
            for b in np.arange(1, int(top / (STEPS_PER_ITER / 1e9)) + 1):
                ax.axvline(b * STEPS_PER_ITER / 1e9, color=GRID, lw=1, zorder=0)
            ax.grid(color=GRID, lw=0.8, axis="y")
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=9)
            if r == 0:
                ax.set_title(task, color=INK, fontsize=12, loc="left", fontweight="bold")
            if t == 0:
                ax.set_ylabel(name, color=MUTED, fontsize=10)
            if r == 1:
                ax.set_xlabel("environment steps (B)", color=MUTED, fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor="#fcfcfb")
    print(f"wrote {Path(a.out).resolve()}")
    print(f"{'arm':10s} {'steps B':>8s}  " + "  ".join(f"{t[:10]:>10s}" for t in tasks) + "   (goals | return)")
    for name, pts in series.items():
        if pts:
            s, g, rr = pts[-1]
            print(f"{name:10s} {s:8.2f}  " + "  ".join(f"{x:10.2f}" for x in g) + "   |  "
                  + " ".join(f"{x:.1f}" for x in rr))


if __name__ == "__main__":
    main()
