"""MT-ME vs MOME vs lexicase vs the mean-ME control, per task, over iterations.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/plot_arms.py [--out experiments/07nov_me_grids/plots/arms.png]

Rows: (0) the trained sample's mean episode return per task (the selection signal); (1) the trained sample's mean goals per episode per task (training logs, last 25% of each iteration: what the
loop selects on); (2) the mean of its 10 best hands per task; (3) the iteration's policy on the 375 held-out hands
(eval_arms.sh), each task alone; (4) the best trained hand's mean goals per episode (training logs, last 25% of
the iteration, hands with at least MIN_EP episodes of the task); (5, 6) the policy on SHARPA, a production hand outside the grammar, corrected to the grammar's conventions
(make_sharpa_canon.py: vendor joint ranges restored, abduction signs flipped; 6 also clips limits to the grammar's
kind ranges), eval_sharpa.sh with MANIFEST=debug_outputs/me_grids/sharpa_canon/manifest.json, 512 envs each. Gen 0 is shared by every arm. Prints the table behind the plot.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CAMP = Path("debug_outputs/me_grids/campaign_ptn")
EVAL = Path("debug_outputs/me_grids/eval")
SHARPA = Path("debug_outputs/me_grids/eval_sharpa_canon")    # the corrected SHARPA (make_sharpa_canon.py), 24 Nov
RATE_CACHE = Path("debug_outputs/me_grids/best_goals.json")
MIN_EP, FRACTION = 5, 0.25


def best_rate(train_run: str, T: int) -> list:
    """Per task: the highest mean goals per episode among the trained hands (each hand's episodes of that task in the
    last FRACTION of the iteration's dumps), hands with >= MIN_EP episodes."""
    d = next(Path(train_run).rglob("design_stats"))
    dumps = sorted(d.glob("step_*.npz"))
    use = dumps[-max(1, int(np.ceil(FRACTION * len(dumps)))):]
    cols = {k: np.concatenate([np.load(f)[k] for f in use]) for k in ("hand", "task", "goals")}
    H = int(cols["hand"].max()) + 1
    g, n = np.zeros((H, T)), np.zeros((H, T))
    idx = (cols["hand"].astype(int), cols["task"].astype(int))
    np.add.at(g, idx, cols["goals"]); np.add.at(n, idx, 1)
    rate = np.where(n >= MIN_EP, g / np.maximum(n, 1), np.nan)
    return [float(np.nanmax(rate[:, k])) if np.isfinite(rate[:, k]).any() else None for k in range(T)]
ARMS = [("mtme", "MT-ME (per-task elites)", "#2a78d6"), ("mome", "MOME (Pareto front)", "#eb6834"),
        ("lexicase", "Lexicase (no cells)", "#1baf7a"), ("mean", "ME on the task mean (control)", "#eda100"),
        ("mome_cap", "MOME, 1 replacement/cell/round", "#7a3fc4"), ("mome_cap_lp", "MOME capped, learning progress", "#c2338a")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def heldout(rule, g, task, root=EVAL, hand=None):
    """Mean goals per episode over the eval's hands (hand: only that one, e.g. a SHARPA variant)."""
    f = root / f"{rule}_g{g}" / f"{task}.json"
    if not f.exists():
        return None
    H = json.loads(f.read_text())["hands"]
    if hand is not None:
        return float(H[hand]["goals_per_episode"]) if hand in H else None
    return float(np.mean([h["goals_per_episode"] for h in H.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/07nov_me_grids/plots/arms.png")
    a = ap.parse_args()
    tasks = json.loads((CAMP / "gen0/tasks.json").read_text())
    rows = ["trained sample: mean return", "trained sample: mean goals/ep", "trained sample: top-10 goals/ep",
            "held-out hands: mean goals/ep", "best trained hand: goals/ep", "SHARPA, corrected: goals/ep",
            "SHARPA, corrected + clipped: goals/ep"]
    fig, axes = plt.subplots(7, len(tasks), figsize=(4.0 * len(tasks), 21.0), sharex=True)
    table = {}
    cache = json.loads(RATE_CACHE.read_text()) if RATE_CACHE.exists() else {}
    for rule, label, col in ARMS:
        S = CAMP / rule / "state.json"
        if not S.exists():
            continue
        hist = json.loads(S.read_text())["history"]
        gens = [h["generation"] for h in hist]
        ret = np.array([h["return_mean"] for h in hist])
        mean = np.array([h["labels_mean"] for h in hist])
        top = np.array([h["labels_top10"] for h in hist])
        runs = json.loads(S.read_text())["train_runs"]
        for g in gens:
            key = f"{rule}_g{g}"
            if key not in cache and str(g) in runs:
                cache[key] = best_rate(runs[str(g)], len(tasks))
                RATE_CACHE.write_text(json.dumps(cache, indent=1))
        rate = [(g, cache.get(f"{rule}_g{g}")) for g in gens]
        for t, task in enumerate(tasks):
            ho = [(g, heldout("gen0" if g == 0 else rule, g, task)) for g in gens]
            ho = [(g, v) for g, v in ho if v is not None]
            sh = [(g, heldout("gen0" if g == 0 else rule, g, task, SHARPA, "sharpa_left_uniform_handonly_canon")) for g in gens]
            sh = [(g, v) for g, v in sh if v is not None]
            sc = [(g, heldout("gen0" if g == 0 else rule, g, task, SHARPA, "sharpa_left_uniform_handonly_canonclip")) for g in gens]
            sc = [(g, v) for g, v in sc if v is not None]
            for r, (x, y) in enumerate([(gens, ret[:, t]), (gens, mean[:, t]), (gens, top[:, t]),
                                        ([g for g, _ in ho], [v for _, v in ho]),
                                        ([g for g, v in rate if v and v[t] is not None],
                                         [v[t] for g, v in rate if v and v[t] is not None]),
                                        ([g for g, _ in sh], [v for _, v in sh]),
                                        ([g for g, _ in sc], [v for _, v in sc])]):
                ax = axes[r, t]
                if len(x):
                    ax.plot(x, y, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
            table[(rule, task)] = (mean[-1, t] if len(mean) else None, top[-1, t] if len(top) else None,
                                   ho[-1] if ho else None, gens[-1] if gens else None, sh[-1] if sh else None,
                                   rate[-1][1][t] if rate and rate[-1][1] else None)
    for r in range(7):
        for t, task in enumerate(tasks):
            ax = axes[r, t]
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=9)
            if r == 0:
                ax.set_title(task, color=INK, fontsize=12, loc="left", fontweight="bold")
            if t == 0:
                ax.set_ylabel(rows[r], color=MUTED, fontsize=10)
            if r == 6:
                ax.set_xlabel("iteration (1B steps each)", color=MUTED, fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor="#fcfcfb")
    print(f"wrote {a.out}")
    print(f"{'arm':10s} {'task':14s} {'gen':>3s} {'mean':>7s} {'top10':>7s} {'held-out (gen)':>16s} {'SHARPA (gen)':>16s} {'best g/ep':>9s}")
    for (rule, task), (m, tp, ho, g, sh, br) in table.items():
        hs = f"{ho[1]:.3f} (g{ho[0]})" if ho else "-"
        ss = f"{sh[1]:.3f} (g{sh[0]})" if sh else "-"
        print(f"{rule:10s} {task:14s} {g if g is not None else '-':>3} {m if m is not None else float('nan'):7.3f} "
              f"{tp if tp is not None else float('nan'):7.3f} {hs:>16s} {ss:>16s} {br if br is not None else float('nan'):9.2f}")


if __name__ == "__main__":
    main()
