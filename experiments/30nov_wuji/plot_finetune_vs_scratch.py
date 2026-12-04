"""Single-hand training curve (1 Dec 2026): goals/episode vs environment steps, fine-tuning the co-evolved policy (v14 gen
10, fresh critic) vs training from scratch, averaged over the hands where both arms have finished (wandb projects
wuji_single_30nov / vendor_single_30nov). Styled with the user's paper style (one-phase-paper/figures_drafts/
paper_style.py): Times serif, no grid, hidden top/right spines, frameless legend below, hero blue (ours) vs orange foil.
Each averaged hand appears as a small render (first frame of its v14 gen-14 video) in the bottom-right corner.

    .venv_isaacsim/bin/python experiments/30nov_wuji/plot_finetune_vs_scratch.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402

NAME = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "dex3": "Dex3", "tesollo": "Tesollo",
        "shadow": "Shadow", "sharpa": "SHARPA"}
VID = {"wuji": "wuji2_left_uniform_handonly_canoncmount", "allegro": "allegro_left_uniform_handonly_canoncmount",
       "leap": "leap_left_uniform_handonly_canoncmount_abd30", "xhand": "xhand_left_uniform_handonly_canoncmount",
       "dex3": "dex3_left_uniform_handonly_canoncmount", "tesollo": "tesollo_left_uniform_handonly_canoncmount",
       "shadow": "shadow_left_uniform_handonly_canonmount", "sharpa": "sharpa_left_uniform_handonly_canonmount"}


MIN_B = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0     # average hands whose both arms passed this (B steps)
OUT = sys.argv[2] if len(sys.argv) > 2 else "finetune_vs_scratch_mean"
XMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0     # >0: average over the hands available at each step, to XMAX


def runs():
    """hand_mode -> (steps in B, goals/ep), each run JOINED with its continuations (<hand>_<mode>_cont, resumed from its
    last checkpoint; the epoch counter carries on, so global_step continues). Later segments win where they overlap."""
    api = wandb.Api(timeout=90); seg = {}
    for proj in ("wuji_single_30nov", "vendor_single_30nov"):
        for r in api.runs(f"{api.default_entity}/{proj}"):
            n = r.name.rsplit("_2026", 1)[0].replace("_cont", "")
            h = r.history(keys=["episode_final/successes", "global_step"], samples=4000, pandas=True).dropna()
            if len(h) < 5:
                continue
            seg.setdefault(n, []).append((h["global_step"].to_numpy() / 1e9, h["episode_final/successes"].to_numpy()))
    out = {}
    for n, parts in seg.items():
        parts.sort(key=lambda p: p[0][0])
        xs, ys = [], []
        for k, (x, y) in enumerate(parts):
            if k:                                                  # a resumed segment: every env restarts, so its first
                w = x >= x[0] + 0.05                               # finished episodes are the short early-terminated ones
                x, y = x[w], y[w]                                  # (a logging artefact); skip its first 0.05 B steps
            if xs:
                keep = np.concatenate(xs) < x[0]                     # drop the earlier segment past this one's start
                X, Y = np.concatenate(xs)[keep], np.concatenate(ys)[keep]; xs, ys = [X], [Y]
            xs.append(x); ys.append(y)
        X, Y = np.concatenate(xs), np.concatenate(ys); o = np.argsort(X)
        out[n] = (X[o], Y[o])
    return out


def icon(hand: str) -> np.ndarray:
    v = sorted((REPO / f"debug_outputs/coevolve/v14/videos/gen14/{VID[hand]}/colour").glob("ep01_*.mp4"))[0]
    cap = cv2.VideoCapture(str(v)); ok, f = cap.read(); cap.release()
    f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); h, w = f.shape[:2]; s = int(min(h, w) * 0.72)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return f[y0:y0 + s, x0:x0 + s]


def main():
    R = runs()
    hands = sorted({n.split("_")[0] for n in R})
    done = [h for h in hands if all(f"{h}_{m}" in R for m in ("finetune", "scratch"))
            and min(R[f"{h}_finetune"][0][-1], R[f"{h}_scratch"][0][-1]) > MIN_B]
    if XMAX:   # 2 Dec (the user): out to XMAX B steps, averaging at each step over the hands whose BOTH arms reach it
        grid = np.linspace(0, XMAX, 500)
        end = {h: min(R[f"{h}_finetune"][0][-1], R[f"{h}_scratch"][0][-1]) for h in done}
        cover = np.array([[g <= end[h] for g in grid] for h in done])                    # hands x grid
        nh = cover.sum(0)
        grid, cover, nh = grid[nh > 0], cover[:, nh > 0], nh[nh > 0]
        mean = {m: np.nansum([np.where(cover[i], np.interp(grid, *R[f"{h}_{m}"]), 0.0) for i, h in enumerate(done)], axis=0) / nh
                for m in ("finetune", "scratch")}
        drops = []
        for k in range(1, len(grid)):
            if nh[k] != nh[k - 1]:
                if drops and grid[k] - drops[-1][0] < 0.05:      # hands dropping out together: one marker
                    drops[-1] = (drops[-1][0], int(nh[k]))
                else:
                    drops.append((float(grid[k]), int(nh[k])))
        print("hands averaged:", int(nh[0]), "then", drops)
    else:
        grid = np.linspace(0, min(R[f"{h}_{m}"][0][-1] for h in done for m in ("finetune", "scratch")), 400)
        mean = {m: np.mean([np.interp(grid, *R[f"{h}_{m}"]) for h in done], axis=0) for m in ("finetune", "scratch")}
        drops = []
    for h in hands:
        print(f"  {h}: " + ", ".join(f"{m} {R[f'{h}_{m}'][0][-1]:.2f}B -> {R[f'{h}_{m}'][1][-1]:.1f}" for m in ("finetune", "scratch") if f"{h}_{m}" in R))
    print("averaged hands:", done, "| final:", {m: round(float(v[-1]), 2) for m, v in mean.items()})

    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 3.25 if XMAX else 2.35))
    ps.style_axis(ax)
    l1, = ax.plot(grid, mean["finetune"], color=ps.COLORS["hero"], lw=1.8)
    l2, = ax.plot(grid, mean["scratch"], color=ps.COLORS["foil"], lw=1.8)
    ax.axhline(50, color=ps.COLORS["neutral"], lw=0.7, ls=":")
    ax.text(0.015, 51.2, "episode cap", color=ps.COLORS["muted_ink"], fontsize=6.5, va="bottom")
    ax.set_xlim(0, grid[-1]); ax.set_ylim(-2, 56)
    for x, k in drops:                                   # where hands drop out of the average
        ax.axvline(x, color=ps.COLORS["neutral"], lw=0.5, ls="--")
        ax.text(x + 0.015, 54.5, f"{k} hands from here", fontsize=5.5, color=ps.COLORS["muted_ink"], va="top")
    ax.set_xlabel("Environment steps on the target hand (B)")
    ax.set_ylabel("Goals per episode")
    # the averaged hands, bottom-right
    # the averaged hands as small renders, in rows of 4 in the empty band between the curves (bottom right)
    n = len(done); per = 4; w, gap, x_right, y_bot = (0.072, 0.02, 0.985, 0.33) if XMAX else (0.105, 0.012, 0.985, 0.215)
    if XMAX:          # 2 Dec (the user): the hands in ONE row on top of the plot
        per = n; w = min(0.11, 0.98 / n - 0.012); gap = (1.0 - n * w) / max(1, n - 1); x_right = 1.0; y_bot = 1.1
    hgt = w * (ps.COLUMN_WIDTH / 2.35); row_h = hgt + 0.065
    rows = (n + per - 1) // per
    for k, h in enumerate(done):
        r, c = divmod(k, per); m = min(per, n - r * per)
        x0 = x_right - (m - c) * w - (m - c - 1) * gap
        y0 = y_bot + (rows - 1 - r) * row_h
        ia = ax.inset_axes([x0, y0, w, hgt])
        ia.imshow(icon(h)); ia.set_xticks([]); ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_color(ps.COLORS["neutral"]); sp.set_linewidth(0.5)
        ia.text(0.5, -0.1, NAME[h], transform=ia.transAxes, ha="center", va="top", fontsize=5 if XMAX else 5.5, color=ps.COLORS["muted_ink"])
    if XMAX:
        ax.text(0.015, 0.81, "mean over the hands with data at each step", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.5, color=ps.COLORS["muted_ink"])
    else:
        ax.text(x_right, y_bot + (rows - 1) * row_h + hgt + 0.02, f"mean over {n} hands", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color=ps.COLORS["muted_ink"])
    ps.bottom_legend(fig, [l1, l2], ["Fine-tune co-evolved policy (Ours)", "From scratch"], y=-0.02, ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.84 if XMAX else 1))
    out = REPO / "debug_outputs/coevolve/reports" / OUT
    ps.save_figure(fig, out, formats=("png",))


if __name__ == "__main__":
    main()
