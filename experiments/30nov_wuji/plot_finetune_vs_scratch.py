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


def runs():
    api = wandb.Api(timeout=90); out = {}
    for proj in ("wuji_single_30nov", "vendor_single_30nov"):
        for r in api.runs(f"{api.default_entity}/{proj}"):
            n = r.name.rsplit("_2026", 1)[0]
            if n.startswith("wuji_scratch_cont"):
                continue
            h = r.history(keys=["episode_final/successes", "global_step"], samples=3000, pandas=True).dropna()
            if len(h) < 5:
                continue
            x = h["global_step"].to_numpy() / 1e9
            if n in out and out[n][0][-1] > x[-1]:
                continue                                                   # keep the longest (resubmitted) run
            out[n] = (x, h["episode_final/successes"].to_numpy())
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
            and min(R[f"{h}_finetune"][0][-1], R[f"{h}_scratch"][0][-1]) > 1.0]
    grid = np.linspace(0, min(R[f"{h}_{m}"][0][-1] for h in done for m in ("finetune", "scratch")), 400)
    mean = {m: np.mean([np.interp(grid, *R[f"{h}_{m}"]) for h in done], axis=0) for m in ("finetune", "scratch")}
    print("averaged hands:", done, "| final:", {m: round(float(v[-1]), 2) for m, v in mean.items()})

    ps.configure(scale=1.0)
    fig, ax = plt.subplots(figsize=(ps.COLUMN_WIDTH, 2.35))
    ps.style_axis(ax)
    l1, = ax.plot(grid, mean["finetune"], color=ps.COLORS["hero"], lw=1.8)
    l2, = ax.plot(grid, mean["scratch"], color=ps.COLORS["foil"], lw=1.8)
    ax.axhline(50, color=ps.COLORS["neutral"], lw=0.7, ls=":")
    ax.text(0.015, 51.2, "episode cap", color=ps.COLORS["muted_ink"], fontsize=6.5, va="bottom")
    ax.set_xlim(0, grid[-1]); ax.set_ylim(-2, 55)
    ax.set_xlabel("Environment steps on the target hand (B)")
    ax.set_ylabel("Goals per episode")
    # the averaged hands, bottom-right
    n = len(done); w, gap, x_right, y_bot = 0.115, 0.012, 0.985, 0.17
    for k, h in enumerate(done):
        x0 = x_right - (n - k) * w - (n - k - 1) * gap
        ia = ax.inset_axes([x0, y_bot, w, w * 2.35 / 2.35 * (ps.COLUMN_WIDTH / 2.35)])
        ia.imshow(icon(h)); ia.set_xticks([]); ia.set_yticks([])
        for s in ia.spines.values():
            s.set_color(ps.COLORS["neutral"]); s.set_linewidth(0.5)
        ia.text(0.5, -0.12, NAME[h], transform=ia.transAxes, ha="center", va="top", fontsize=6, color=ps.COLORS["muted_ink"])
    ax.text(x_right, y_bot + w * (ps.COLUMN_WIDTH / 2.35) + 0.03, f"mean over {n} hands", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color=ps.COLORS["muted_ink"])
    ps.bottom_legend(fig, [l1, l2], ["Fine-tune co-evolved policy (Ours)", "From scratch"], y=-0.02, ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = REPO / "debug_outputs/coevolve/reports/finetune_vs_scratch_mean"
    ps.save_figure(fig, out, formats=("png",))


if __name__ == "__main__":
    main()
