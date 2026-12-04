"""Fig. 2 (method pipeline), FIRST DRAFT built only from real assets of the v15 MAP-Elites run (4 Dec 2026).

Layout follows CoEvolve_Overleaf/figures/fig2_method_pipeline.png. Every element is real:
  Current population   gen 24's best 3-, 4-, 5-finger hands (population/gen_24/index.csv)
  One token per finger the worked-example parent's value-net tokens (tokens/<id>.json), 4 fingers x 61 numbers
  Fit value function   gen 24's V(d) vs actual goals/episode on its 4,096 trained designs (value_functions/fit_gen_24.csv)
  Mutate / Score / Select  one parent of the gen-24 search, its round-1 children, their logged V(d) and the cell's
                       admission threshold (mutation_traces/worked_example/worked_example.csv)
  Next population      gen 25's best 3-, 4-, 5-finger hands
  Bottom strip         the ancestry of gen 25's best 4-finger hand: archive members only, gen-0 seed -> gen 25
                       (mutation_traces/lineages/best_4_finger_gen25_*/lineage.csv)
Hand pictures: renders/<id>.png, made by render_cpu.py (blender_look 'product' look, jointkind colours: flexion blue,
abduction red; CPU). Run from the repo root:
    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/02_method/fig2_draft/render_cpu.py \
        plot_figures/02_method/fig2_draft/render_list_1.txt plot_figures/02_method/fig2_draft/renders   (and _2)
    .venv_isaacsim/bin/python plot_figures/02_method/fig2_draft/plot.py
Writes fig2_draft.png (300 dpi) and fig2_draft.pdf here."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
R = next(p for p in HERE.parents if (p / ".git").exists())
DATA = R / "plot_figures/data/v15/ours_map_elites"
REN = HERE / "renders"
sys.path.insert(0, "/share/portal/kk837/one-phase-paper/figures_drafts")
import paper_style as ps  # noqa: E402

TRAIN_BG, TRAIN_EDGE = "#E8F0F8", "#4A6FA0"
SEARCH_BG, SEARCH_EDGE = "#E6F2EC", "#4C8C6C"
ADM, REJ = "#31A354", "#9A9A9A"
G_CUR, G_NEXT = 24, 25


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def img(hid):
    """The render, cropped to its opaque pixels."""
    im = Image.open(REN / f"{hid}.png").convert("RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    if len(xs):
        pad = 6
        im = im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))
    return np.asarray(im)


def show(fig, hid, x, y, w, h, frame=None, alpha=1.0, lw=1.4):
    ax = fig.add_axes([x, y, w, h], zorder=3)
    ax.imshow(img(hid), alpha=alpha)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame is not None); s.set_color(frame or "none"); s.set_linewidth(lw)
    ax.set_facecolor("none")
    if frame is None:
        ax.axis("off")
    return ax


def box(fig, x, y, w, h, fc, ec, lw=1.0, r=0.012, z=0):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", transform=fig.transFigure,
                                      fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(fig, p, q, c="#333333", lw=1.0, ms=8, style="-|>", ls="-", cs="arc3"):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style, mutation_scale=ms, color=c,
                                       lw=lw, ls=ls, connectionstyle=cs, zorder=5))


def title(fig, x, y, t, sub=None, size=7.2):
    fig.text(x, y, t, ha="center", va="top", fontsize=size, fontweight="bold", zorder=4)
    if sub:
        fig.text(x, y - 0.062, sub, ha="center", va="top", fontsize=5.2, color=ps.COLORS["muted_ink"], zorder=4)


def best_per_finger(g):
    out = {}
    for r in rows(DATA / f"population/gen_{g:02d}/index.csv"):
        for w in r["why"].split(";"):
            if w in ("best_3_finger", "best_4_finger", "best_5_finger"):
                out[int(w[5])] = r
    return [out[k] for k in sorted(out)]


def population(fig, x, g, label):
    title(fig, x + 0.045, 0.915, label, f"gen {g} (real hands)")
    for k, r in enumerate(best_per_finger(g)):
        y = 0.705 - k * 0.17
        show(fig, r["id"], x + 0.01, y, 0.07, 0.13)
        fig.text(x + 0.045, y + 0.002, f"{r['fingers']} fingers\n{float(r['goals_per_episode']):.0f} goals/ep",
                 ha="center", va="top", fontsize=5.0, color=ps.COLORS["muted_ink"])


def main():
    ps.configure()
    fig = plt.figure(figsize=(ps.TEXT_WIDTH, 3.9))
    we = rows(DATA / "mutation_traces/worked_example/worked_example.csv")
    parent = we[0]
    kids = we[1:]

    # ------------------------------------------------------------------ the two stage boxes
    box(fig, 0.004, 0.28, 0.338, 0.705, TRAIN_BG, TRAIN_EDGE, z=-5)
    box(fig, 0.392, 0.28, 0.604, 0.705, SEARCH_BG, SEARCH_EDGE, z=-5)
    fig.text(0.173, 0.975, "Multi-Embodiment Training", ha="center", va="top", fontsize=10.5, fontweight="bold", color=TRAIN_EDGE)
    fig.text(0.694, 0.975, "Design Search", ha="center", va="top", fontsize=10.5, fontweight="bold", color=SEARCH_EDGE)

    # ------------------------------------------------------------------ current population (gen 24)
    population(fig, 0.010, G_CUR, "Current design\npopulation")

    # ------------------------------------------------------------------ one token per finger (the parent's real tokens)
    arrow(fig, (0.103, 0.55), (0.118, 0.55))
    title(fig, 0.177, 0.915, "One token\nper finger", "the parent's real value-net tokens")
    tok = json.loads((DATA / f"tokens/{parent['id']}.json").read_text())
    M = np.array([f["value_net_token"] for f in tok["finger_tokens"]])
    ax = fig.add_axes([0.135, 0.50, 0.098, 0.22], zorder=3)
    ax.imshow(M, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto", interpolation="nearest")
    for s in range(1, 6):
        ax.axvline(12 * s - 0.5, color="white", lw=0.8)
    ax.set_yticks(range(len(M)), [f"F{i + 1}" for i in range(len(M))], fontsize=5.5)
    ax.set_xticks([5.5, 17.5, 29.5, 41.5, 53.5, 60], ["j1", "j2", "j3", "j4", "j5", "n"], fontsize=5.5)
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.177, 0.465, f"{len(M)} fingers x {M.shape[1]} numbers\nper joint: point, axis, link,\nlimits, present (12)",
             ha="center", va="top", fontsize=5.6, color=ps.COLORS["muted_ink"])
    fig.text(0.177, 0.355, "policy: same geometry\n+ joint state (75 / finger)", ha="center", va="top", fontsize=5.6,
             color=ps.COLORS["muted_ink"])

    # ------------------------------------------------------------------ transformer policy
    arrow(fig, (0.238, 0.62), (0.252, 0.62))
    title(fig, 0.296, 0.915, "Transformer\npolicy")
    box(fig, 0.255, 0.45, 0.082, 0.30, "white", TRAIN_EDGE, lw=0.9, r=0.008, z=-4)
    ax = fig.add_axes([0.262, 0.56, 0.068, 0.16], zorder=3); ax.axis("off")
    xs = [0, 1, 2]; ys = [0, 1, 2]
    for i in xs[:-1]:
        for a in ys:
            for b in ys:
                ax.plot([i, i + 1], [a, b], color=TRAIN_EDGE, lw=0.5)
    for i in xs:
        ax.scatter([i] * 3, ys, s=28, fc="white", ec=TRAIN_EDGE, lw=0.8, zorder=3)
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.4, 2.4)
    fig.text(0.296, 0.52, "shared across\n4,096 hands", ha="center", va="top", fontsize=5.8)
    fig.text(0.296, 0.44, "d 128, 2 layers,\n4 heads", ha="center", va="top", fontsize=5.0, color=ps.COLORS["muted_ink"])

    # ------------------------------------------------------------------ updated policy -> search
    arrow(fig, (0.343, 0.60), (0.391, 0.60), c=TRAIN_EDGE, lw=1.6, ms=10)
    fig.text(0.367, 0.615, "updated\npolicy +\nlabels", ha="center", va="bottom", fontsize=5.8, color=TRAIN_EDGE)

    # ------------------------------------------------------------------ fit value function (gen 24)
    title(fig, 0.452, 0.915, "Fit value\nfunction", f"gen {G_CUR}: 4,096 trained designs")
    fit = rows(DATA / f"value_functions/fit_gen_{G_CUR:02d}.csv")
    y = np.array([float(r["goals_per_episode"]) for r in fit]); p = np.array([float(r["pred_value"]) for r in fit])
    summ = {int(r["generation"]): r for r in rows(DATA / "value_functions/fit_summary.csv")}[G_CUR]
    ax = fig.add_axes([0.425, 0.47, 0.08, 0.24], zorder=3)
    ax.scatter(y, p, s=1.2, c=SEARCH_EDGE, alpha=0.25, lw=0, rasterized=True)
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax.plot(lim, lim, color="#555555", lw=0.6, ls="--")
    ax.set_xlabel("actual goals/ep", fontsize=5.8, labelpad=1); ax.set_ylabel("V(d)", fontsize=5.8, labelpad=1)
    ax.tick_params(labelsize=5, length=2, pad=1)
    ps.style_axis(ax)
    ax.text(0.03, 0.97, f"Spearman {float(summ['in_sample_spearman']):.2f}", transform=ax.transAxes, fontsize=5.3,
            va="top")
    fig.text(0.452, 0.355, "per-finger transformer\non the same tokens", ha="center", va="top", fontsize=5.6,
             color=ps.COLORS["muted_ink"])
    arrow(fig, (0.508, 0.60), (0.522, 0.60))

    # ------------------------------------------------------------------ mutate: parent -> 4 children
    show_ops = ["add_finger", "skew", "remove_finger", "base_type"]
    picked = [next(k for k in kids if k["operator"] == o) for o in show_ops]
    title(fig, 0.598, 0.915, "Mutate\n", "one parent, 4 of its 10 children")
    show(fig, parent["id"], 0.523, 0.51, 0.068, 0.15)
    fig.text(0.557, 0.505, f"parent\n{parent['fingers']} fingers\n{float(parent['goals_this_gen']):.1f} goals/ep",
             ha="center", va="top", fontsize=5.4)
    cy = [0.72, 0.595, 0.47, 0.345]
    for k, (kd, yy) in enumerate(zip(picked, cy)):
        show(fig, kd["id"], 0.612, yy, 0.05, 0.105)
        arrow(fig, (0.588, 0.585), (0.613, yy + 0.05), c="#777777", lw=0.6, ms=5)
        fig.text(0.664, yy + 0.05, kd["operator"].replace("_", " "), ha="left", va="center", fontsize=5.3,
                 fontweight="bold")

    # ------------------------------------------------------------------ score: V(d) of every child vs its cell's threshold
    title(fig, 0.778, 0.915, "Score with\nV(d)", "all 10 children, round 1")
    ks = sorted(kids, key=lambda k: float(k["pred_value"]))
    ax = fig.add_axes([0.728, 0.45, 0.108, 0.28], zorder=3)
    v = [float(k["pred_value"]) for k in ks]; t = [float(k["cell_threshold_round1"]) for k in ks]
    col = [ADM if k["admitted_round1"] == "1" else REJ for k in ks]
    ax.barh(range(len(ks)), v, color=col, height=0.7)
    ax.scatter(t, range(len(ks)), marker="|", s=40, color="black", lw=1.0, zorder=3)
    ax.set_yticks([])
    for j, (k, vv) in enumerate(zip(ks, v)):
        inside = vv > 8
        ax.text(0.6 if inside else vv + 0.6, j, k["operator"].replace("_", " "), va="center", ha="left", fontsize=4.8,
                color="white" if inside else ps.COLORS["ink"], zorder=4)
    ax.set_xlim(0, max(v + t) * 1.05)
    ax.tick_params(labelsize=5, length=2, pad=1)
    ax.set_xlabel("V(d)", fontsize=5.8, labelpad=1)
    ps.style_axis(ax)
    fig.text(0.782, 0.395, "| = 10th best V(d) in its\ncell = the admission bar", ha="center", va="top", fontsize=5.3,
             color=ps.COLORS["muted_ink"])

    # ------------------------------------------------------------------ select: admitted vs rejected
    title(fig, 0.88, 0.915, "Select\n", "top 10 per cell")
    for kd, yy in zip(picked, cy):
        ok = kd["admitted_round1"] == "1"
        show(fig, kd["id"], 0.856, yy, 0.048, 0.105, frame=ADM if ok else REJ, alpha=1.0 if ok else 0.35,
             lw=1.4 if ok else 0.8)
        fig.text(0.88, yy - 0.003, f"V={float(kd['pred_value']):.1f} " + ("admitted" if ok else "rejected"),
                 ha="center", va="top", fontsize=5.0, color=ADM if ok else "#666666", fontweight="bold" if ok else None)
    arrow(fig, (0.712, 0.6), (0.724, 0.6)); arrow(fig, (0.84, 0.6), (0.853, 0.6))

    # ------------------------------------------------------------------ next population (gen 25)
    arrow(fig, (0.908, 0.6), (0.918, 0.6))
    population(fig, 0.912, G_NEXT, "Next design\npopulation")

    # ------------------------------------------------------------------ K = 5 rounds loop and Repeat
    arrow(fig, (0.88, 0.297), (0.598, 0.297), c=SEARCH_EDGE, lw=1.2, ms=8, cs="arc3,rad=0")
    fig.text(0.74, 0.3, "K = 5 rounds (children become parents)", ha="center", va="bottom", fontsize=6.5,
             fontweight="bold", color=SEARCH_EDGE)

    arrow(fig, (0.955, 0.268), (0.045, 0.268), c="#333333", lw=1.2, ms=8, cs="arc3,rad=0")
    fig.text(0.367, 0.262, "Repeat every generation (next population -> current population)", ha="center", va="top",
             fontsize=6.3, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)

    # ------------------------------------------------------------------ bottom strip: one lineage, seed -> gen 25
    lin = next((DATA / "mutation_traces/lineages").glob("best_4_finger_gen*"))
    allsteps = rows(lin / "lineage.csv")
    steps, nedit = [], []
    last = 0
    for k, r in enumerate(allsteps):
        if r["in_archive"] == "1":
            steps.append(r); nedit.append(k - last); last = k
    fig.text(0.004, 0.228, f"Design progression: ancestry of gen {G_NEXT}'s best 4-finger hand "
             f"({len(rows(lin / 'lineage.csv')) - 1} mutations; archive members shown, label = goals/ep when trained)",
             ha="left", va="top", fontsize=6.8, fontweight="bold")
    n = len(steps); w = 0.98 / n
    for k, s in enumerate(steps):
        x = 0.01 + k * w
        show(fig, s["id"], x + 0.12 * w, 0.052, 0.76 * w, 0.15)
        gl = s["goals_per_episode_by_gen"].split(";")[0] if s["goals_per_episode_by_gen"] else ""
        gtxt = f"{float(gl.split(':')[1]):.1f}" if gl else "-"
        op = "seed" if k == 0 else f"+{nedit[k]} edit{'s' if nedit[k] > 1 else ''}"
        fig.text(x + w / 2, 0.05, f"gen {s['born_generation']} ({op})\n{s['fingers']} fingers, {gtxt} goals/ep",
                 ha="center", va="top", fontsize=5.2)
        if k:
            arrow(fig, (x - 0.06 * w, 0.125), (x + 0.1 * w, 0.125), c="#777777", lw=0.6, ms=5)

    for ext, dpi in (("png", 300), ("pdf", 300)):
        fig.savefig(HERE / f"fig2_draft.{ext}", dpi=dpi, facecolor="white")
        print(HERE / f"fig2_draft.{ext}")


if __name__ == "__main__":
    main()
