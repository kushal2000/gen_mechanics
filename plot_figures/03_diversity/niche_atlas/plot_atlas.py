"""Niche atlas of v15 MAP-Elites (4 Dec 2026): the best design of every one of the 1,512 niche cells, laid out on the
niche axes. Small multiples: one per (size, digit identity) on each base-type page; inside each, rows = finger count
(2-6), columns = spread (narrow row / human-like / wide fan / wrap-around) x prehension (curl / balanced / steer).
Every hand drawn from its URDF collision geometry at rest, palm face-on, ONE scale on every page, with its goals/ep
(most recent label) under it. Infeasible cells: grey hatch; never-competent (< 1 goal/ep): grey hand, red number;
commercial hands' cells: orange frame + name.
Reads plot_figures/data/v15/ours_map_elites/niches/niches_gen<G>.csv (make_niches.py); G = newest there by default.
    .venv_isaacsim/bin/python plot_figures/03_diversity/niche_atlas/plot_atlas.py [--gen G] [--workers 8]
Outputs (here): atlas_<base>_gen<G>.{png,pdf}, atlas_all_gen<G>.{png,pdf} (poster), atlas_heatmap_gen<G>.{png,pdf}."""
from __future__ import annotations

import argparse, csv, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fig3_draft"))
import hand_geom as HG  # noqa: E402
R = HG.R; DATA = R / "plot_figures/data/v15/ours_map_elites/niches"
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import paper_style as ps  # noqa: E402

FING = [2, 3, 4, 5, 6]
SPREAD = [("s60", "narrow\nrow"), ("s120", "human-like\nspread"), ("s240", "wide\nfan"), ("s360", "wrap-\naround")]
PREH = [("curl", "curl"), ("balanced", "bal."), ("steer", "steer")]
IDENT = [("uniform", "identical digits"), ("modular", "modular digits"), ("mosaic", "mosaic digits")]
SIZE = [("tiny", "tiny (<120 mm)"), ("mid", "mid (120-175 mm)"), ("large", "large (>175 mm)")]
BASE = [("kn1dof", "1-DOF bases"), ("knFA", "co-located knuckles, flexion then abduction (FA)"),
        ("knAF", "co-located knuckles, abduction then flexion (AF)")]
VENDOR = {"wuji2": "Wuji", "leap": "LEAP", "allegro": "Allegro", "dex3": "Dex3", "tesollo": "Tesollo", "xhand": "XHand",
          "shadow": "Shadow", "sharpa": "SHARPA"}
NONCELL = {"status": "infeasible"}   # 2-finger "modular" is not a cell at all (one digit type = uniform)
GOAL_RAMP = [(1, "#BDBDBD"), (10, ps.COLORS["hero_light"]), (30, "#3182BD"), (1e9, "#08519C")]   # < 1, 1-10, 10-30, >= 30


def colour_of(g):
    return next(c for t, c in GOAL_RAMP if g < t)


def tris_of(item):
    i, spec = item
    try:
        return i, HG.hand_triangles(spec, caps=6)
    except Exception as ex:  # noqa: BLE001
        return i, repr(ex)


def load(G):
    rows = list(csv.DictReader(open(DATA / f"niches_gen{G}.csv")))
    return {r["cell"]: r for r in rows}


def draw_page(cells, T, S, pages, out, poster=False):
    """pages: list of base indices stacked vertically into one figure."""
    ps.configure(scale=1.0)
    P = 1.0                    # cell pitch (data units: one cell = S mm hand box)
    H = 1.32                   # cell height incl. the label
    GX, GY = 1.1, 1.5          # gaps between small multiples
    PW, PH = 12 * P, 5 * H
    pageH = 3 * (PH + GY) + 2.0
    W = 3 * PW + 2 * GX + 1.0
    Ht = pageH * len(pages)
    fig = plt.figure(figsize=(W * 0.42, Ht * 0.42))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1.0, W - 1.0); ax.set_ylim(-Ht, 0.2); ax.axis("off")
    polys, fcs = [], []
    for k, b in enumerate(pages):
        y0 = -k * pageH
        ax.text(-0.9, y0 - 0.15, f"Base type: {BASE[b][1]}", fontsize=11, weight="bold", va="top")
        for zi in range(3):
            for ii in range(3):
                px = ii * (PW + GX); py = y0 - 2.0 - zi * (PH + GY)
                ax.text(px + PW / 2, py + 0.55, f"{IDENT[ii][1]}  |  size {SIZE[zi][1]}", ha="center", va="bottom", fontsize=7.5, weight="bold")
                for si, (_, sl) in enumerate(SPREAD):
                    ax.text(px + (si * 3 + 1.5) * P, py + 0.33, sl.replace("-\n", "-").replace("\n", " "), ha="center", va="bottom", fontsize=5.5)
                    for pi, (_, pl) in enumerate(PREH):
                        ax.text(px + (si * 3 + pi + 0.5) * P, py + 0.05, pl, ha="center", va="bottom", fontsize=4.5, color=ps.COLORS["muted_ink"])
                    if si:
                        ax.plot([px + si * 3 * P] * 2, [py, py - PH], lw=0.4, color=ps.COLORS["neutral"])
                for fi, f in enumerate(FING):
                    if ii == 0:
                        ax.text(px - 0.12, py - (fi + 0.5) * H, f"{f} fingers", ha="right", va="center", fontsize=6)
                    for si, (s, _) in enumerate(SPREAD):
                        for pi, (p, _) in enumerate(PREH):
                            c = f"f{f}_{IDENT[ii][0]}_{s}_{p}_{SIZE[zi][0]}_{BASE[b][0]}"
                            r = cells.get(c, NONCELL); cx = px + (si * 3 + pi + 0.5) * P; cy = py - fi * H - 0.5 * P
                            if r["status"] == "infeasible":
                                ax.add_patch(Rectangle((cx - 0.47, py - (fi + 1) * H + 0.03), 0.94, H - 0.06, facecolor="#F2F2F2",
                                                       edgecolor="#D0D0D0", hatch="////", lw=0.3))
                                continue
                            if not r["best_id"]:
                                ax.text(cx, cy, "empty", ha="center", va="center", fontsize=4, color="#B2182B")
                                continue
                            g = float(r["best_goals_per_episode"]); t = T.get(r["best_id"])
                            if isinstance(t, np.ndarray):
                                pp, fc = HG.shaded_polys(t / S, colour_of(g), offset=(cx, cy))
                                polys.append(pp); fcs.append(fc)
                            ax.text(cx, py - (fi + 1) * H + 0.06, f"{g:.1f}" if g < 10 else f"{g:.0f}", ha="center", va="bottom",
                                    fontsize=4.6, color="#B2182B" if g < 1 else ps.COLORS["ink"])
                            if r["commercial_hands_here"]:
                                ax.add_patch(Rectangle((cx - 0.48, py - (fi + 1) * H + 0.02), 0.96, H - 0.04, fill=False,
                                                       edgecolor=ps.COLORS["foil"], lw=0.8))
                                ax.text(cx, py - fi * H - 0.02, "+".join(VENDOR[v] for v in r["commercial_hands_here"].split("+")),
                                        ha="center", va="top", fontsize=3.6, color=ps.COLORS["foil"])
    if polys:
        ax.add_collection(PolyCollection(np.concatenate(polys), facecolors=np.concatenate(fcs), edgecolors="none", antialiased=False))
    fig.text(0.5, 0.003, "Best archive design per niche (v15 MAP-Elites), palm face-on at rest, one scale for every hand; number = its "
             "goals / episode (most recent label, cap 50). Hand shade: grey < 1, light blue 1-10, blue 10-30, dark blue >= 30. "
             "Hatched = infeasible cell; red number = never competent (< 1); orange frame = a commercial hand's cell.",
             ha="center", va="bottom", fontsize=6, color=ps.COLORS["muted_ink"], wrap=True)
    HG.save(fig, out)                  # PNG (300 dpi) + PDF, every figure
    plt.close(fig)


def heatmap(cells, out):
    """Same layout as the atlas in one axes, square cells coloured by the best design's goals/ep (one-hue ramp), number
    printed. Rows: base type x size x fingers; columns: digit identity x spread x prehension."""
    ps.configure(scale=1.0)
    cmap = plt.get_cmap("Blues"); norm = matplotlib.colors.Normalize(0, 50)
    GXc, GYr = 1.0, 1.4                       # gaps between identity blocks / (base, size) blocks
    fig, ax = plt.subplots(figsize=(ps.TEXT_WIDTH, 9.6))
    for b in range(3):
        for zi in range(3):
            y0 = (b * 3 + zi) * (5 + GYr) + (b * 1.2)
            ax.text(-2.6, y0 + 2.5, f"{BASE[b][0]}\n{SIZE[zi][0]}", ha="right", va="center", fontsize=6, weight="bold")
            for ii in range(3):
                x0 = ii * (12 + GXc)
                if b == 0 and zi == 0:
                    ax.text(x0 + 6, -2.6, IDENT[ii][1], ha="center", va="bottom", fontsize=6.5, weight="bold")
                    for si, (_, sl) in enumerate(SPREAD):
                        ax.text(x0 + si * 3 + 1.5, -1.25, sl.replace("-\n", "-").replace("\n", " "), ha="center", va="bottom", fontsize=3.8)
                        for pi, (_, pl) in enumerate(PREH):
                            ax.text(x0 + si * 3 + pi + 0.5, -0.15, pl[0].upper(), ha="center", va="bottom", fontsize=3.5, color=ps.COLORS["muted_ink"])
                for fi, f in enumerate(FING):
                    if ii == 0:
                        ax.text(-0.2, y0 + fi + 0.5, f"{f}f", ha="right", va="center", fontsize=4.2)
                    for si, (s, _) in enumerate(SPREAD):
                        for pi, (p, _) in enumerate(PREH):
                            c = f"f{f}_{IDENT[ii][0]}_{s}_{p}_{SIZE[zi][0]}_{BASE[b][0]}"; r = cells.get(c, NONCELL)
                            x, y = x0 + si * 3 + pi, y0 + fi
                            if r["status"] == "infeasible":
                                ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#F4F4F4", edgecolor="#D5D5D5", hatch="//////", lw=0.0)); continue
                            g = float(r["best_goals_per_episode"]) if r["best_id"] else 0.0
                            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cmap(norm(g)), edgecolor="white", lw=0.3))
                            ax.text(x + 0.5, y + 0.52, f"{g:.0f}" if g >= 1 else "<1", ha="center", va="center", fontsize=3.2,
                                    color="white" if g > 30 else ("#B2182B" if g < 1 else ps.COLORS["ink"]))
                            if r["commercial_hands_here"]:
                                ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, fill=False, edgecolor=ps.COLORS["foil"], lw=0.9))
    H = 9 * (5 + GYr) + 2.4
    ax.set_xlim(-6.5, 3 * 12 + 2 * GXc + 0.2); ax.set_ylim(H, -3.0); ax.set_aspect("equal"); ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.35, 0.082, 0.3, 0.008]); cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("best design's goals / episode (v15 MAP-Elites)", fontsize=6); cb.ax.tick_params(labelsize=5); cb.outline.set_visible(False)
    fig.text(0.5, 0.028, "Columns: digit identity; inside each, spread (narrow row, human-like, wide fan, wrap-around) x prehension (C curl, "
             "B balanced, S steer). Rows: base type x size x finger count.\nHatched: infeasible cell; red '<1': never competent; "
             "orange frame: a commercial hand's cell.", ha="center", va="top", fontsize=5.5, color=ps.COLORS["muted_ink"])
    HG.save(fig, out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--heatmap-only", action="store_true")
    a = ap.parse_args()
    G = a.gen if a.gen is not None else max(int(p.stem.split("gen")[1]) for p in DATA.glob("niches_gen*.csv"))
    os.nice(10)
    cells = load(G)
    heatmap(cells, HERE / f"atlas_heatmap_gen{G}")
    if a.heatmap_only:
        return
    from isaacsimenvs.common.robots import get_robot_spec  # noqa: F401  (import once, before forking)
    todo = [(r["best_id"], str(DATA / r["best_urdf"])[: -len(".urdf")] + ".spec.json") for r in cells.values() if r["best_id"]]
    with Pool(a.workers) as pool:
        T = dict(pool.map(tris_of, todo, chunksize=16))
    bad = [i for i, t in T.items() if isinstance(t, str)]
    print("hands", len(T), "failed", len(bad), [T[i] for i in bad[:2]])
    S = 2 * max(np.abs(t[:, :, 1:]).max() for t in T.values() if isinstance(t, np.ndarray)) * 1.04   # one scale: the largest hand fits
    print("cell box", round(S), "mm")
    for b in range(3):
        draw_page(cells, T, S, [b], HERE / f"atlas_{BASE[b][0]}_gen{G}")
    draw_page(cells, T, S, [0, 1, 2], HERE / f"atlas_all_gen{G}", poster=True)
    print("->", HERE)


if __name__ == "__main__":
    main()
