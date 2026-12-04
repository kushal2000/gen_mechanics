"""Fig. 4 FIRST DRAFT (4 Dec 2026): ours (CoEvolve, MAP-Elites) vs CoEvolve (greedy), House of Dextra and EvoDexBots on the
v15 design space, pen reorientation. Reads only plot_figures/data/prior_works_comparison/ (see its README).
    .venv_isaacsim/bin/python plot_figures/04_priorWorksComparison/prior_works/plot.py
Writes fig4_curves.{png,pdf} (a peak, b average, c QD vs cumulative env steps), fig4_qd_detail.{png,pdf} (QD score and
coverage, cumulative and per generation) and fig4_designs.{png,pdf} (best designs
per method, drawn from their URDF collision geometry at rest, palm face-on, one common scale; adapted from
experiments/02dec_sharpa_kin/fig_human_vs_evolved.py).
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path[:0] = [str(R), "/share/portal/kk837/one-phase-paper/figures_drafts"]
import paper_style as ps  # noqa: E402
DATA = R / "plot_figures/data/prior_works_comparison"; HERE = Path(__file__).resolve().parent
C = ps.COLORS
STYLE = {  # method -> (legend label, colour, marker, linestyle)
    "ours": ("CoEvolve, MAP-Elites (Ours)", C["hero"], "o", "-"),
    "evodex": ("EvoDexBots", C["foil"], "o", "-"),
    "hod": ("House of Dextra", C["third"], "s", "-"),
    "greedy": ("CoEvolve, greedy", C["neutral"], "^", "-"),
}
ORDER = ["ours", "greedy", "hod", "evodex"]
F_LOG = (lambda y: np.log10(1 + 10 * np.clip(y, 0, None)), lambda y: (10 ** y - 1) / 10)   # the Exp 1 y-scale (2 Dec)


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def series(rows, m, col, **filt):
    pts = [(float(r["env_steps_B"]), float(r[col])) for r in rows if r["method"] == m and r[col] not in ("", None)
           and all(r[k] == v for k, v in filt.items())]
    return np.array(pts).reshape(-1, 2)


def line(ax, xy, m, **kw):
    _, col, mk, ls = STYLE[m]
    a = dict(color=col, lw=1.4, ms=2.6, marker=mk, ls=ls, markeredgecolor="white", markeredgewidth=0.4); a.update(kw)
    return ax.plot(xy[:, 0], xy[:, 1], **a)[0]


def logy(ax, top, ticks):
    ax.set_yscale("function", functions=F_LOG); ax.set_ylim(0, top)
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.yaxis.set_minor_locator(mt.NullLocator())


def curves():
    pk, av, qd = read("peak_fitness.csv"), read("avg_fitness.csv"), read("qd.csv")
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_WIDTH, 2.25))
    for ax in axes:
        ps.style_axis(ax); ax.set_xlabel("Environment steps (B)")
    a, b, c = axes
    for m in ORDER:
        line(a, series(pk, m, "peak_reeval"), m)
        line(a, series(pk, m, "peak_label"), m, lw=0.7, ms=0, ls=":", alpha=0.8)
        line(b, series(av, m, "top32_mean"), m)
        line(b, series(av, m, "mean"), m, lw=0.7, ms=0, ls="--", alpha=0.8)
        line(c, series(qd, m, "qd_score_cum", basis="train_label"), m)
    logy(a, 70, [0, 0.1, 1, 10, 50]); logy(b, 70, [0, 0.1, 1, 10, 50])
    c.set_yscale("function", functions=(lambda y: np.log10(1 + np.clip(y, 0, None)), lambda y: 10 ** y - 1))
    c.set_ylim(0, None); c.set_yticks([0, 1, 10, 100, 1000, 10000]); c.set_yticklabels(["0", "1", "10", "100", "1k", "10k"])
    c.yaxis.set_minor_locator(mt.NullLocator())
    a.set_ylabel("Goals / episode"); c.set_ylabel("QD score (sum of cell bests)")
    a.set_title("(a) Peak fitness", loc="left"); b.set_title("(b) Average fitness", loc="left"); c.set_title("(c) QD score, cumulative", loc="left")
    k = dict(color=C["muted_ink"], ms=0)
    a.legend([Line2D([], [], lw=1.4, **k), Line2D([], [], lw=0.7, ls=":", **k)], ["re-evaluated, 100 ep.", "training label"],
             loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=5.5, handlelength=1.6)
    b.legend([Line2D([], [], lw=1.4, **k), Line2D([], [], lw=0.7, ls="--", **k)], ["top-32 mean", "population mean"],
             loc="center right", bbox_to_anchor=(1.0, 0.4), fontsize=5.5, handlelength=1.6)

    h = [Line2D([], [], color=STYLE[m][1], marker=STYLE[m][2], lw=1.4, ms=3, markeredgecolor="white", markeredgewidth=0.4) for m in ORDER]
    ps.bottom_legend(fig, h, [STYLE[m][0] for m in ORDER], y=-0.03, ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    save(fig, "fig4_curves")


def save(fig, stem):
    """Every figure as BOTH <stem>.png (300 dpi) and <stem>.pdf, side by side (user rule, 4 Dec)."""
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        fig.savefig(HERE / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02, facecolor="white", **kw)
        print(HERE / f"{stem}.{ext}")
    plt.close(fig)


def qd_detail():
    """Supplementary: QD score and coverage, cumulative (solid) and per generation (dashed), training labels."""
    qd = read("qd.csv")
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_WIDTH, 2.25))
    panels = [("qd_score", "(a) QD score", "QD score (sum of cell bests)"), ("cells_ge1", "(b) Cells with $\\geq$1 goal/ep", "Cells"),
              ("cells_ge10", "(c) Cells with $\\geq$10 goals/ep", "Cells")]
    for ax, (col, title, yl) in zip(axes, panels):
        ps.style_axis(ax); ax.set_xlabel("Environment steps (B)"); ax.set_title(title, loc="left"); ax.set_ylabel(yl)
        for m in ORDER:
            line(ax, series(qd, m, col + "_cum", basis="train_label"), m)
            line(ax, series(qd, m, col + "_gen", basis="train_label"), m, lw=0.8, ms=0, ls="--", alpha=0.85)
        ax.set_ylim(0, None)
    axes[0].set_yscale("function", functions=(lambda y: np.log10(1 + np.clip(y, 0, None)), lambda y: 10 ** y - 1))
    axes[0].set_yticks([0, 1, 10, 100, 1000, 10000]); axes[0].set_yticklabels(["0", "1", "10", "100", "1k", "10k"])
    axes[0].yaxis.set_minor_locator(mt.NullLocator())
    k = dict(color=C["muted_ink"], ms=0)
    axes[1].legend([Line2D([], [], lw=1.4, **k), Line2D([], [], lw=0.8, ls="--", **k)], ["cumulative", "this generation"],
                   loc="center right", fontsize=5.5, handlelength=1.6)
    h = [Line2D([], [], color=STYLE[m][1], marker=STYLE[m][2], lw=1.4, ms=3, markeredgecolor="white", markeredgewidth=0.4) for m in ORDER]
    ps.bottom_legend(fig, h, [STYLE[m][0] for m in ORDER], y=-0.03, ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    save(fig, "fig4_qd_detail")


# ------------------------------------------------------------------ qualitative grid
def mesh_of(g, urdf):
    import trimesh
    if g.mesh is not None:
        p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(urdf).parent / p
        m = trimesh.load(str(p), force="mesh")
        if g.mesh.scale is not None:
            m.apply_scale(np.array(g.mesh.scale))
        return m
    if g.box is not None:
        return trimesh.creation.box(extents=g.box.size)
    if g.cylinder is not None:
        return trimesh.creation.capsule(radius=g.cylinder.radius, height=g.cylinder.length, count=[10, 10])
    if g.sphere is not None:
        return trimesh.creation.icosphere(subdivisions=2, radius=g.sphere.radius)
    return None


def hand_triangles(folder):
    """Collision triangles of the design in <folder> (URDF + spec), in palm coordinates (n, w, l) mm from the palm centre."""
    import yourdfpy
    from isaacsimenvs.common.robots import get_robot_spec      # read-only import
    spec = next(folder.glob("*.spec.json")); urdf = next(folder.glob("*.urdf"))
    s = get_robot_spec(str(spec.relative_to(R)))
    r = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    tris = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = mesh_of(col.geometry, urdf)
            if m is None:
                continue
            T = col.origin if col.origin is not None else np.eye(4)
            V = (M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T
            tris.append(((V - c) @ B.T * 1000)[m.faces])
    return np.concatenate(tris)


def draw(ax, tris, lim, title, col):
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    shade = 0.45 + 0.55 * np.abs(nrm[:, 0]); order = np.argsort(tris[:, :, 0].mean(1))
    base = np.array(matplotlib.colors.to_rgb(col))
    ax.add_collection(PolyCollection(tris[order][:, :, [1, 2]], edgecolors="none", antialiased=False,
                                     facecolors=np.clip(base[None] * shade[order, None] + 0.15 * (1 - shade[order, None]), 0, 1)))
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=5.8, pad=1.5, linespacing=1.1)


def designs(n=5):
    idx = read("designs/index.csv")
    sel = {m: [r for r in idx if r["method"] == m and r["category"] == "top5_overall"][:n] for m in ORDER}
    T = {r["folder"]: hand_triangles(DATA / "designs" / r["folder"]) for rs in sel.values() for r in rs}
    allp = np.concatenate([t.reshape(-1, 3) for t in T.values()]); mx = np.abs(allp[:, 1:]).max(0) * 1.03
    lim = ((-mx[0], mx[0]), (-mx[1], mx[1]))
    fig, axes = plt.subplots(len(ORDER), n, figsize=(ps.TEXT_WIDTH * 0.62, 1.2 * len(ORDER) + 0.1), gridspec_kw=dict(wspace=0.02, hspace=0.32))
    for i, m in enumerate(ORDER):
        for j in range(n):
            ax = axes[i, j]; ax.axis("off")
            if j < len(sel[m]):
                r = sel[m][j]
                src = "" if r["score_source"] == "reeval_100ep" else "*"   # * = training label (no re-evaluation yet)
                draw(ax, T[r["folder"]], lim, f"{float(r['score']):.2f}{src} goals/ep\n{r['fingers']} fingers, gen {r['generation']}", STYLE[m][1])
        axes[i, 0].text(-0.08, 0.5, STYLE[m][0].replace(", ", ",\n"), transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=6.5,
                        weight="bold" if m == "ours" else "normal", color=STYLE[m][1])
    fig.text(0.5, 0.0, "Best five designs per method (re-evaluated, 100 episodes; * = training label, not yet re-evaluated), at rest, palm face-on, one common scale.",
             ha="center", va="bottom", fontsize=5.8, color=C["muted_ink"])
    save(fig, "fig4_designs_matplotlib" if (HERE / "renders/framing.json").exists() else "fig4_designs")


def designs_blender(n=5):
    """Panel (d) from the Blender renders (renders/<method>_<rank>.png, one camera distance, lens and scale for every
    hand; _build/render_designs_blender.py). The matplotlib grid stays as fig4_designs_matplotlib."""
    import json
    import matplotlib.image as mpimg
    idx = read("designs/index.csv")
    done = {(h["method"], h["rank"]): h["id"] for h in json.load(open(HERE / "renders/framing.json"))["hands"].values() if "id" in h}
    stale = [r["id"] for r in idx if r["category"] == "top5_overall" and done.get((r["method"], int(r["rank"]))) != r["id"]]
    if stale:
        print("renders are stale (top 5 changed):", stale, "-> re-run _build/render_designs_blender.py; Blender grid skipped")
        return
    fig, axes = plt.subplots(len(ORDER), n, figsize=(ps.TEXT_WIDTH * 0.62, 1.2 * len(ORDER) + 0.1), gridspec_kw=dict(wspace=0.0, hspace=0.3))
    for i, m in enumerate(ORDER):
        rs = [r for r in idx if r["method"] == m and r["category"] == "top5_overall"][:n]
        for j in range(n):
            ax = axes[i, j]; ax.axis("off")
            if j < len(rs):
                r = rs[j]; png = HERE / f"renders/{m}_{int(r['rank']):02d}.png"
                if png.exists():
                    ax.imshow(mpimg.imread(png), interpolation="lanczos")
                src = "" if r["score_source"] == "reeval_100ep" else "*"
                ax.set_title(f"{float(r['score']):.2f}{src} goals/ep\n{r['fingers']} fingers, gen {r['generation']}", fontsize=5.8, pad=1.0, linespacing=1.1)
        axes[i, 0].text(-0.08, 0.5, STYLE[m][0].replace(", ", ",\n"), transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=6.5,
                        weight="bold" if m == "ours" else "normal", color=STYLE[m][1])
    fig.text(0.5, 0.0, "Best five designs per method (re-evaluated, 100 episodes). One camera and scale for every hand; "
             "links coloured by joint kind (flexion blue, abduction red, roll green).", ha="center", va="bottom", fontsize=5.2, color=C["muted_ink"])
    save(fig, "fig4_designs")


if __name__ == "__main__":
    ps.configure(scale=1.0)
    if "--designs-only" not in sys.argv:
        curves(); qd_detail()
    if "--curves-only" not in sys.argv:
        designs()                                        # matplotlib (fallback; fig4_designs_matplotlib once renders exist)
        if (HERE / "renders/framing.json").exists():
            designs_blender()                            # Blender renders -> fig4_designs
