"""Diversity of each arm's trained hands over iterations, and a gallery of its latest trained set.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/diversity.py [--gallery 32]

Per arm and iteration, over the 4,096 hands it trains (gen_XXXX/manifest.json), each hand traced back to its gen-0
seed through designs.json and the search records:
  lineages / effective     distinct gen-0 seed lineages, and the effective number (inverse Simpson: 1 / sum of
                           squared shares). A seed lineage can only die out: nothing new enters after gen 0.
  recent clades            the same, with each hand's lineage cut at its ancestor born CLADE_LAG iterations back (or
                           earlier), so a clade founded recently counts as its own lineage. This is the "do new
                           lineages start" number.
  depth                    mean mutations between a trained hand and its seed.
  turnover                 share of archive members that were not in the archive the iteration before.
  cells, lineages per cell occupied v3 cells, and mean distinct seed lineages per occupied cell.
Writes plots/diversity.png (those panels), plots/lineages.png (each arm's seed-lineage shares over iterations, the 8
largest at the end in colour), plots/composition.png (the trained set's share of hands by finger count and by size
class over iterations) and, with --gallery N, plots/gallery_<arm>.png: N hands drawn at random from the arm's latest
trained set (face view at q = 0, links coloured by joint kind), titled by lineage rank.
"""
import argparse
import glob
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/06nov_coevolve_v2")]
CAMP = REPO / "debug_outputs/me_grids/campaign_ptn"
OUT = REPO / "experiments/07nov_me_grids/plots"
ARMS = [("mtme", "MT-ME (per-task elites)", "#2a78d6"), ("mome", "MOME (Pareto front)", "#eb6834"),
        ("lexicase", "Lexicase (no cells)", "#1baf7a"), ("mean", "ME on the task mean (control)", "#eda100"),
        ("mome_cap", "MOME, 1 replacement/cell/round", "#7a3fc4"), ("mome_cap_lp", "MOME capped, learning progress", "#c2338a")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


CLADE_LAG = 3
LINEAGE_COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def born(i: str) -> int:
    """The iteration a design was made in: search children are g<gen>r<round>_<k>; gen-0 seeds anything else."""
    return int(i[1:5]) if i.startswith("g0") and "r" in i[5:8] else 0


def parents(base: Path):
    reg = json.loads((base / "designs.json").read_text())
    par = {i: v["parent"] for i, v in reg.items()}
    for f in glob.glob(str(base / "gen_*/search/round_*_children.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            c = json.loads(line)
            par.setdefault(c["id"], c["parent"])
    return par


def chain(par, i):
    out = [i]
    while par.get(out[-1]) is not None:
        out.append(par[out[-1]])
    return out


def effective(labels):
    share = np.array(list(Counter(labels).values())) / len(labels)
    return len(share), float(1 / (share ** 2).sum())


def stats(base: Path):
    par = parents(base)
    arch = {int(p.parent.name.split("_")[1]): {i for v in json.loads(p.read_text()).values() for i in v}
            for p in base.glob("gen_*/archive.json")}
    rows, latest, chains_cache = [], None, {}
    for m in sorted(base.glob("gen_*/manifest.json")):
        g = int(m.parent.name.split("_")[1])
        hands = json.loads(m.read_text())["hands"]
        chains = [chains_cache.setdefault(h["id"], chain(par, h["id"])) for h in hands]
        roots = [c[-1] for c in chains]
        clades = [next(a for a in c if born(a) <= max(0, g - CLADE_LAG)) for c in chains]
        n, eff = effective(roots)
        nc, effc = effective(clades)
        per_cell = defaultdict(set)
        for h, r in zip(hands, roots):
            per_cell[h["niche"]].add(r)
        rows.append({"gen": g, "lineages": n, "effective": eff, "clades": nc, "clades_effective": effc,
                     "depth": float(np.mean([len(c) - 1 for c in chains])),
                     "turnover": (len(arch[g] - arch[g - 1]) / len(arch[g])) if g in arch and g - 1 in arch else None,
                     "cells": len(per_cell), "lineages_per_cell": float(np.mean([len(v) for v in per_cell.values()])),
                     "roots": Counter(roots), "niches": [h["niche"] for h in hands]})
        latest = (m, hands, roots)
    return rows, latest


def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def lineage_plot(all_rows):
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, sharey=True)
    for ax, (arm, label, _) in zip(axs.ravel(), ARMS):
        rows = all_rows[arm]
        gens = [r["gen"] for r in rows]
        top = [r for r, _ in rows[-1]["roots"].most_common(8)]
        tot = [sum(r["roots"].values()) for r in rows]
        layers = [[r["roots"].get(t, 0) / n for r, n in zip(rows, tot)] for t in top]
        rest = [1 - sum(col) for col in zip(*layers)]
        ax.stackplot(gens, *layers, rest, colors=LINEAGE_COLS[:len(top)] + ["#d6d5d0"], edgecolor="#fcfcfb", lw=0.6)
        ax.set_title(f"{label}\n{rows[-1]['lineages']} seed lineage{'s' * (rows[-1]['lineages'] != 1)} left at gen {gens[-1]}, "
                     f"top one holds {layers[0][-1]:.0%}", loc="left", fontsize=10, color=INK)
        ax.set_xlim(gens[0], gens[-1]); ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style(ax)
    for ax in axs[-1]:
        ax.set_xlabel("iteration", color=MUTED)
    for ax in axs[:, 0]:
        ax.set_ylabel("share of the 4,096 trained hands", color=MUTED)
    fig.suptitle("Which gen-0 seeds the trained hands descend from (colour: the 8 largest lineages at the end, "
                 "per arm; gray: every other lineage)", x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "lineages.png", dpi=140, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", OUT / "lineages.png")


def composition_plot(all_rows):
    """Share of the trained set by finger count (niche token 0, f<n>) and by size class (the last token)."""
    keys = [("fingers", lambda n: n.split("_")[0][1:] + " fingers"), ("size", lambda n: n.split("_")[-1])]
    fig, axs = plt.subplots(2, len(ARMS), figsize=(3.0 * len(ARMS), 6.4), sharex=True, sharey=True)
    for r, (kname, fn) in enumerate(keys):
        cats = sorted({fn(n) for rows in all_rows.values() for row in rows for n in row["niches"]},
                      key=lambda c: (len(c), c))
        if kname == "size":
            order = ["tiny", "small", "mid", "large", "huge"]
            cats = sorted(cats, key=lambda c: order.index(c) if c in order else 99)
        cols = {c: LINEAGE_COLS[k % 8] for k, c in enumerate(cats)}
        for ax, (arm, label, _) in zip(axs[r], ARMS):
            rows = all_rows[arm]
            gens = [row["gen"] for row in rows]
            cnt = [Counter(fn(n) for n in row["niches"]) for row in rows]
            layers = [[c.get(k, 0) / sum(c.values()) for c in cnt] for k in cats]
            ax.stackplot(gens, *layers, colors=[cols[c] for c in cats], labels=cats, edgecolor="#fcfcfb", lw=0.6)
            ax.set_xlim(gens[0], gens[-1]); ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            if r == 0:
                ax.set_title(label, loc="left", fontsize=9, color=INK)
            style(ax)
        axs[r, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8.5, title=kname)
    for ax in axs[-1]:
        ax.set_xlabel("iteration", color=MUTED)
    fig.suptitle("What the trained set is made of, by finger count (top) and size class (bottom). The grid arms train "
                 "~11 hands in each of the 376 cells, so their mix is fixed by construction; only lexicase drifts", x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "composition.png", dpi=140, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", OUT / "composition.png")


def gallery(arm, label, latest, n, seed=0):
    from matplotlib.collections import PolyCollection
    from plot_morph_gallery import mesh_tris, canon
    m, hands, roots = latest
    rank = {r: k + 1 for k, (r, _) in enumerate(Counter(roots).most_common())}
    count = Counter(roots)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(hands), size=min(n, len(hands)), replace=False),
                  key=lambda k: (rank[roots[k]], hands[k]["niche"]))
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.95 * rows), squeeze=False, facecolor="white")
    light = np.array([0.4, -0.5, 0.75]); light /= np.linalg.norm(light)
    for ax in axs.ravel():
        ax.axis("off")
    for k, j in enumerate(pick):
        h = hands[j]
        spec_path = REPO / h["spec"]
        spec = json.loads(spec_path.read_text())
        kinds = {f"f{i}_j{q}": ("flex" if (int(jt["axis"][0]) - int(f.get("roll", 0))) % 180 == 0 else "abd")
                 for i, f in enumerate(spec["design"]["fingers"]) for q, jt in enumerate(f["joints"])}
        rs, ctr, R = canon(h["spec"])
        tris, colr = mesh_tris(REPO / rs.urdf_path, lambda jn: kinds.get(jn, "flex"))
        P = (tris - ctr) @ R.T * 1000
        xy, depth = P[..., [1, 2]], P[..., 0].mean(1)
        nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        o = np.argsort(depth)
        sh = (0.35 + 0.65 * np.abs(nrm @ light))[o, None]
        ax = axs[k // cols, k % cols]
        ax.add_collection(PolyCollection(xy[o], facecolors=np.clip(colr[o] * sh, 0, 1), edgecolors="none"))
        ax.set_xlim(-200, 200); ax.set_ylim(-200, 200); ax.set_aspect("equal")
        f, mo = h["niche"].split("_")[:2]
        ax.set_title(f"lineage #{rank[roots[j]]} ({count[roots[j]]})\n{f} {mo}", fontsize=6.5, color=MUTED)
    gen = int(m.parent.name.split("_")[1])
    fig.suptitle(f"{label}, gen {gen}: {len(pick)} of its {len(hands)} trained hands at random "
                 f"({len(count)} seed lineages; largest {count.most_common(1)[0][1]})", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / f"gallery_{arm}.png"
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    panels = [("effective", "effective seed lineages (inverse Simpson)", True),
              ("clades_effective", f"effective clades founded ≥ {CLADE_LAG} iterations back", True),
              ("depth", "mean mutations from the gen-0 seed", False),
              ("turnover", "archive turnover (share new each iteration)", False),
              ("cells", "occupied v3 cells", False),
              ("lineages_per_cell", "distinct seed lineages per occupied cell", False)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    latest, all_rows = {}, {}
    for arm, label, col in ARMS:
        rows, latest[arm] = stats(CAMP / arm)
        all_rows[arm] = rows
        print(f"{arm:12s}", " | ".join(
            f"g{r['gen']}: {r['lineages']} lin (eff {r['effective']:.1f}), clades eff {r['clades_effective']:.1f}, "
            f"depth {r['depth']:.1f}, turnover {r['turnover'] or 0:.2f}, "
            f"{r['cells']} cells" for r in rows))
        for ax, (k, title, log) in zip(axs.ravel(), panels):
            pts = [(r["gen"], r[k]) for r in rows if r[k] is not None]
            ax.plot(*zip(*pts), color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
    for ax, (k, title, log) in zip(axs.ravel(), panels):
        if log:
            ax.set_yscale("log")
        if k == "turnover":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, color=INK, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("iteration", color=MUTED)
        style(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "diversity.png", dpi=140, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", OUT / "diversity.png")
    lineage_plot(all_rows)
    composition_plot(all_rows)
    if a.gallery:
        for arm, label, _ in ARMS:
            gallery(arm, label, latest[arm], a.gallery)


if __name__ == "__main__":
    main()
