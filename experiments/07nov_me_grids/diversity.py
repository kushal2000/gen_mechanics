"""Diversity of each arm's trained hands over iterations, and a gallery of its latest trained set.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/diversity.py [--gallery 32]

Per arm and iteration, over the 4,096 hands it trains (gen_XXXX/manifest.json): the distinct gen-0 seed lineages
(each hand traced to its seed through designs.json and the search records), the effective number of lineages (inverse
Simpson: 1 / sum of squared lineage shares), the occupied v3 cells, and the mean number of distinct lineages per
occupied cell. Writes plots/diversity.png and, with --gallery N, plots/gallery_<arm>.png: N hands drawn at random from
the arm's latest trained set (face view at q = 0, links coloured by joint kind), titled by lineage rank.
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
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/06nov_coevolve_v2")]
CAMP = REPO / "debug_outputs/me_grids/campaign_ptn"
OUT = REPO / "experiments/07nov_me_grids/plots"
ARMS = [("mtme", "MT-ME (per-task elites)", "#2a78d6"), ("mome", "MOME (Pareto front)", "#eb6834"),
        ("lexicase", "Lexicase (no cells)", "#1baf7a"), ("mean", "ME on the task mean (control)", "#eda100")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def lineage_fn(base: Path):
    reg = json.loads((base / "designs.json").read_text())
    par = {i: v["parent"] for i, v in reg.items()}
    for f in glob.glob(str(base / "gen_*/search/round_*_children.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            c = json.loads(line)
            par.setdefault(c["id"], c["parent"])
    memo = {}

    def root(i):
        path = []
        while par.get(i) is not None and i not in memo:
            path.append(i)
            i = par[i]
        r = memo.get(i, i)
        for p in path:
            memo[p] = r
        return r
    return reg, root


def stats(base: Path):
    reg, root = lineage_fn(base)
    rows, latest = [], None
    for m in sorted(base.glob("gen_*/manifest.json")):
        hands = json.loads(m.read_text())["hands"]
        roots = [root(h["id"]) for h in hands]
        share = np.array(list(Counter(roots).values())) / len(roots)
        per_cell = defaultdict(set)
        for h, r in zip(hands, roots):
            per_cell[h["niche"]].add(r)
        rows.append({"gen": int(m.parent.name.split("_")[1]), "lineages": len(share),
                     "effective": float(1 / (share ** 2).sum()), "cells": len(per_cell),
                     "lineages_per_cell": float(np.mean([len(v) for v in per_cell.values()]))})
        latest = (m, hands, roots)
    return rows, latest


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
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = [("lineages", "seed lineages in the trained set", True), ("effective", "effective lineages (inverse Simpson)", True),
              ("lineages_per_cell", "distinct lineages per occupied cell", False)]
    latest = {}
    for arm, label, col in ARMS:
        rows, latest[arm] = stats(CAMP / arm)
        print(f"{arm:9s}", " | ".join(f"g{r['gen']}: {r['lineages']} lin, eff {r['effective']:.1f}, {r['cells']} cells, "
                                      f"{r['lineages_per_cell']:.2f}/cell" for r in rows))
        for ax, (k, title, log) in zip(axs, panels):
            ax.plot([r["gen"] for r in rows], [r[k] for r in rows], color=col, lw=2, marker="o", ms=5, mec="white",
                    mew=1.2, label=label)
    for ax, (k, title, log) in zip(axs, panels):
        if log:
            ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("iteration", color=MUTED)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "diversity.png", dpi=140, facecolor="#fcfcfb")
    print("wrote", OUT / "diversity.png")
    if a.gallery:
        for arm, label, _ in ARMS:
            gallery(arm, label, latest[arm], a.gallery)


if __name__ == "__main__":
    main()
