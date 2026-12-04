"""Fig. 3 draft, "We discover diverse hand designs" (4 Dec 2026; Result 1 of the 2 Dec notes, redone on the latest v15
MAP-Elites generation). Same renderer as experiments/02dec_sharpa_kin/fig_human_vs_evolved.py (URDF collision geometry
at rest, palm face-on, one scale per figure), via hand_geom.py here.

(a) fig3a_diversity: human-like commercial hands (LEAP, Allegro, Wuji, SHARPA; calibrated cal2 URDFs) vs the best evolved
    hands from very different niches. Selection (data/fig3a_selection.csv): cells whose best design has >= MIN_EP
    episodes and >= max(MIN_GPE, 0.6 x the best of its finger count) goals/ep; greedy max-min Hamming distance over the
    six niche axes, starting from the best cell, ties by goals/ep; at most two per finger count; N_OURS picks.
(b) fig3b_closest: each of the 8 calibrated commercial hands (top) and its closest evolved design (match_commercial.py:
    finger-by-finger base + tip layout, scale-free, same finger count), plus the closest one with >= 10 goals/ep.
    data/fig3b_matches.csv.
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/match_commercial.py     (first; caches descriptors)
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/plot.py [--gen G]
"""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hand_geom as HG  # noqa: E402
R = HG.R; DATA = R / "plot_figures/data/v15/ours_map_elites/niches"
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import paper_style as ps  # noqa: E402

HUMAN = ["LEAP", "Allegro", "Wuji", "SHARPA"]
N_OURS, MIN_GPE, MIN_EP, PER_F = 8, 20.0, 40, 2
AXES = ("fingers", "identity", "spread", "prehension", "size", "base")
SPREAD_W = {"s60": "narrow row", "s120": "human-like spread", "s240": "wide fan", "s360": "wrap-around"}
IDENT_W = {"uniform": "identical digits", "modular": "modular digits", "mosaic": "mosaic digits"}
PREH_W = {"curl": "curl joints", "balanced": "balanced joints", "steer": "steering joints"}
BASE_W = {"kn1dof": "1-DOF bases", "knFA": "FA knuckles", "knAF": "AF knuckles"}


def label(r, g=None):
    g = float(r["best_goals_per_episode"]) if g is None else g
    return (f"{r['fingers']} fingers, {SPREAD_W[r['spread']]}\n{IDENT_W[r['identity']].split()[0]}, {PREH_W[r['prehension']].split()[0]}, "
            f"{r['size']}, {BASE_W[r['base']]}\n{g:.1f} goals/ep")


def select_diverse(rows):
    best_f = {}
    for r in rows:
        best_f[r["fingers"]] = max(best_f.get(r["fingers"], 0), float(r["best_goals_per_episode"]))
    cand = [r for r in rows if int(r["best_episodes"]) >= MIN_EP
            and float(r["best_goals_per_episode"]) >= min(MIN_GPE, 0.6 * best_f[r["fingers"]])]
    cand.sort(key=lambda r: -float(r["best_goals_per_episode"]))
    picks = [cand[0]]
    while len(picks) < N_OURS:
        nf = {f: sum(p["fingers"] == f for p in picks) for f in best_f}
        pool = [r for r in cand if r not in picks and nf[r["fingers"]] < PER_F]
        if not pool:
            break
        # max-min Hamming distance; unseen finger counts first; then goals/ep
        sc = lambda r: (nf[r["fingers"]] == 0, min(sum(r[a] != p[a] for a in AXES) for p in picks), float(r["best_goals_per_episode"]))  # noqa: E731
        picks.append(max(pool, key=sc))
    return sorted(picks, key=lambda r: (-int(r["fingers"]), -float(r["best_goals_per_episode"]))), len(cand)


def spec_of(r, k="best"):
    return str(DATA / r[f"{k}_urdf"])[: -len(".urdf")] + ".spec.json"


def block_title(fig, axs, text, y):
    x0 = min(a.get_position().x0 for a in axs); x1 = max(a.get_position().x1 for a in axs)
    fig.text((x0 + x1) / 2, y, text, ha="center", va="top", fontsize=8, weight="bold")


def fig_a(G, rows):
    picks, ncand = select_diverse(rows)
    with open(HERE / "data/fig3a_selection.csv", "w", newline="") as f:
        keys = ["cell", "label", "fingers", "identity", "spread", "prehension", "size", "base", "best_id", "best_goals_per_episode",
                "best_episodes", "best_label_gen", "best_motors", "best_urdf"]
        w = csv.DictWriter(f, fieldnames=keys + ["urdf_path"]); w.writeheader()
        for r in picks:
            w.writerow({**{k: r[k] for k in keys}, "urdf_path": f"plot_figures/data/v15/ours_map_elites/niches/{r['best_urdf']}"})
    print(f"(a) {ncand} candidate cells; picks:"); [print("   ", r["cell"], r["best_goals_per_episode"], r["best_id"]) for r in picks]
    T = {n: HG.hand_triangles(HG.commercial_spec(n)) for n in HUMAN}
    T.update({r["best_id"]: HG.hand_triangles(spec_of(r)) for r in picks})
    lim = HG.common_lim(T.values())
    ps.configure(scale=1.0)
    nc = (len(picks) + 1) // 2
    fig = plt.figure(figsize=(ps.TEXT_WIDTH, 2.9))
    gs = fig.add_gridspec(2, 2 + 1 + nc, width_ratios=[1, 1, 0.22] + [1] * nc, wspace=0.05, hspace=0.22)
    hax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    oax = [fig.add_subplot(gs[i // nc, 3 + i % nc]) for i in range(len(picks))]
    for a, n in zip(hax, HUMAN):
        HG.draw(a, T[n], ps.COLORS["foil"], lim, n, fontsize=6.5)
    for a, r in zip(oax, picks):
        HG.draw(a, T[r["best_id"]], ps.COLORS["hero"], lim, label(r), fontsize=4.8)
    block_title(fig, hax, "Human-like commercial hands", 0.995); block_title(fig, oax, "Evolved hands from diverse niches (ours)", 0.995)
    fig.text(0.5, 0.0, f"All hands at rest, palm face-on, same scale. Ours: best design of its niche in v15 MAP-Elites (gen {G}), "
             "goals / episode (cap 50).", ha="center", va="bottom", fontsize=6, color=ps.COLORS["muted_ink"])
    HG.save(fig, HERE / "fig3a_diversity")
    plt.close(fig)


def fig_b(G):
    M = json.load(open(HERE / f"data/match_commercial_gen{G}.json"))
    names = list(HG.COMMERCIAL)
    rows_out = []
    for n in names:
        h = M["hands"][n]
        for kind, e in (("closest", h["nearest"][0]), ("closest_strong", h["nearest_strong"]), ("closest_competent", h["nearest_competent"]),
                        ("closest_in_archive", h["nearest_in_archive"])):
            rows_out.append(dict(commercial=n, kind=kind, id=e["id"], dist=e["dist"], goals_per_episode=e["goals"], label_gen=e["label_gen"],
                                 cell=e["cell"], in_archive=e["in_archive"], spec=e["spec"], closest_commercial=h["closest_commercial"][1] if h["closest_commercial"] else "",
                                 closest_commercial_dist=h["closest_commercial"][0] if h["closest_commercial"] else "",
                                 dist_median_population=h["dist_quantiles_0_1_10_50pct"][3]))
    with open(HERE / "data/fig3b_matches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
    T = {}
    for n in names:
        T[n] = HG.hand_triangles(HG.commercial_spec(n))
        for kind in ("nearest", "nearest_strong"):
            e = M["hands"][n][kind] if kind != "nearest" else M["hands"][n]["nearest"][0]
            T[(n, kind)] = HG.hand_triangles(e["spec"])
    lim = HG.common_lim(T.values())
    ps.configure(scale=1.0)
    fig, axes = plt.subplots(3, len(names), figsize=(ps.TEXT_WIDTH, 4.2), gridspec_kw=dict(wspace=0.03, hspace=0.42))
    for j, n in enumerate(names):
        h = M["hands"][n]
        HG.draw(axes[0, j], T[n], ps.COLORS["foil"], lim, f"{n}\n({h['fingers']} fingers)", fontsize=6.5)
        for i, kind in ((1, "nearest"), (2, "nearest_strong")):
            e = h["nearest"][0] if kind == "nearest" else h[kind]
            HG.draw(axes[i, j], T[(n, kind)], ps.COLORS["hero"], lim, f"d = {e['dist']:.2f}\n{e['goals']:.1f} goals/ep", fontsize=5.5)
    for i, lab in enumerate(["Commercial", "Closest\nevolved", "Closest with\n>= 10 goals/ep"]):
        axes[i, 0].text(-0.06, 0.5, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=6.5, weight="bold")
    btw = M["between_commercial"]
    fig.text(0.5, 0.0, f"d: mean per-finger distance of base + tip positions (scale-free, Hungarian-paired, same finger count) over "
             f"{M['population']:,} designs trained in v15 gens 0-{G}. For reference, LEAP-Allegro d = {btw['LEAP']['Allegro']:.2f}, "
             f"Wuji-SHARPA {btw['Wuji']['SHARPA']:.2f}.", ha="center", va="bottom", fontsize=5.5, color=ps.COLORS["muted_ink"], wrap=True)
    HG.save(fig, HERE / "fig3b_closest")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int); ap.add_argument("--only", choices=["a", "b"])
    a = ap.parse_args()
    G = a.gen if a.gen is not None else max(int(p.stem.split("gen")[1]) for p in DATA.glob("niches_gen*.csv"))
    rows = [r for r in csv.DictReader(open(DATA / f"niches_gen{G}.csv")) if r["best_id"]]
    for r in rows:
        r["fingers"] = int(r["fingers"])
    (HERE / "data").mkdir(exist_ok=True)
    if a.only != "b":
        fig_a(G, rows)
    if a.only != "a":
        fig_b(G)


if __name__ == "__main__":
    main()
