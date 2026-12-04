"""Fig. 3 draft, "We discover diverse hand designs" (4 Dec 2026; Result 1 of the 2 Dec notes, redone on the latest v15
MAP-Elites generation).

(a) fig3a_diversity: human-like commercial hands (LEAP, Allegro, Wuji, SHARPA; calibrated cal2 URDFs) vs the best evolved
    hands from very different niches. Selection (data/fig3a_selection.csv): cells whose best design has >= MIN_EP
    episodes and >= min(MIN_GPE, 0.6 x the best of its finger count) goals/ep; greedy: start from the best cell, then
    unseen finger counts first, max-min Hamming distance over the six niche axes, ties by goals/ep; <= 2 per finger
    count; N_OURS picks.
(b) fig3b_closest: each of the 8 calibrated commercial hands (top row), its closest evolved design and its closest
    evolved design with >= 10 goals/ep (match_commercial.py: finger-by-finger base + tip layout, scale-free, same finger
    count). data/fig3b_matches.csv.

Renderer: Blender (render_fig3.py: one look, one camera distance = one scale for every hand; vendor colours for the
commercial hands, joint-kind colours for ours) when renders/ has every hand; the matplotlib fallback (collision geometry
for ours, VISUAL meshes for the vendors, palm face-on, one scale) is always written too, as *_mpl.{png,pdf}.
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/match_commercial.py      # 1. matches (cached)
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/plot.py --list-only      # 2. data/ + render list
    experiments/04dec_hand_renders/.venv_bpy/bin/python plot_figures/03_diversity/fig3_draft/render_fig3.py   # 3. renders
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/plot.py                  # 4. figures
"""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hand_geom as HG  # noqa: E402
R = HG.R; DATA = R / "plot_figures/data/v15/ours_map_elites/niches"; REN = HERE / "renders"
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


def short_label(r):
    return f"{r['fingers']} fingers · {SPREAD_W[r['spread']]}\n{float(r['best_goals_per_episode']):.1f} goals/ep"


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
        sc = lambda r: (nf[r["fingers"]] == 0, min(sum(r[a] != p[a] for a in AXES) for p in picks), float(r["best_goals_per_episode"]))  # noqa: E731
        picks.append(max(pool, key=sc))
    return sorted(picks, key=lambda r: (-int(r["fingers"]), -float(r["best_goals_per_episode"]))), len(cand)


def spec_of(r):
    return str(DATA / r["best_urdf"])[: -len(".urdf")] + ".spec.json"


def urdf_of_spec(spec):
    return str(R / spec if not spec.startswith("/") else spec)[: -len(".spec.json")] + ".urdf"


# ------------------------------------------------------------------ data
def build_data(G, rows):
    picks, ncand = select_diverse(rows)
    keys = ["cell", "label", "fingers", "identity", "spread", "prehension", "size", "base", "best_id", "best_goals_per_episode",
            "best_episodes", "best_label_gen", "best_motors"]
    with open(HERE / "data/fig3a_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["figure_label", "urdf"]); w.writeheader()      # urdf: absolute
        for r in picks:
            w.writerow({**{k: r[k] for k in keys}, "figure_label": short_label(r).replace("\n", " | "), "urdf": str(DATA / r["best_urdf"])})
    print(f"(a) {ncand} candidate cells; picks:")
    for r in picks:
        print("   ", r["cell"], r["best_goals_per_episode"], r["best_id"])
    M = json.load(open(HERE / f"data/match_commercial_gen{G}.json"))
    out = []
    for n in HG.COMMERCIAL:
        h = M["hands"][n]
        for kind, e in (("closest", h["nearest"][0]), ("closest_strong", h["nearest_strong"]), ("closest_competent", h["nearest_competent"]),
                        ("closest_in_archive", h["nearest_in_archive"]), ("closest_strong_in_own_cell", h.get("nearest_strong_in_own_cell"))):
            if not e:
                continue
            out.append(dict(commercial=n, kind=kind, id=e["id"], dist=e["dist"], goals_per_episode=e["goals"], label_gen=e["label_gen"],
                            cell=e["cell"], in_archive=e["in_archive"], spec=e["spec"], urdf=urdf_of_spec(e["spec"]),
                            closest_commercial=h["closest_commercial"][1] if h["closest_commercial"] else "",
                            closest_commercial_dist=h["closest_commercial"][0] if h["closest_commercial"] else "",
                            dist_median_population=h["dist_quantiles_0_1_10_50pct"][3]))
    with open(HERE / "data/fig3b_matches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    rl = [dict(name=f"cm_{n}", urdf=HG.commercial_urdf(n), colours="vendor") for n in HG.COMMERCIAL]
    rl += [dict(name=r["best_id"], urdf=str(DATA / r["best_urdf"]), colours="jointkind") for r in picks]
    rl += [dict(name=o["id"], urdf=o["urdf"], colours="jointkind") for o in out if o["kind"] in ("closest", "closest_strong")]
    seen, uniq = set(), []
    for r in rl:
        if r["name"] not in seen:
            seen.add(r["name"]); uniq.append(r)
    with open(HERE / "data/render_list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "urdf", "colours"]); w.writeheader(); w.writerows(uniq)
    return picks, M


# ------------------------------------------------------------------ panels
class Blender:
    """Draw a render: every PNG has the same resolution and camera distance, so equal-size axes = one scale."""
    tag = ""

    def __init__(self, names):
        from PIL import Image
        self.im = {n: np.asarray(Image.open(REN / f"{n}.png")) for n in names}

    def draw(self, ax, name, colour, title, fontsize):
        ax.imshow(self.im[name]); ax.axis("off"); ax.set_title(title, fontsize=fontsize, pad=1)


class Mpl:
    tag = "_mpl"

    def __init__(self, items):        # name -> (spec, is_commercial)
        self.T = {n: HG.hand_triangles(s, visual=c) for n, (s, c) in items.items()}
        self.lim = HG.common_lim(self.T.values())

    def draw(self, ax, name, colour, title, fontsize):
        HG.draw(ax, self.T[name], colour, self.lim, title, fontsize=fontsize)


def block_title(fig, axs, text, y):
    x0 = min(a.get_position().x0 for a in axs); x1 = max(a.get_position().x1 for a in axs)
    fig.text((x0 + x1) / 2, y, text, ha="center", va="top", fontsize=8, weight="bold")


def fig_a(G, picks, Rr):
    ps.configure(scale=1.0)
    nc = (len(picks) + 1) // 2
    fig = plt.figure(figsize=(ps.TEXT_WIDTH, 3.0))
    gs = fig.add_gridspec(2, 2 + 1 + nc, width_ratios=[1, 1, 0.15] + [1] * nc, wspace=0.04, hspace=0.18, top=0.9, bottom=0.07)
    hax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    oax = [fig.add_subplot(gs[i // nc, 3 + i % nc]) for i in range(len(picks))]
    for a, n in zip(hax, HUMAN):
        Rr.draw(a, f"cm_{n}", ps.COLORS["foil"], n, 6.5)
    for a, r in zip(oax, picks):
        Rr.draw(a, r["best_id"], ps.COLORS["hero"], short_label(r), 5.5)
    block_title(fig, hax, "Human-like commercial hands", 0.995); block_title(fig, oax, "Evolved hands from diverse niches (ours)", 0.995)
    fig.text(0.5, 0.0, f"All hands at one scale. Ours: the best design of its niche in v15 MAP-Elites (gen {G}), goals / episode "
             "(cap 50); full niches in data/fig3a_selection.csv.", ha="center", va="bottom", fontsize=5.5, color=ps.COLORS["muted_ink"])
    HG.save(fig, HERE / f"fig3a_diversity{Rr.tag}"); plt.close(fig)


def fig_b(G, M, Rr):
    names = list(HG.COMMERCIAL)
    ps.configure(scale=1.0)
    fig, axes = plt.subplots(3, len(names), figsize=(ps.TEXT_WIDTH, 3.6), gridspec_kw=dict(wspace=0.03, hspace=0.35, top=0.92, bottom=0.08))
    for j, n in enumerate(names):
        h = M["hands"][n]
        Rr.draw(axes[0, j], f"cm_{n}", ps.COLORS["foil"], f"{n}\n{h['fingers']} fingers", 6)
        for i, e in ((1, h["nearest"][0]), (2, h["nearest_strong"])):
            Rr.draw(axes[i, j], e["id"], ps.COLORS["hero"], f"d = {e['dist']:.2f}\n{e['goals']:.1f} goals/ep", 5.5)
    for i, lab in enumerate(["Commercial", "Closest\nevolved", "Closest with\n≥ 10 goals/ep"]):
        axes[i, 0].text(-0.05, 0.5, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=6.5, weight="bold")
    btw = M["between_commercial"]
    fig.text(0.5, 0.0, f"d: mean per-finger distance of base + tip positions (scale-free, same finger count, fingers paired one-to-one) "
             f"over {M['population']:,} designs trained in v15 gens 0-{G}. For reference, LEAP-Allegro d = {btw['LEAP']['Allegro']:.2f}, "
             f"Wuji-SHARPA {btw['Wuji']['SHARPA']:.2f}.", ha="center", va="bottom", fontsize=5, color=ps.COLORS["muted_ink"])
    HG.save(fig, HERE / f"fig3b_closest{Rr.tag}"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int); ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--no-mpl", action="store_true")
    a = ap.parse_args()
    G = a.gen if a.gen is not None else max(int(p.stem.split("gen")[1]) for p in DATA.glob("niches_gen*.csv"))
    rows = [r for r in csv.DictReader(open(DATA / f"niches_gen{G}.csv")) if r["best_id"]]
    for r in rows:
        r["fingers"] = int(r["fingers"])
    (HERE / "data").mkdir(exist_ok=True)
    picks, M = build_data(G, rows)
    if a.list_only:
        return
    names = [r["name"] for r in csv.DictReader(open(HERE / "data/render_list.csv"))]
    if all((REN / f"{n}.png").exists() for n in names):
        B = Blender(names); fig_a(G, picks, B); fig_b(G, M, B)
    else:
        print("renders/ incomplete: run render_fig3.py for the Blender version", [n for n in names if not (REN / f"{n}.png").exists()][:5])
    if not a.no_mpl:
        items = {f"cm_{n}": (HG.commercial_spec(n), True) for n in HG.COMMERCIAL}
        items.update({r["best_id"]: (spec_of(r), False) for r in picks})
        for n in HG.COMMERCIAL:
            for e in (M["hands"][n]["nearest"][0], M["hands"][n]["nearest_strong"]):
                items[e["id"]] = (e["spec"], False)
        P = Mpl(items); fig_a(G, picks, P); fig_b(G, M, P)


if __name__ == "__main__":
    main()
