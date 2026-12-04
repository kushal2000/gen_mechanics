"""Build the Fig. 1 Pareto-inset assets and the design gallery for one generation of a co-evolution run (4 Dec 2026).

    python experiments/04dec_hand_renders/make_assets.py --gen 25            (from the repo root; any python with numpy)
        [--run v15/evo_xsec --tag v15] [--res 2000] [--no-render] [--table-heroes]

Steps (each is skipped when its output exists, except the CSVs and the plot, which are always rewritten):
  1. plot_figures/03_diversity/<tag>_frontier_gen<G>/      make_frontier.py's package (run with .venv_isaacsim)
  2. plot_figures/01_splash/pareto_frontier_insets/data/   all designs + top-5 CSVs copied from the package, the
     commercial scratch CSV from ../pareto_frontier/data, frontier.csv (+ is_corner) and insets.csv (the corners)
  3. .../pareto_frontier_insets/renders/<id>.png           product renders of every frontier corner (render_hands.py)
  4. plot_figures/03_diversity/gallery_gen<G>/             top design per finger count (2-6) + ~24 diverse designs:
     urdfs/, renders/, data/*.csv, contact sheets (PNG + PDF)
  5. .../pareto_frontier_insets/plot.py                    the frontier plot with circled insets (PNG + PDF)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
RENDER = R / "plot_figures/_tools/render_hands.py"
BPY = R / "experiments/04dec_hand_renders/.venv_bpy/bin/python"
INS = R / "plot_figures/01_splash/pareto_frontier_insets"
OLD = R / "plot_figures/01_splash/pareto_frontier/data"
TOKENS = ("fingers", "digits", "spread", "prehension", "size", "base")


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def frontier(rows):
    """For each motor count M: the best goals/episode at <= M motors, its design, is_corner = it has exactly M."""
    by_m = {}
    for r in rows:
        m = int(r["motors"]); g = float(r["goals_per_episode"])
        if m not in by_m or g > float(by_m[m]["goals_per_episode"]):
            by_m[m] = r
    out, best = [], None
    for m in range(min(by_m), max(by_m) + 1):
        if m in by_m and (best is None or float(by_m[m]["goals_per_episode"]) > float(best["goals_per_episode"])):
            best = by_m[m]
        out.append(dict(motors=m, best_goals_per_episode_at_most_this_many_motors=round(float(best["goals_per_episode"]), 3),
                        design_id=best["id"], fingers=best["fingers"], is_corner=int(int(best["motors"]) == m)))
    return out


def niche_tokens(r):
    t = r["niche"].split("_")
    return dict(zip(TOKENS, t)) if len(t) == len(TOKENS) else {"niche": r["niche"]}


def diverse(rows, k, seed_best=True):
    """Greedy farthest-point pick over niche tokens (Hamming) + motor count, goals as the tie-break."""
    rows = sorted(rows, key=lambda r: -float(r["goals_per_episode"])); sel = [rows[0]] if seed_best and rows else []
    def dist(a, b):
        ta, tb = niche_tokens(a), niche_tokens(b)
        return sum(ta.get(x) != tb.get(x) for x in TOKENS) + min(abs(int(a["motors"]) - int(b["motors"])), 4) / 4
    while len(sel) < min(k, len(rows)):
        best = max((r for r in rows if r not in sel),
                   key=lambda r: (min(dist(r, s) for s in sel) if sel else 0, float(r["goals_per_episode"])))
        sel.append(best)
    return sel


def render(urdf_dirs, out, res, extra=()):
    todo = [d for d in urdf_dirs if not (out / f"{Path(d).name}.png").exists()]
    if todo:
        subprocess.run(["nice", "-n", "5", str(BPY), str(RENDER), *map(str, todo), "--out", str(out), "--res", str(res), *extra],
                       check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=int, required=True); ap.add_argument("--run", default="v15/evo_xsec")
    ap.add_argument("--tag", default="v15"); ap.add_argument("--res", type=int, default=2000)
    ap.add_argument("--n-gallery", type=int, default=24); ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--table-heroes", action="store_true", help="also render the per-finger-count bests on the T-slot table")
    a = ap.parse_args(); G = a.gen
    GD = R / f"debug_outputs/coevolve/{a.run}/gen_{G:04d}"
    PKG = R / f"plot_figures/03_diversity/{a.tag}_frontier_gen{G}"
    if not (PKG / f"data/all_designs_{a.tag}_gen{G}.csv").exists():
        subprocess.run([str(R / ".venv_isaacsim/bin/python"), str(R / "plot_figures/_tools/make_frontier.py"), a.run, a.tag, str(G)],
                       check=True, cwd=R)
    allr = read(PKG / f"data/all_designs_{a.tag}_gen{G}.csv")
    # ---- 2. inset data
    (INS / "data").mkdir(parents=True, exist_ok=True)
    for old in (INS / "data").glob("all_designs_*_gen*.csv"):
        old.unlink()
    shutil.copy(PKG / f"data/all_designs_{a.tag}_gen{G}.csv", INS / "data")
    shutil.copy(PKG / "data/top5_per_motor_count.csv", INS / "data")
    shutil.copy(OLD / "commercial_hands_scratch.csv", INS / "data")
    fr = frontier(allr); write(INS / "data/frontier.csv", fr)
    corners = [r for r in fr if r["is_corner"]]
    best_per_f = {}                                                # the plot's default insets: best corner per finger
    for r in corners:                                              # count, plus the simplest corner
        f = int(r["fingers"]); g = r["best_goals_per_episode_at_most_this_many_motors"]
        if f not in best_per_f or g > best_per_f[f]["best_goals_per_episode_at_most_this_many_motors"]:
            best_per_f[f] = r
    shown = {r["design_id"] for r in best_per_f.values()} | {corners[0]["design_id"]}
    ins = [dict(design_id=r["design_id"], motors=r["motors"], fingers=r["fingers"],
                goals_per_episode=r["best_goals_per_episode_at_most_this_many_motors"],
                shown_in_plot=int(r["design_id"] in shown), render=f"renders/{r['design_id']}.png",
                urdf=f"urdfs/{r['design_id']}/{r['design_id']}.urdf") for r in corners]
    write(INS / "data/insets.csv", ins)
    for r in ins:
        dst = INS / "urdfs" / r["design_id"]
        if not dst.exists():
            shutil.copytree(PKG / "urdfs" / r["design_id"], dst)
    for old in (INS / "urdfs").iterdir():                          # keep only this generation's corners
        if old.name not in {r["design_id"] for r in ins}:
            shutil.rmtree(old)
    (INS / "data/GENERATION").write_text(f"{a.run} gen {G}\n")
    # ---- 4. gallery selection
    GAL = R / f"plot_figures/03_diversity/gallery_gen{G}"
    spec = {h["id"]: h["spec"] for h in json.load(open(GD / "manifest.json"))["hands"]}
    top = []
    for f in range(2, 7):
        rf = [r for r in allr if int(r["fingers"]) == f]
        if rf:
            b = max(rf, key=lambda r: float(r["goals_per_episode"])); top.append(dict(b, selection=f"best {f}-finger"))
    gal = []
    quota = {2: 3, 3: 5, 4: 5, 5: 5, 6: 6}; scale = a.n_gallery / sum(quota.values())
    for f, k in quota.items():
        rf = sorted([r for r in allr if int(r["fingers"]) == f], key=lambda r: -float(r["goals_per_episode"]))
        good = [r for r in rf if float(r["goals_per_episode"]) >= 1.0][: max(int(0.4 * len(rf)), k)] or rf[:k]
        gal += [dict(r, selection=f"diverse {f}-finger") for r in diverse(good, max(1, round(k * scale)))]
    for r in top + gal:
        src = (R / spec[r["id"]]).parent; dst = GAL / "urdfs" / r["id"]
        if not dst.exists():
            shutil.copytree(src, dst)
        r["urdf"] = f"urdfs/{r['id']}/{r['id']}.urdf"; r["render"] = f"renders/{r['id']}.png"
    write(GAL / "data/top_per_finger_count.csv", top); write(GAL / "data/gallery.csv", gal)
    if a.no_render:
        return
    # ---- 3. + 4. renders
    render([INS / "urdfs" / r["design_id"] for r in ins], INS / "renders", a.res)
    for old in (INS / "renders").glob("*.png"):                    # keep only this generation's corners
        if old.stem not in {r["design_id"] for r in ins}:
            old.unlink()
    render([GAL / "urdfs" / r["id"] for r in top + gal], GAL / "renders", a.res)
    if a.table_heroes:
        render([GAL / "urdfs" / r["id"] for r in top], GAL / "renders_table", a.res, ("--look", "table", "--fit", "square"))
    for name, rows in (("gallery", gal), ("top_per_finger_count", top)):
        cap = [dict(name=r["id"], caption=f"{r['fingers']} fingers, {r['motors']} motors|{float(r['goals_per_episode']):.1f} goals/ep")
               for r in rows]
        write(GAL / f"data/captions_{name}.csv", cap)
        for ext in ("png", "pdf"):
            subprocess.run([str(BPY), str(RENDER), "--sheet", str(GAL / f"contact_sheet_{name}.{ext}"), "--out", str(GAL / "renders"),
                            "--captions", str(GAL / f"data/captions_{name}.csv"), "--cols", "6" if len(rows) > 5 else str(len(rows))],
                           check=True)
    # ---- 5. plot
    subprocess.run([sys.executable, str(INS / "plot.py")], check=True)


if __name__ == "__main__":
    main()
