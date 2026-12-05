"""The Pareto-frontier corners of a v15 MAP-Elites generation (4 Dec 2026), for the frontier videos.

    python3 experiments/04dec_frontier_videos/corners.py --gen 25        # prints: id motors fingers label shown spec

Source, in order:
  1. plot_figures/01_splash/pareto_frontier_insets/data/insets.csv, if data/GENERATION names --gen (Fig. 1's insets:
     shown_in_plot marks the default insets);
  2. the make_frontier package plot_figures/03_diversity/<tag>_frontier_gen<G>/data/all_designs_<tag>_gen<G>.csv
     (plot_figures/_tools/make_frontier.py), corners recomputed with the insets' rule: walking motor counts upward,
     a design is a corner when it beats the best goals/episode at fewer motors; shown = the best corner of each finger
     count, plus the simplest corner.
The spec is the run's own (debug_outputs/coevolve/<run>/hands/<id>/<id>.spec.json, the manifest's path).
"""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INSETS = REPO / "plot_figures/01_splash/pareto_frontier_insets"


def corners(gen: int, run: str = "v15/evo_xsec", tag: str = "v15") -> list[dict]:
    man = {h["id"]: h["spec"] for h in json.loads((REPO / f"debug_outputs/coevolve/{run}/gen_{gen:04d}/manifest.json")
                                                  .read_text())["hands"]}
    g_ins = (INSETS / "data/GENERATION").read_text().split()[-1] if (INSETS / "data/GENERATION").exists() else ""
    if g_ins == str(gen):
        rows = list(csv.DictReader(open(INSETS / "data/insets.csv")))
        out = [dict(id=r["design_id"], motors=int(r["motors"]), fingers=int(r["fingers"]),
                    label=float(r["goals_per_episode"]), shown=int(r["shown_in_plot"])) for r in rows]
        src = str((INSETS / "data/insets.csv").relative_to(REPO))
    else:
        pkg = REPO / f"plot_figures/03_diversity/{tag}_frontier_gen{gen}/data/all_designs_{tag}_gen{gen}.csv"
        if not pkg.exists():
            raise SystemExit(f"no corners for gen {gen}: run plot_figures/_tools/make_frontier.py {run} {tag} {gen} "
                             f"(or experiments/04dec_hand_renders/make_assets.py --gen {gen}) first; looked for {pkg}")
        rows = [dict(id=r["id"], motors=int(r["motors"]), fingers=int(r["fingers"]),
                     label=float(r["goals_per_episode"])) for r in csv.DictReader(open(pkg))]
        best, out = -1.0, []
        for m in sorted({r["motors"] for r in rows}):
            top = max((r for r in rows if r["motors"] == m), key=lambda r: r["label"])
            if top["label"] > best:
                best = top["label"]; out.append(dict(top, shown=0))
        out[0]["shown"] = 1
        for f in {c["fingers"] for c in out}:
            max((c for c in out if c["fingers"] == f), key=lambda c: c["label"])["shown"] = 1
        src = str(pkg.relative_to(REPO))
    for c in out:
        c["spec"] = man.get(c["id"]) or f"debug_outputs/coevolve/{run}/hands/{c['id']}/{c['id']}.spec.json"
        c["source"] = src
    return sorted(out, key=lambda c: c["motors"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--run", default="v15/evo_xsec"); ap.add_argument("--tag", default="v15")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cs = corners(a.gen, a.run, a.tag)
    if a.json:
        print(json.dumps(cs, indent=1))
    else:
        for c in sorted(cs, key=lambda c: (-c["shown"], c["motors"])):      # the insets first
            print(c["id"], c["motors"], c["fingers"], c["label"], c["shown"], c["spec"])
