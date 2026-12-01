"""Own-design skill by niche axis, per generation (1 Dec 2026, the user: a leading indicator for v15's transfer before
zero-shot numbers are readable -- do the tight-spread / curl / uniform cells learn alongside the rest?).

For each run and each generation with a labels.json, the trained designs (manifest "cell", e.g.
f5_modular_s60_balanced_mid_kn1dof) are grouped by each axis bin; per bin: designs, mean own goals/ep (labels value[0]),
share with any goal, share >= 1 goal/ep. Writes <run>/axis_breakdown.csv (all generations) and prints the newest.

    .venv_isaacsim/bin/python experiments/30nov_v15_evo/axis_breakdown.py [--runs debug_outputs/coevolve/v15/evo_xsec ...]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
AXES = {"fingers": 0, "identity": 1, "spread": 2, "prehension": 3, "size": 4, "base": 5}
FOCUS = ("spread=s60", "prehension=curl", "identity=uniform", "fingers=f5")      # the commercial-relevant bins


def breakdown(run: Path) -> list[dict]:
    rows = []
    for gd in sorted(run.glob("gen_*")):
        if not (gd / "labels.json").exists():
            continue
        lab = json.loads((gd / "labels.json").read_text())
        man = json.loads((gd / "manifest.json").read_text())["hands"]
        g = int(gd.name.split("_")[1])
        by = defaultdict(list)
        for h in man:
            if h["id"] not in lab or "cell" not in h:
                continue
            v = lab[h["id"]][0]
            p = h["cell"].split("_")
            by["all=all"].append(v)
            for ax, k in AXES.items():
                by[f"{ax}={p[k]}"].append(v)
        for key, v in sorted(by.items()):
            a = np.asarray(v)
            rows.append({"run": run.name, "generation": g, "bin": key, "designs": len(a), "own_mean": round(float(a.mean()), 4),
                         "share_any_goal": round(float(np.mean(a > 0)), 4), "share_ge1": round(float(np.mean(a >= 1)), 4)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["debug_outputs/coevolve/v15/evo_xsec", "debug_outputs/coevolve/v15/noevo_xsec"])
    a = ap.parse_args()
    for r in a.runs:
        run = REPO / r
        rows = breakdown(run)
        if not rows:
            print(f"{run.name}: no labelled generation yet"); continue
        with open(run / "axis_breakdown.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        g = max(x["generation"] for x in rows)
        last = {x["bin"]: x for x in rows if x["generation"] == g}
        print(f"{run.name} gen {g}: all designs own {last['all=all']['own_mean']:.3f} (any goal {last['all=all']['share_any_goal']:.1%}, "
              f">=1 {last['all=all']['share_ge1']:.1%})")
        for ax in AXES:
            bins = [x for k, x in last.items() if k.startswith(ax + "=")]
            print(f"  {ax:10s} " + "  ".join(f"{x['bin'].split('=')[1]} {x['own_mean']:.3f}/{x['share_any_goal']:.0%} (n {x['designs']})" for x in bins))


if __name__ == "__main__":
    main()
