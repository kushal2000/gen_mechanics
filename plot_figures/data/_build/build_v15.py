"""Export the v15 co-evolution runs to plot_figures/data/v15/ as plain CSVs (4 Dec 2026).

For each method (one co-evolution run) and every trained generation:
  <method>/designs/gen_GG.csv          every design trained that generation, one row each
  <method>/summary_by_generation.csv   one row per generation (mean / median / best / shares)
  <method>/frontier_by_generation.csv  best goals/episode with at most M motors, per generation
Re-run after more generations finish; it only reads debug_outputs/ and rewrites the CSVs.
    python3 plot_figures/data/_build/build_v15.py          (from the repo root)"""
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
OUT = R / "plot_figures/data/v15"
CACHE = Path(__file__).resolve().parent / "motor_cache.json"     # design id -> [motors, fingers]
METHODS = [   # (folder, run dir, label in the paper, how the next generation's designs are chosen)
    ("ours_map_elites", "v15/evo_xsec", "Ours (MAP-Elites)",
     "MAP-Elites over the v15 evolutionary niches, ranked by goals/episode (fitness); K=5 search rounds"),
    ("no_evolution", "v15/noevo_xsec", "No evolution (House of Dextra-style)",
     "the same 4,096 gen-0 designs every generation; only the shared policy keeps training"),
    ("no_map_elites_greedy", "v15/noniche_greedy", "No MAP-Elites (greedy)",
     "the top designs by goals/episode regardless of niche (no diversity maintenance)"),
    ("learning_progress", "v15/evo_xsec_lp", "MAP-Elites ranked by learning progress (ablation, out of the paper)",
     "MAP-Elites as ours, but ranked by the change in goals/episode within the generation"),
]


def counts(spec_path: str) -> list[int]:
    s = json.loads((R / spec_path).read_text())
    return [len(s["hand_joint_names"]), len(s["fingertip_body_names"])]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main() -> None:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    runs = []
    for folder, run, label, selection in METHODS:
        RD = R / "debug_outputs/coevolve" / run
        gens = sorted(int(g.name[4:]) for g in RD.glob("gen_*") if (g / "labels.json").exists())
        summ, front = [], []
        for g in gens:
            GD = RD / f"gen_{g:04d}"
            man = json.loads((GD / "manifest.json").read_text())["hands"]; lab = json.loads((GD / "labels.json").read_text())
            for f in (GD / "motor_counts.json",):
                if f.exists():
                    cache.update(json.loads(f.read_text()))
            todo = [h for h in man if h["id"] not in cache]
            with ThreadPoolExecutor(16) as ex:
                cache.update(zip([h["id"] for h in todo], ex.map(lambda h: counts(h["spec"]), todo)))
            rows = []
            for h in man:
                if h["id"] not in lab:
                    continue
                v = lab[h["id"]]
                rows.append(dict(id=h["id"], motors=cache[h["id"]][0], fingers=cache[h["id"]][1],
                                 goals_per_episode=round(v[0], 4), episodes=v[1],
                                 goals_per_episode_first_window=round(v[3], 4) if len(v) > 3 else "",
                                 niche_cell=h.get("cell", h.get("niche")), spec=h["spec"]))
            write(OUT / folder / "designs" / f"gen_{g:02d}.csv", rows)
            y = np.array([r["goals_per_episode"] for r in rows]); m = np.array([r["motors"] for r in rows])
            summ.append(dict(generation=g, designs=len(rows), mean=round(y.mean(), 3), median=round(float(np.median(y)), 3),
                             best=round(y.max(), 3), share_at_least_1=round((y >= 1).mean(), 4),
                             share_at_least_10=round((y >= 10).mean(), 4), mean_motors=round(m.mean(), 2)))
            run_best = -1.0
            for M in range(int(m.min()), int(m.max()) + 1):
                if (m == M).any():
                    run_best = max(run_best, float(y[m == M].max()))
                if run_best >= 0:
                    front.append(dict(generation=g, motors=M, best_goals_per_episode_at_most_this_many_motors=round(run_best, 3)))
        write(OUT / folder / "summary_by_generation.csv", summ)
        write(OUT / folder / "frontier_by_generation.csv", front)
        runs.append(dict(method=folder, label=label, run_dir=f"debug_outputs/coevolve/{run}", generations_trained=len(gens),
                         last_generation=gens[-1], selection=selection))
        print(f"{folder:22s} gens 0-{gens[-1]}  last mean {summ[-1]['mean']}  best {summ[-1]['best']}", flush=True)
    write(OUT / "methods.csv", runs)
    CACHE.write_text(json.dumps(cache))


if __name__ == "__main__":
    sys.exit(main())
