"""Per-generation top-5-per-motor-count designs for the frontier animation (2 Dec 2026). Reads the co-evolution
outputs under debug_outputs/coevolve/<run>/gen_*/ (manifest, labels, each design's spec for its motor count) and writes
data/frontier_by_gen.csv: run, gen, id, motors, fingers, goals_per_episode (the 5 best designs at each motor count).
    .venv_isaacsim/bin/python plot_figures/01_splash/frontier_animation/build_data.py   (from the repo root)"""
import csv, glob, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())   # repo root, whatever the folder depth
OUT = Path(__file__).resolve().parent / "data"
RUNS = {"v14": "v14/k5_allf", "v16": "v16/evo_shell_motor"}
TOPK = 5


def counts(spec):
    s = json.load(open(R / spec))
    return len(s["hand_joint_names"]), len(s["fingertip_body_names"])


def main():
    rows = []
    for tag, run in RUNS.items():
        cache_f = OUT / f"motor_cache_{tag}.json"
        cache = json.load(open(cache_f)) if cache_f.exists() else {}
        for f in sorted(glob.glob(str(R / f"debug_outputs/coevolve/{run}/gen_*/labels.json"))):
            g = int(Path(f).parent.name[4:])
            lab = json.load(open(f)); man = json.load(open(Path(f).parent / "manifest.json"))["hands"]
            todo = [h for h in man if h["id"] in lab and h["id"] not in cache]
            with ThreadPoolExecutor(64) as ex:
                for h, c in zip(todo, ex.map(lambda h: counts(h["spec"]), todo)):
                    cache[h["id"]] = c
            ids = [h["id"] for h in man if h["id"] in lab]
            M = np.array([cache[i][0] for i in ids]); Y = np.array([lab[i][0] for i in ids])
            for m in sorted(set(M)):
                for k in np.flatnonzero(M == m)[np.argsort(-Y[M == m])[:TOPK]]:
                    rows.append(dict(run=tag, gen=g, id=ids[k], motors=int(M[k]), fingers=cache[ids[k]][1],
                                     goals_per_episode=round(float(Y[k]), 4)))
            print(tag, g, len(todo), "new specs read", flush=True)
            json.dump(cache, open(cache_f, "w"))
    with open(OUT / "frontier_by_gen.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("rows", len(rows))


if __name__ == "__main__":
    main()
