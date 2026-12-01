"""EvoDex-style baseline on the v3 grammar: a population of POP designs, each with its own controller (the campaign's
per-finger transformer, trained alone on its hand with ENVS envs), no shared policy and no value net.

Each generation every design's controller trains EPOCHS epochs (evodex.sh), then: score = per-task goals over the last
LABEL_FRACTION of that run, z-scored per task across the population, averaged over tasks -> keep the top KEEP ->
each survivor gets one child (a random valid v3 mutation: on the cell map, not seen before), which starts from its
parent's new controller. Gen 0: POP seed hands from the campaign's gen-0 population, spread over finger counts,
controllers from scratch.

    python experiments/30nov_evodex/evodex.py init --run <dir> [--pop 24 --keep 12 --seed 0]
    python experiments/30nov_evodex/evodex.py next --run <dir>      # after every member of the generation trained
Run folder: config.json state.json designs.json hands/ gen_XXXX/{pop.json, d_<id>/manifest.json, d_<id>/policy.pth,
d_<id>/train_run.txt, scores.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/07nov_me_grids"))
sys.path.insert(0, str(REPO / "experiments/07nov_v3"))
import coevolve_mo as mo  # noqa: E402
import coevolve_v3 as cv  # noqa: E402

GEN0 = REPO / "debug_outputs/me_grids/campaign_ptn/gen0"


def gdir(run: Path, g: int) -> Path:
    return run / f"gen_{g:04d}"


def write_member(run: Path, g: int, i: str, reg: dict, grid: dict, parent_ckpt: str | None) -> dict:
    d = gdir(run, g) / f"d_{i}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"generation": g, "grid": grid, "hands": [
        {"id": i, "spec": reg[i]["spec"], "niche": reg[i]["niche"]}]}))
    return {"id": i, "niche": reg[i]["niche"], "init": parent_ckpt}


def init(args) -> None:
    run = Path(args.run)
    if (run / "state.json").exists():
        raise SystemExit(f"{run} already exists")
    man = json.loads((GEN0 / "gen_0000/manifest.json").read_text())
    reg0 = json.loads((GEN0 / "designs.json").read_text())
    rng = np.random.default_rng(args.seed)
    by_f = defaultdict(list)
    for h in man["hands"]:
        by_f[h["niche"].split("_")[0]].append(h)
    fs = sorted(by_f)
    picks = []
    for k in range(args.pop):                     # round-robin over finger counts, a random hand from each
        f = fs[k % len(fs)]
        h = by_f[f].pop(int(rng.integers(len(by_f[f]))))
        picks.append(h)
    reg = {h["id"]: {"design": reg0[h["id"]]["design"], "niche": h["niche"], "spec": h["spec"], "born": 0,
                     "parent": None} for h in picks}
    run.mkdir(parents=True)
    cfg = {"pop": args.pop, "keep": args.keep, "seed": args.seed, "tasks": json.loads((GEN0 / "tasks.json").read_text()),
           "grid": man["grid"], "cells": "debug_outputs/coevolve/v3/feasible_cells.json"}
    cv.save(run, "config.json", cfg)
    cv.save(run, "designs.json", reg)
    pop = [write_member(run, 0, i, reg, man["grid"], None) for i in reg]
    (gdir(run, 0) / "pop.json").write_text(json.dumps(pop))
    cv.save(run, "state.json", {"generation": 0, "history": []})
    print(f"[evodex] {run.name}: {len(pop)} seed hands, finger counts "
          f"{sorted(Counter(h['niche'].split('_')[0] for h in picks).items())}", flush=True)


def one_child(pid: str, design: dict, seen: set, niches: set, seed: int):
    rng = np.random.default_rng(seed)
    for attempt in range(20):
        _, kids = cv._children((pid, design, seed * 31 + attempt))
        for j in rng.permutation(len(kids)):
            op, d, mv = kids[j]
            k = cv.key_of(d)
            if k in seen:
                continue
            c = cv._cell(d)
            if c in niches:
                return op, d, c
    raise RuntimeError(f"no valid child for {pid}")


def next_gen(args) -> None:
    run = Path(args.run)
    cfg, S, reg = cv.load(run, "config.json"), cv.load(run, "state.json"), cv.load(run, "designs.json")
    g, T = S["generation"], len(cfg["tasks"])
    gd = gdir(run, g)
    pop = json.loads((gd / "pop.json").read_text())
    G = np.full((len(pop), T), np.nan)
    for k, m in enumerate(pop):
        d = gd / f"d_{m['id']}"
        if not (d / "policy.pth").exists():
            raise SystemExit(f"{m['id']} has no trained policy in gen {g}")
        man = json.loads((d / "manifest.json").read_text())
        lab = mo.labels_from_logs(Path((d / "train_run.txt").read_text().strip()), man, T)
        G[k] = [np.nan if v is None else v for v in lab[m["id"]][0]]
    mu, sd = np.nanmean(G, 0), np.nanstd(G, 0)
    Z = np.where(sd > 1e-9, (G - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)
    score = np.nan_to_num(Z, nan=-3.0).mean(1)
    order = np.argsort(-score)
    keep = [pop[k] for k in order[:cfg["keep"]]]
    scores = [{"id": pop[k]["id"], "niche": pop[k]["niche"], "goals": G[k].tolist(), "score": float(score[k]),
               "kept": bool(r < cfg["keep"])} for r, k in enumerate(order)]
    (gd / "scores.json").write_text(json.dumps(scores))
    niches = set(json.loads((REPO / cfg["cells"]).read_text())["cells"])
    seen = {cv.key_of(r["design"]) for r in reg.values()}
    nd = gdir(run, g + 1)
    nxt = []
    for m in keep:
        nxt.append(write_member(run, g + 1, m["id"], reg, cfg["grid"], str(gd / f"d_{m['id']}/policy.pth")))
    for j, m in enumerate(keep):
        op, d, c = one_child(m["id"], reg[m["id"]]["design"], seen, niches, cfg["seed"] * 100_003 + g * 1_009 + j)
        seen.add(cv.key_of(d))
        cid = f"g{g + 1:04d}_c{j:02d}"
        _, spec = cv._build((cid, d, str(run / "hands")))
        reg[cid] = {"design": d, "niche": c, "spec": spec, "born": g + 1, "parent": m["id"], "operator": op}
        nxt.append(write_member(run, g + 1, cid, reg, cfg["grid"], str(gd / f"d_{m['id']}/policy.pth")))
    (nd / "pop.json").write_text(json.dumps(nxt))
    cv.save(run, "designs.json", reg)
    S["history"].append({"generation": g, "goals_mean": np.nanmean(G, 0).tolist(), "goals_best": np.nanmax(G, 0).tolist(),
                         "best": pop[order[0]]["id"], "best_goals": G[order[0]].tolist()})
    S["generation"] = g + 1
    cv.save(run, "state.json", S)
    print(f"[evodex] gen {g}: mean goals {np.round(np.nanmean(G, 0), 2).tolist()}, best {pop[order[0]]['id']} "
          f"{np.round(G[order[0]], 2).tolist()}; gen {g + 1}: {len(nxt)} members", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("init", "next"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--keep", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"init": init, "next": next_gen}[args.phase](args)


if __name__ == "__main__":
    main()
