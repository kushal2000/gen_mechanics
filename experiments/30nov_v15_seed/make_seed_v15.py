"""v15 gen 0 (30 Nov 2026): seeds over the evolutionary niche space agreed with the user (experiments/30nov_v15_plan/NOTES.md;
cells: experiments/30nov_v15_seed/niches_v15.py, 1,512 = fingers x identity x spread x prehension x size x base type).
Grammar v10 (as v14). v15 trains from scratch (the user, 30 Nov).

Draws: v3.random_hand_in_cell on v14's feasible old-format cells, which pin fingers, base type, reach and the old spread
bin (0-120 / 120-180 / 180-240 / 240-360); the new spread bins (<= 60 / 60-120 / 120-240 / > 240) are assigned after the
draw, with the old 0-120 cells drawn twice as often since they feed both narrow bins. Digit identity and prehension are not controlled by the draw, so each drawn hand also yields SEED-
CONSTRUCTION variants (gen 0 only; evolution's mutation operators are unchanged, per the user):
  uniform  every digit gets one digit's joint chain (joints + roll; placement, facing kept)
  modular  a group of max(2, ceil(n/2)) digits gets one digit's chain
  curl     every joint becomes a flexion except one digit's base (and any co-located knuckle, which defines the base type)
  curl + uniform / curl + modular
Every candidate is re-centred and must pass v3.valid (the full seed rules + clearance, not the relaxed mutant priors); its
cell is computed from the design (niches_v15, 100% agreement with the URDF measurement on v14's 8,192 designs), up to
--per-cell distinct designs are kept per cell. Kept designs are built (v3.build); --verify of them are re-measured from
the URDF and must land in the same cell.

    .venv_isaacsim/bin/python experiments/30nov_v15_seed/make_seed_v15.py [--per-cell 10] [--train 4096] [--workers 10]

Outputs under --out: manifest.json (every kept design: id, spec, niche), train_manifest.json (--train designs,
stratified round-robin over occupied cells), cells.json (per cell: kept, train; the empty cells), draw_stats.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).parent)]
from hand_sampler.grammar import v3 as _v3  # noqa: E402
_v3.configure("v10")
GRID = {"n_rigid": 6, "n_moving": 0, "n_slots": 5}


def old_cells() -> list[str]:
    """v14's 342 feasible old-format cells (random_hand_in_cell accepts a hand only if its old cell NAME matches, so
    gap-range names cannot be drawn; v3.py is shared with the running v14 and is not edited). The new spread bins are
    assigned after the draw; spread0-120 holds both s60 and s120, so its cells are listed twice (twice the draws)."""
    cs = json.loads((REPO / "debug_outputs/coevolve/v14/feasible_cells.json").read_text())["cells"]
    return cs + [c for c in cs if "_spread0-120_" in c]


def _copy_chain(f_dst, f_src):
    from hand_sampler.grammar import v3
    g = v3.as_v3(replace(f_dst, joints=f_src.joints), v3.roll_of(f_src))
    return g if v3.base_type(g) == "kn1dof" or v3.base_type(g) == v3.base_type(f_dst) else None


def _with_fingers(hand, fingers):
    from hand_sampler.grammar import hand as gh
    return gh.Hand(fingers=tuple(fingers))


def _curl(hand, keep: int):
    """every joint a flexion except digit `keep`'s base joint and any co-located knuckle (which defines the base type)"""
    from hand_sampler.grammar import v3
    out = []
    for i, f in enumerate(hand.fingers):
        knuckle = v3.base_type(f) in ("knFA", "knAF")
        js = list(f.joints)
        for j in range(len(js)):
            if (knuckle and j < 2) or (i == keep and j == 0):
                continue
            js[j] = replace(js[j], axis=v3.axis_for("flex", v3.roll_of(f)))
        g = replace(f, joints=tuple(js))
        if v3.kind_near(g, js[0]) != "abd":
            g = replace(g, tilt=0)                          # a tilt needs an abduction base (the grammar's own rule)
        out.append(g)
    return _with_fingers(hand, out)


def _variants(hand, rng):
    n = len(hand.fingers)
    out = [("draw", hand)]
    src = int(rng.integers(n))
    uni = [hand.fingers[src] if i == src else _copy_chain(f, hand.fingers[src]) for i, f in enumerate(hand.fingers)]
    if all(x is not None for x in uni):
        out.append(("uniform", _with_fingers(hand, uni)))
    k = max(2, math.ceil(n / 2))
    if k < n:
        grp = set(int(x) for x in rng.choice(n, size=k, replace=False)); s = min(grp)
        mod = [_copy_chain(f, hand.fingers[s]) if i in grp and i != s else f for i, f in enumerate(hand.fingers)]
        if all(x is not None for x in mod):
            out.append(("modular", _with_fingers(hand, mod)))
    keep = int(rng.integers(n))
    out += [(f"curl+{name}" if name != "draw" else "curl", _curl(h, keep)) for name, h in list(out)]
    return out


def _draw(job):
    old, seed = job
    import numpy as np
    from hand_sampler.grammar import v3
    import niches_v15 as nv
    rng = np.random.default_rng(seed)
    h = v3.random_hand_in_cell(rng, old)
    if h is None:
        return old, []
    res = []
    for name, c in _variants(h, rng):
        try:
            c = v3.centred(c)
            if not v3.valid(c):
                continue
            d = v3.hand_to_dict(c)
            res.append((name, nv.cell(c), json.dumps(d, sort_keys=True), d))
        except Exception:                                   # noqa: BLE001 -- an invalid construction is just dropped
            continue
    return old, res


def _build(job):
    rid, cell, design, out_dir, verify = job
    from hand_sampler.grammar import v3
    import niches_v15 as nv
    try:
        hand = v3.hand_from_dict(design)
        row = v3.build(hand, rid, Path(out_dir) / rid)
        got = nv.cell(hand)
        urdf = None
        if verify:
            sys.path.insert(0, str(REPO / "experiments/30nov_v15_plan/analysis"))
            from niche_space_v15 import cell as urdf_cell
            u = urdf_cell(row["spec"])
            urdf = f"f{u['fingers']}_{u['identity']}_{u['spread']}_{u['prehension']}_{u['size']}_{got.split('_')[-1]}"  # base: the design's (URDF knuckle classifier misreads skew)
        return rid, cell, row["spec"], got, urdf, None
    except Exception as e:                                  # noqa: BLE001
        return rid, cell, None, None, None, f"{type(e).__name__}: {str(e)[:200]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--draws", type=int, default=8, help="draws per old cell per round")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", type=float, default=0.05)
    ap.add_argument("--limit-old", type=int, default=0, help="smoke test: only this many old cells")
    ap.add_argument("--out", default="debug_outputs/coevolve/v15/seeds_evo")
    args = ap.parse_args()
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import niches_v15 as nv
    out = (REPO / args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    olds = old_cells()
    if args.limit_old:
        olds = [olds[i] for i in np.random.default_rng(args.seed).permutation(len(olds))[: args.limit_old]]
    cells = nv.all_cells()
    kept = defaultdict(dict)                               # new cell -> key -> design
    src = defaultdict(lambda: defaultdict(int))            # new cell -> construction -> count
    stats = {"draws": 0, "empty_draws": 0, "candidates": 0}
    dead = set()                                           # old cells whose draws always fail
    fails = defaultdict(int)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for r in range(args.rounds):
            live = [o for o in olds if o not in dead]
            jobs = [(o, hash((args.seed, o, r, k)) & 0x7FFFFFFF) for o in live for k in range(args.draws)]
            before = sum(min(len(v), args.per_cell) for v in kept.values())
            for o, res in pool.imap_unordered(_draw, jobs, chunksize=4):
                stats["draws"] += 1
                if not res:
                    stats["empty_draws"] += 1; fails[o] += 1
                    continue
                for name, c, key, d in res:
                    stats["candidates"] += 1
                    if len(kept[c]) < args.per_cell and key not in kept[c]:
                        kept[c][key] = d; src[c][name] += 1
            if r == 1:                                     # old cells that never produced a hand in two rounds: infeasible
                dead |= {o for o in live if fails[o] >= 2 * args.draws}
            now = sum(min(len(v), args.per_cell) for v in kept.values())
            full = sum(len(v) >= args.per_cell for v in kept.values())
            print(f"[seed_v15] round {r}: {len(live)} old cells x {args.draws} draws; {now} designs in "
                  f"{sum(1 for v in kept.values() if v)} / {len(cells)} cells ({full} full); +{now - before} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            if now - before < max(10, 0.01 * now) or (time.time() - t0) / 60 > args.max_minutes:
                break
        builds = []
        vrng = np.random.default_rng(args.seed + 1)
        for c in sorted(kept):
            for i, d in enumerate(list(kept[c].values())[: args.per_cell]):
                builds.append((f"{c}_{i:02d}", c, d, str(out / "hands"), bool(vrng.random() < args.verify)))
        print(f"[seed_v15] building {len(builds)} designs", flush=True)
        hands, mismatch, errors, verified, urdf_bad = [], [], [], 0, []
        for rid, c, spec, got, urdf, err in pool.imap_unordered(_build, builds, chunksize=8):
            if err:
                errors.append((rid, err)); continue
            if urdf is not None:
                verified += 1
                if urdf != c:
                    urdf_bad.append((rid, c, urdf))
            if got != c:
                mismatch.append((rid, c, got)); continue
            sp = Path(spec)
            hands.append({"id": rid, "spec": str(sp.relative_to(REPO)) if sp.is_absolute() and sp.is_relative_to(REPO) else str(sp), "niche": c})
    print(f"[seed_v15] built {len(hands)}; {len(mismatch)} design-cell mismatches, {len(errors)} build errors; "
          f"URDF-verified {verified}: {len(urdf_bad)} disagree ({time.time() - t0:.0f} s)", flush=True)
    if urdf_bad:
        (out / "urdf_disagree.json").write_text(json.dumps(urdf_bad, indent=1))
    hands.sort(key=lambda h: h["id"])
    (out / "manifest.json").write_text(json.dumps({"generation": 0, "grid": GRID, "hands": hands}))
    rng = np.random.default_rng(args.seed)
    by = defaultdict(list)
    for h in hands:
        by[h["niche"]].append(h)
    occ = sorted(by); quota = {c: 0 for c in occ}; left = min(args.train, len(hands))
    while left > 0:
        progressed = False
        for c in rng.permutation(occ):
            if left == 0:
                break
            if quota[c] < len(by[c]):
                quota[c] += 1; left -= 1; progressed = True
        if not progressed:
            break
    train = [h for c in occ for h in [by[c][i] for i in rng.permutation(len(by[c]))[: quota[c]]]]
    (out / "train_manifest.json").write_text(json.dumps({"generation": 0, "grid": GRID, "hands": train}))
    (out / "cells.json").write_text(json.dumps({
        "cells": {c: {"kept": len(by.get(c, [])), "train": quota.get(c, 0), "sources": dict(src.get(c, {}))} for c in cells},
        "empty": [c for c in cells if c not in by], "mismatch": mismatch, "errors": errors[:50],
        "urdf_verified": verified, "urdf_disagree": len(urdf_bad)}, indent=1))
    (out / "draw_stats.json").write_text(json.dumps({**stats, "dead_old_cells": sorted(dead), "seconds": time.time() - t0}, indent=1))
    print(f"[seed_v15] {len(occ)} / {len(cells)} cells occupied; train {len(train)} "
          f"(per cell {min(quota.values()) if quota else 0}-{max(quota.values()) if quota else 0}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
