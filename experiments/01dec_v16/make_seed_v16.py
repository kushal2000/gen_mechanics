"""v16 gen 0 (1 Dec 2026): v15's seeds (debug_outputs/coevolve/v15/seeds_evo) over v16's cells (niches_v16: v15 cell x
joints-per-finger sparse / mid / full; the user: "add some motor count niche too to target dex3").

v15's seeds are almost all 'full' (4 joints a finger). Each v15 seed also yields SEED-CONSTRUCTION variants with fewer
joints (gen 0 only; the mutation operators are unchanged, per the user):
  to2 / to3   every finger cut to 2 / 3 joints (a knFA finger keeps 3: F, A, ..., F)
  half2       a random half of the fingers cut to 2
  to4         every finger grown to 4 joints: its longest link split by a new flexion joint (fills the 'full' bin where
              v15's seeds have 3-joint fingers, e.g. LEAP / Allegro's cell); to4same: the new joint copies the split joint's
              axis instead (keeps the prehension bin)
A cut drops middle joints: the base joint, a knuckle's second joint (knFA / knAF) and the last joint (a flexion, v4's rule)
are kept; a dropped joint's link length goes to the kept link before it ("merge", the finger keeps its reach) or is
discarded if that link would break the grammar ("short"). Every candidate is re-centred and must pass v3.valid (the full
seed rules + clearance), exactly as make_seed_v15. v15's own seeds keep their place; variants fill each v16 cell up to
--per-cell. New designs are built (v3.build); --verify of them are re-measured from the URDF (v15 cell via
niche_space_v15, joints bin from the spec's joints / fingers) and must agree.

    .venv_isaacsim/bin/python experiments/01dec_v16/make_seed_v16.py [--per-cell 10] [--train 4096] [--workers 12]
Outputs under --out (debug_outputs/coevolve/v16/seeds_evo): manifest.json, train_manifest.json, cells.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/30nov_v15_seed")]
from hand_sampler.grammar import v3 as _v3  # noqa: E402
_v3.configure("v10")
GRID = {"n_rigid": 6, "n_moving": 0, "n_slots": 5}


def _cut(f, m: int, rng, merge: bool):
    """finger f with at most m joints (middle joints dropped); None if it cannot be cut that far"""
    from hand_sampler.grammar import v3
    js = list(f.joints)
    knuckle = v3.base_type(f) in ("knFA", "knAF")
    m = max(m, 3 if v3.base_type(f) == "knFA" else 2)
    if len(js) <= m:
        return f
    keep = {0, len(js) - 1} | ({1} if knuckle else set())
    drop_from = [j for j in range(len(js)) if j not in keep]
    n_drop = len(js) - m
    if n_drop > len(drop_from):
        return None
    drop = set(int(x) for x in rng.choice(drop_from, size=n_drop, replace=False))
    out = []
    for j, jt in enumerate(js):
        if j in drop:
            if merge and out:
                out[-1] = replace(out[-1], length=out[-1].length + jt.length)
            continue
        out.append(jt)
    return replace(f, joints=tuple(out))


def _grow(f, m: int, rng, same_kind: bool = False):
    """finger f with at least m joints: the longest link is split by a new joint (its length halved) until m -- a flexion,
    or (same_kind) a copy of the split joint's own axis, which keeps the finger's mix of joint kinds (prehension)"""
    from hand_sampler.grammar import v3
    js = list(f.joints)
    while len(js) < m:
        j = max(range(len(js)), key=lambda i: js[i].length)
        if js[j].length < 20:
            return None
        a, b = js[j].length // 2, js[j].length - js[j].length // 2
        new = replace(js[j], length=b) if same_kind else replace(js[j], axis=v3.axis_for("flex", v3.roll_of(f)), length=b)
        js[j] = replace(js[j], length=a)
        js.insert(j + 1, new)
    return replace(f, joints=tuple(js))


def _variants(hand, rng):
    from hand_sampler.grammar import hand as gh
    n = len(hand.fingers)
    plans = [("to2", [2] * n), ("to3", [3] * n)]
    half = set(int(x) for x in rng.choice(n, size=max(1, n // 2), replace=False))
    plans.append(("half2", [2 if i in half else 4 for i in range(n)]))
    out = []
    for tag, same in (("to4", False), ("to4same", True)):               # fill the 'full' bin (v15 seeds with 3-joint fingers)
        fs = [_grow(f, 4, rng, same) for f in hand.fingers]
        if all(x is not None for x in fs):
            out.append((tag, gh.Hand(fingers=tuple(fs), palm_joints=hand.palm_joints)))
    for name, ms in plans:
        for merge in (True, False):
            fs = [_cut(f, m, rng, merge) for f, m in zip(hand.fingers, ms)]
            if any(x is None for x in fs):
                continue
            out.append((f"{name}_{'merge' if merge else 'short'}", gh.Hand(fingers=tuple(fs), palm_joints=hand.palm_joints)))
    return out


def _job(job):
    sid, design, seed = job
    import numpy as np
    from hand_sampler.grammar import v3
    import niches_v16 as n16
    rng = np.random.default_rng(seed)
    h = v3.hand_from_dict(design)
    res = []
    for name, c in _variants(h, rng):
        try:
            c = v3.centred(c)
            if not v3.valid(c):
                continue
            d = v3.hand_to_dict(c)
            res.append((name, n16.cell(c), json.dumps(d, sort_keys=True), d))
        except Exception:                                   # noqa: BLE001 -- an invalid construction is just dropped
            continue
    return sid, res


def _build(job):
    rid, cell, design, out_dir, verify = job
    from hand_sampler.grammar import v3
    import niches_v16 as n16
    try:
        hand = v3.hand_from_dict(design)
        row = v3.build(hand, rid, Path(out_dir) / rid)
        got = n16.cell(hand)
        urdf = None
        if verify:
            sys.path.insert(0, str(REPO / "experiments/30nov_v15_plan/analysis"))
            from niche_space_v15 import cell as urdf_cell
            u = urdf_cell(row["spec"])
            sp = json.loads(Path(row["spec"]).read_text())
            nj = len(sp["hand_joint_names"]); nf = len(hand.fingers)
            urdf = (f"f{u['fingers']}_{u['identity']}_{u['spread']}_{u['prehension']}_{u['size']}_{got.split('_')[5]}"
                    f"_j{n16.joints_bin(nj / nf)}")
        return rid, cell, row["spec"], got, urdf, None
    except Exception as e:                                  # noqa: BLE001
        return rid, cell, None, None, None, f"{type(e).__name__}: {str(e)[:200]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--train", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3, help="variant passes over the v15 seeds (fresh random cuts each)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", type=float, default=0.05)
    ap.add_argument("--v15", default="debug_outputs/coevolve/v15/seeds_evo")
    ap.add_argument("--out", default="debug_outputs/coevolve/v16/seeds_evo")
    args = ap.parse_args()
    import numpy as np
    import niches_v16 as n16
    out = (REPO / args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cells = json.loads((REPO / "debug_outputs/coevolve/v16/feasible_cells.json").read_text())["cells"]
    cellset = set(cells)
    v15 = json.loads((REPO / args.v15 / "manifest.json").read_text())["hands"]
    t0 = time.time()
    # 1. v15's seeds, re-binned (their designs and built specs are reused as they are)
    hands, kept = [], defaultdict(dict)
    designs = {}
    for h in v15:
        d = json.loads((REPO / h["spec"]).read_text())["design"]
        d = d if isinstance(d, dict) else json.loads(d)
        designs[h["id"]] = d
        c = f"{h['niche']}_j{n16.joints_bin(sum(len(f['joints']) for f in d['fingers']) / len(d['fingers']))}"
        kept[c][json.dumps(d, sort_keys=True)] = None
        hands.append({"id": h["id"], "spec": h["spec"], "niche": c})
    print(f"[seed_v16] v15 seeds: {len(hands)} in {len(kept)} v16 cells", flush=True)
    # 2. fewer-joint variants
    new = defaultdict(dict); src = defaultdict(lambda: defaultdict(int)); off = 0
    with Pool(args.workers) as pool:
        for r in range(args.rounds):
            jobs = [(sid, d, hash((args.seed, sid, r)) & 0x7FFFFFFF) for sid, d in designs.items()]
            for sid, res in pool.imap_unordered(_job, jobs, chunksize=16):
                for name, c, key, d in res:
                    if c not in cellset:
                        off += 1; continue
                    if key in kept[c] or key in new[c] or len(kept[c]) + len(new[c]) >= args.per_cell:
                        continue
                    new[c][key] = d; src[c][name] += 1
            n_new = sum(len(v) for v in new.values())
            print(f"[seed_v16] round {r}: {n_new} new designs, {sum(1 for c in cells if kept.get(c) or new.get(c))} / "
                  f"{len(cells)} cells occupied ({off} off the map) ({time.time() - t0:.0f} s)", flush=True)
        builds = []
        vrng = np.random.default_rng(args.seed + 1)
        for c in sorted(new):
            for i, d in enumerate(new[c].values()):
                builds.append((f"{c}_v{i:02d}", c, d, str(out / "hands"), bool(vrng.random() < args.verify)))
        print(f"[seed_v16] building {len(builds)} designs", flush=True)
        mismatch, errors, verified, urdf_bad = [], [], 0, []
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
    print(f"[seed_v16] built {len(builds) - len(errors) - len(mismatch)}; {len(mismatch)} design-cell mismatches, {len(errors)} build "
          f"errors; URDF-verified {verified}: {len(urdf_bad)} disagree ({time.time() - t0:.0f} s)", flush=True)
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
    jb = lambda c: c.rsplit("_j", 1)[1]  # noqa: E731
    per_bin = {b: {"designs": sum(len(by[c]) for c in occ if jb(c) == b), "cells": sum(1 for c in occ if jb(c) == b),
                   "feasible_cells": sum(1 for c in cells if jb(c) == b), "train": sum(quota[c] for c in occ if jb(c) == b)}
               for b in n16.JOINTS}
    (out / "cells.json").write_text(json.dumps({
        "per_bin": per_bin, "cells": {c: {"kept": len(by.get(c, [])), "train": quota.get(c, 0), "sources": dict(src.get(c, {}))} for c in cells},
        "empty": [c for c in cells if c not in by], "mismatch": mismatch, "errors": errors[:50], "urdf_verified": verified,
        "urdf_disagree": urdf_bad[:50]}, indent=1))
    print(f"[seed_v16] {len(occ)} / {len(cells)} cells occupied; train {len(train)}; per bin {json.dumps(per_bin)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
