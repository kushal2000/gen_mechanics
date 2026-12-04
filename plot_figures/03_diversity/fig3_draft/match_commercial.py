"""Closest evolved design to each of the 8 calibrated commercial hands (4 Dec 2026; human_match_v2.py's matching,
experiments/02dec_sharpa_kin, re-run on the latest v15 generation and extended from 4 to 8 hands).

Per finger, in the palm frame (calibrated mounts share the grammar's frame, so no rotation): base = origin of the finger's
first actuated joint, tip = fingertip point, both divided by the hand's mean fingertip distance from the palm centre
(shape, not size), plus its actuated joint count. Fingers paired one-to-one (Hungarian), same finger count only.
  cost(f, f') = |base - base'| + |tip - tip'| + 0.1 |joints - joints'|;   distance = mean over fingers.
Population: every design trained in v15/evo_xsec gens 0..G (label = its most recent one). Reported per hand: the nearest
overall, the nearest with >= 1 goal/ep (competent), with >= 10 (strong), and the nearest in the gen-G archive.
Descriptor cache: data/_cache/finger_desc_v15.pkl (seeded read-only from debug_outputs/calibration_audit/finger_desc_v15.pkl;
designs are immutable per id).
    .venv_isaacsim/bin/python plot_figures/03_diversity/fig3_draft/match_commercial.py [--gen G] [--workers 12]
"""
from __future__ import annotations

import argparse, json, os, pickle, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hand_geom as HG  # noqa: E402
R = HG.R; RUN = R / "debug_outputs/coevolve/v15/evo_xsec"
# each commercial hand's own niche cell (30 Nov URDF measurement, experiments/30nov_v15_plan/analysis/niche_space_v15.json)
OWN_CELL = {"Wuji": "f5_modular_s120_balanced_mid_kn1dof", "LEAP": "f4_modular_s120_balanced_large_kn1dof",
            "Allegro": "f4_modular_s120_balanced_large_kn1dof", "Dex3": "f3_modular_s240_curl_mid_kn1dof",
            "Tesollo": "f5_modular_s120_balanced_mid_kn1dof", "XHand": "f5_modular_s120_curl_mid_kn1dof",
            "Shadow": "f5_modular_s60_balanced_mid_knAF", "SHARPA": "f5_modular_s60_balanced_mid_knFA"}
CACHE = HERE / "data/_cache/finger_desc_v15.pkl"; OLD = R / "debug_outputs/calibration_audit/finger_desc_v15.pkl"


def work(item):
    i, spec = item
    try:
        return i, HG.descriptor(spec)
    except Exception as ex:  # noqa: BLE001
        return i, repr(ex)


def latest_gen():
    return max(int(p.name[4:]) for p in RUN.glob("gen_*") if (p / "policy.pth").exists() and (p / "labels.json").exists())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(); G = latest_gen() if a.gen is None else a.gen
    os.nice(10)
    lab, lgen, spec, cell = {}, {}, {}, {}
    for g in range(G + 1):
        gd = RUN / f"gen_{g:04d}"
        M = {h["id"]: h for h in json.load(open(gd / "manifest.json"))["hands"]}
        for i, v in json.load(open(gd / "labels.json")).items():
            lab[i] = v[0]; lgen[i] = g; spec[i] = M[i]["spec"]; cell[i] = M[i].get("cell", M[i]["niche"])
    arch = {i for v in json.load(open(RUN / f"gen_{G:04d}/archive.json")).values() for i in v}
    D = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    if not D and OLD.exists():
        D = {k: v for k, v in pickle.load(open(OLD, "rb")).items() if not isinstance(v, str)}
        print("seeded", len(D), "descriptors from", OLD)
    todo = [(i, s) for i, s in spec.items() if i not in D]
    print("gen", G, "trained designs", len(spec), "to compute", len(todo), flush=True)
    if todo:
        with Pool(a.workers) as p:
            for k, (i, d) in enumerate(p.imap_unordered(work, todo, chunksize=32)):
                D[i] = d
                if k % 2000 == 0:
                    print(k, flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True); pickle.dump(D, open(CACHE, "wb"))
    fails = [i for i in spec if isinstance(D.get(i), str)]
    print("failed", len(fails), fails[:3])
    Hd = {k: HG.descriptor(HG.commercial_spec(k)) for k in HG.COMMERCIAL}
    res = {"generation": G, "population": len(spec) - len(fails),
           "metric": "mean over Hungarian-paired fingers of |base-base'| + |tip-tip'| + 0.1|joints-joints'|, "
                     "positions / mean fingertip distance from the palm centre; same finger count only",
           "commercial_specs": {k: str(Path(HG.commercial_spec(k)).relative_to(R)) for k in HG.COMMERCIAL},
           "commercial_fingers_joints": {k: Hd[k][2].astype(int).tolist() for k in Hd},
           "between_commercial": {x: {y: round(HG.match(Hd[x], Hd[y])[0], 4) for y in Hd if len(Hd[y][2]) == len(Hd[x][2]) and y != x}
                                  for x in Hd},
           "hands": {}}
    ent = lambda d, i: {"id": i, "dist": round(d, 4), "goals": round(lab[i], 3), "label_gen": lgen[i], "cell": cell[i],  # noqa: E731
                        "in_archive": i in arch, "spec": spec[i]}
    for k, hd in Hd.items():
        rows = sorted((HG.match(hd, d)[0], i) for i, d in D.items() if i in spec and not isinstance(d, str) and len(d[2]) == len(hd[2]))
        pick = lambda f: next((ent(s, i) for s, i in rows if f(i)), None)  # noqa: E731
        res["hands"][k] = {
            "fingers": len(hd[2]), "candidates": len(rows),
            "dist_quantiles_0_1_10_50pct": [round(float(np.quantile([r[0] for r in rows], q)), 4) for q in (0, 0.01, 0.1, 0.5)],
            "nearest": [ent(s, i) for s, i in rows[:30]],
            "nearest_competent": pick(lambda i: lab[i] >= 1), "nearest_strong": pick(lambda i: lab[i] >= 10),
            "nearest_in_archive": pick(lambda i: i in arch),
            "own_cell": OWN_CELL[k], "nearest_strong_in_own_cell": pick(lambda i: lab[i] >= 10 and cell[i] == OWN_CELL[k]),
            "closest_commercial": min(((v, y) for y, v in res["between_commercial"][k].items()), default=None)}
        h = res["hands"][k]
        print(f"{k:8s} n={h['candidates']:6d}  nearest {h['nearest'][0]['dist']:.3f} ({h['nearest'][0]['goals']:.1f} gpe)  "
              f"competent {h['nearest_competent']['dist']:.3f} ({h['nearest_competent']['goals']:.1f})  "
              f"strong {h['nearest_strong']['dist']:.3f} ({h['nearest_strong']['goals']:.1f})  "
              f"strong-in-own-cell {(h['nearest_strong_in_own_cell'] or {}).get('dist')}  closest vendor {h['closest_commercial']}")
    out = HERE / f"data/match_commercial_gen{G}.json"; out.write_text(json.dumps(res, indent=1)); print("->", out)


if __name__ == "__main__":
    main()
