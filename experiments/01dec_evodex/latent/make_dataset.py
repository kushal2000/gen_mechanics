"""Synthetic design dataset for the latent model (1 Dec 2026; the paper's B.1 "two million example body plans", here its
200k ablation scale). Designs come from OUR generator at design level (no URDF builds): make_seed_v15._draw on v14's
feasible old-format cells (v3.random_hand_in_cell + the seed-construction variants uniform / modular / curl, each kept
only if v3.valid under the seed rules), plus every design of the v14 / v15 archives. De-duplicated on the canonical
design; stored as padded token arrays (tokens.encode, lossless).

    .venv_isaacsim/bin/python experiments/01dec_evodex/latent/make_dataset.py --n 200000 --workers 8 \
        --out debug_outputs/coevolve/evodex/latent/designs_200k.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/30nov_v15_seed")]
import make_seed_v15 as ms  # noqa: E402  (configures grammar v10)
import tokens as T  # noqa: E402

ARCHIVES = ["debug_outputs/coevolve/v14/k5_allf/designs.json", "debug_outputs/coevolve/v15/evo_xsec/designs.json"]


def _job(a):
    old, seed = a
    out = []
    for name, cell, key, d in ms._draw((old, seed))[1]:
        c = T.canonical(d)
        out.append((json.dumps(c, sort_keys=True), cell, name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="debug_outputs/coevolve/evodex/latent/designs_200k.npz")
    a = ap.parse_args()
    out = REPO / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    import niches_v15 as nv
    from hand_sampler.grammar import v3
    seen, cells, sources = {}, [], []
    for f in ARCHIVES:                                              # the archives' designs (valid when they were made)
        for v in json.loads((REPO / f).read_text()).values():
            k = json.dumps(T.canonical(v["design"]), sort_keys=True)
            if k not in seen:
                seen[k] = len(seen); cells.append(v.get("niche", "")); sources.append("archive")
    n_arch = len(seen)
    print(f"[dataset] {n_arch} archive designs", flush=True)
    olds = ms.old_cells(); rng = np.random.default_rng(a.seed); t0 = time.time(); r = 0
    with Pool(a.workers) as pool:
        while len(seen) < a.n:
            jobs = [(o, int(rng.integers(2 ** 31))) for o in olds for _ in range(4)]
            for res in pool.imap_unordered(_job, jobs, chunksize=4):
                for k, cell, name in res:
                    if k not in seen and len(seen) < a.n:
                        seen[k] = len(seen); cells.append(cell); sources.append(name)
            r += 1
            print(f"[dataset] round {r}: {len(seen)} designs ({time.time() - t0:.0f} s)", flush=True)
    keys = list(seen)
    toks = np.stack([T.pad(T.encode(json.loads(k))) for k in keys])
    lens = (toks != T.PAD).sum(1)
    np.savez_compressed(out, tokens=toks, lengths=lens, cells=np.array(cells), sources=np.array(sources))
    ok = sum(T.legal(t[t != T.PAD]) for t in toks[:: max(1, len(toks) // 5000)])
    print(f"[dataset] {len(keys)} designs ({n_arch} from archives) -> {out}; mean length {lens.mean():.1f}; "
          f"grammar-legal on a sample: {ok}/{len(toks[:: max(1, len(toks) // 5000)])}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
