"""Latent CMA-ES design search for the EvoDex baseline (1 Dec 2026), plugged into experiments/01dec_evodex/evodex.py
(`init --search latent_cmaes`). The search mechanics follow the EvoDex ICLR submission code
(/share/portal/kk837/evo-dex-bots, scripts/evo/rotation_space_200k/main.py: `evolve`, `_make_cma`, `_build_generation`,
`_sentinel`, `_save_generation`) design-agnostically:
  * pycma `cma.CMAEvolutionStrategy(x0, sigma0, {"popsize": pop, "seed": seed})` over AMBIENT R^32; x0 = a standard normal
    draw (numpy default_rng(seed)) normalised onto the sphere (their default: no seed design / seed latent); sigma0 0.25,
    popsize 32; every sample is normalised onto the unit sphere inside the decoder (as their DesignDecoder does).
  * each generation: X = es.ask(); grammar-masked greedy decode of every x; duplicate token sequences share one training
    run; designs that fail are not trained and get a sentinel fitness; es.tell(X, [-f for f in fitness]) (minimises).
  * the CMA state is pickled every generation (`es.pickle_dumps()`, with next_gen) and each population is saved
    (X, tokens, fitness) so a run can be rolled back (their rollback_cma.py replays ask/tell deterministically).
Ours: the decoder model (latent_model.py), the validity checks and rejection stages mapped onto our pipeline, the builder
(v3.build), and the trainer / fitness (the batched-ensemble trainer and evodex.py's fitness).
Rejection stages -> their sentinels: grammar-masked decoding cannot produce an unparseable sequence; a decoded design that
fails v3.valid (clearance, finger gap, outward rule ...) or whose build fails = their "compile/validity/asset failure"
-1000. Their motor-fit (-950), pose (-900) and drop-probe (-850) stages have no counterpart here (no motor solver; our
env resets the hand above the pen), so they never occur.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "experiments/30nov_v15_seed")]
sys.path.append(str(HERE / "_vendor"))                     # pycma 4.0.0, vendored here (not in the shared venv)
import tokens as T  # noqa: E402

INVALID_FITNESS = -1000.0                                    # their invalid_fitness


def _token_key(tokens) -> str:
    return hashlib.sha1(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:12]


def make_es(cfg: dict):
    import cma
    rng = np.random.default_rng(cfg["cma_seed"])
    x0 = rng.standard_normal(cfg["latent_dim"]); x0 = x0 / max(np.linalg.norm(x0), 1e-12)
    return cma.CMAEvolutionStrategy(np.asarray(x0, dtype=np.float64), cfg["sigma0"], {"popsize": cfg["popsize"], "seed": cfg["cma_seed"]})


def load_es(run: Path):
    st = pickle.loads((run / "cma_state.pkl").read_bytes())
    return pickle.loads(st["es"]), int(st["next_gen"])


def save_es(run: Path, es, next_gen: int) -> None:
    tmp = run / "cma_state.pkl.tmp"; tmp.write_bytes(pickle.dumps({"es": es.pickle_dumps(), "next_gen": next_gen}))
    tmp.replace(run / "cma_state.pkl")


def decode_population(cfg: dict, X: np.ndarray) -> list[np.ndarray]:
    import torch
    from latent_model import load
    dev = "cuda" if torch.cuda.is_available() and cfg.get("decode_on_gpu", False) else "cpu"
    m = load(REPO / cfg["latent_model"], dev)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return m.decode_tokens(torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev))


def _check(job):
    """tokens -> (design | None, reason): parse + the grammar's full validity (seed rules)"""
    toks = job
    from hand_sampler.grammar import v3
    v3.configure("v10")
    try:
        d = T.decode(toks)
    except ValueError as e:
        return None, f"unparseable: {e}"
    try:
        h = v3.hand_from_dict(d)
        if not v3.valid(h):
            return d, "invalid: grammar rules / clearance (v3.valid)"
    except Exception as e:                                  # noqa: BLE001
        return d, f"invalid: {type(e).__name__}"
    return d, "ok"


def _build(job):
    rid, design, out = job
    from hand_sampler.grammar import v3
    import niches_v15 as nv
    try:
        hand = v3.hand_from_dict(design)
        row = v3.build(hand, rid, Path(out) / rid)
        sp = Path(row["spec"]); sp = sp.relative_to(REPO) if sp.is_absolute() and sp.is_relative_to(REPO) else sp
        return rid, str(sp), nv.cell(hand), None
    except Exception as e:                                  # noqa: BLE001
        return rid, None, None, f"build failed: {type(e).__name__}: {str(e)[:120]}"


def propose(run: Path, cfg: dict, es, g: int, fame: dict, grid: dict, write_manifests_var) -> dict:
    """Ask one population, decode, check, de-duplicate, build; writes gen g's manifests + candidates.json. Returns a summary."""
    t0 = time.time()
    X = np.stack(es.ask())
    toks = decode_population(cfg, X)
    keys = [_token_key(t) for t in toks]
    first = {}                                              # key -> index of its first occurrence
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    uniq = sorted(first.values())
    with Pool(min(16, max(1, len(uniq)))) as pool:
        checks = dict(zip(uniq, pool.map(_check, [toks[i] for i in uniq])))
        ok = [i for i in uniq if checks[i][1] == "ok"]
        ids = {i: f"e{g:03d}_{j:02d}" for j, i in enumerate(ok)}
        built = {rid: (spec, cell, err) for rid, spec, cell, err in
                 pool.map(_build, [(ids[i], checks[i][0], str(run / "hands")) for i in ok])}
    cands, hands = [], []
    for i, (x, t, k) in enumerate(zip(X, toks, keys)):
        j = first[k]; d, reason = checks[j]
        rec = {"index": i, "x": [float(v) for v in x], "key": k, "tokens": [int(v) for v in t], "duplicate_of": j if j != i else None}
        if reason == "ok":
            spec, cell, err = built[ids[j]]
            if err:
                reason = err
        rec["status"] = reason if reason != "ok" else "ok"
        if rec["status"] == "ok":
            rec["id"] = ids[j]
            if j == i:
                fame[ids[j]] = {"gen": g, "spec": spec, "niche": cell, "parent": None, "operator": "latent_cmaes", "design": d,
                                "z": [float(v) for v in x / max(np.linalg.norm(x), 1e-12)], "token_key": k}
                hands.append({"id": ids[j], "spec": spec, "niche": cell})
        cands.append(rec)
    n_gpu = cfg["gpus"]
    if not hands:
        return {"X": X, "cands": cands, "hands": [], "seconds": time.time() - t0}
    while len(hands) < n_gpu:                               # every GPU process needs >= 1 design: repeat (fitness unused)
        src = hands[len(hands) % max(1, len(hands))]
        alias = f"{src['id']}~r{len(hands)}"
        fame[alias] = {**fame[src["id"]], "alias_of": src["id"]}
        hands.append({**src, "id": alias})
    per = [hands[r::n_gpu] for r in range(n_gpu)]           # spread evenly over the GPU processes (e.g. 20 -> 5,5,5,5)
    write_manifests_var(run, g, per, grid, cfg)
    gd = run / f"gen_{g:04d}"; gd.mkdir(parents=True, exist_ok=True)
    (gd / "candidates.json").write_text(json.dumps(cands))
    np.savez(gd / "population.npz", X=X)
    return {"X": X, "cands": cands, "hands": hands, "seconds": time.time() - t0}


def fitness_vector(gd: Path, fame: dict) -> list[float]:
    cands = json.loads((gd / "candidates.json").read_text())
    return [float(fame[c["id"]]["fitness"]) if c["status"] == "ok" else INVALID_FITNESS for c in cands], cands
