"""Tests for the latent design search (1 Dec 2026).

  1. tokenizer: lossless round trip + grammar legality on every design of the v14 / v15 archives
  2. masked decoding: every sequence the decoder emits (random sphere latents) is grammar-legal and parses
  3. evodex.py latent mode end to end without training: init -> fake-trained generation -> next, with the CMA state
     pickled between ask and tell across processes; checks manifests, candidates, sentinels, sigma update, and that the
     greedy mode's init still works.
    .venv_isaacsim/bin/python experiments/01dec_evodex/latent/test_latent.py --model <model.pt> [--fake-decode]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE), str(HERE.parent)]
import tokens as T  # noqa: E402

ARCH = ["debug_outputs/coevolve/v14/k5_allf/designs.json", "debug_outputs/coevolve/v15/evo_xsec/designs.json"]


def test_tokenizer():
    D = [v["design"] for f in ARCH for v in json.loads((REPO / f).read_text()).values()]
    bad_rt = sum(T.canonical(T.decode(T.encode(d))) != T.canonical(d) for d in D)
    bad_legal = sum(not T.legal(T.encode(d)) for d in D)
    print(f"[test 1] tokenizer: {len(D)} designs, round-trip mismatches {bad_rt}, grammar-illegal {bad_legal}")
    assert bad_rt == 0 and bad_legal == 0
    return D


def test_masked_decode(model_path: str, n: int = 64):
    import torch
    from latent_model import load
    m = load(REPO / model_path, "cuda" if torch.cuda.is_available() else "cpu")
    z = torch.nn.functional.normalize(torch.randn(n, 32, device=next(m.parameters()).device), dim=-1)
    toks = m.decode_tokens(z)
    legal = sum(T.legal(t) for t in toks); parsed = 0
    for t in toks:
        try:
            T.decode(t); parsed += 1
        except ValueError:
            pass
    print(f"[test 2] masked decode of {n} random sphere latents: grammar-legal {legal}/{n}, parsed {parsed}/{n}")
    assert legal == n and parsed == n


def test_driver(model_path: str, fake_decode: bool, D: list):
    import evodex as ev
    sys.path.insert(0, str(HERE)); import search as ls
    run = REPO / "debug_outputs/coevolve/evodex/_latent_dryrun"
    shutil.rmtree(run, ignore_errors=True)
    if fake_decode:                                   # stand-in decoder: real designs (mostly valid) + junk duplicates
        rng = np.random.default_rng(0)
        def fake(cfg, X):
            pick = [T.encode(D[int(i)]) for i in rng.integers(len(D), size=len(X))]
            pick[1] = pick[0]                         # a duplicate: must share one training
            return [np.asarray(p) for p in pick]
        ls.decode_population = fake
    a = SimpleNamespace(run=str(run), gpus=4, designs_per_gpu=8, envs_per_design=2048, updates=977, horizon=16, parents=8, seed=0,
                        seeds=ev.SEEDS, search="latent_cmaes", latent_model=model_path, sigma0=0.25, cma_seed=1)
    ev.init(a)
    S = json.loads((run / "state.json").read_text()); g = S["generation"]; gd = run / f"gen_{g:04d}"
    cands = json.loads((gd / "candidates.json").read_text())
    per = [json.loads((gd / f"p{r}_manifest.json").read_text())["hands"] for r in range(4)]
    print(f"[test 3] init: gen {g}, {len(cands)} samples, statuses {dict((s, sum(c['status'] == s for c in cands)) for s in set(c['status'] for c in cands))}, "
          f"per-GPU designs {[len(p) for p in per]}, duplicates {sum(c['duplicate_of'] is not None for c in cands)}")
    assert all(len(p) >= 1 for p in per)
    fame = json.loads((run / "hall_of_fame.json").read_text())
    rng = np.random.default_rng(1)
    for h in sum(per, []):                            # fake training: a fitness per trained design
        fame[h["id"]]["fitness"] = float(rng.random())
    (run / "hall_of_fame.json").write_text(json.dumps(fame))
    S["trained"] = True; S["history"].append({"generation": g}); (run / "state.json").write_text(json.dumps(S))
    es0, _ = ls.load_es(run); sigma0 = float(es0.sigma)
    ev.next_gen(SimpleNamespace(run=str(run)))
    S = json.loads((run / "state.json").read_text()); es1, asked = ls.load_es(run)
    d0 = np.load(gd / "population.npz")
    print(f"[test 3] next: gen {S['generation']} ready (asked {asked}), sigma {sigma0:.4f} -> {float(es1.sigma):.4f}, "
          f"gen-{g} fitness vector {np.round(d0['fitness'], 3).tolist()[:6]}... (sentinel {ls.INVALID_FITNESS} for rejected), "
          f"history {S['history'][-1] if S['history'] else None}")
    assert S["generation"] == g + 1 and asked == g + 1 and "fitness" in d0
    shutil.rmtree(run, ignore_errors=True)
    grun = REPO / "debug_outputs/coevolve/evodex/_greedy_dryrun"; shutil.rmtree(grun, ignore_errors=True)
    ev.init(SimpleNamespace(**{**vars(a), "run": str(grun), "search": "greedy"}))
    print(f"[test 3] greedy init still works: {len(json.loads((grun / 'hall_of_fame.json').read_text()))} gen-0 designs")
    shutil.rmtree(grun, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--fake-decode", action="store_true")
    a = ap.parse_args()
    D = test_tokenizer()
    test_masked_decode(a.model)
    test_driver(a.model, a.fake_decode, D)
    print("all tests passed")


if __name__ == "__main__":
    main()
