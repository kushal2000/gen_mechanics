"""Evaluate a trained latent design model (1 Dec 2026): augmented-copy recall@1 on the held-out designs, reconstruction
(exact design, token accuracy, finger / joint-count agreement) and decode validity (v3.valid under grammar v10) from the
held-out latents, random sphere points and CMA-ES-like perturbations (sigma 0.25 around held-out latents).
    .venv_isaacsim/bin/python experiments/01dec_evodex/latent/eval_latent.py --run debug_outputs/coevolve/evodex/latent/space_200k [--n 512]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE)]
from hand_sampler.grammar import v3
v3.configure("v10")
from latent_model import load
import train_latent as tl
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=512)
a = ap.parse_args(); run = REPO / a.run
m = load(run / "model.pt", "cuda"); hold = np.load(run / "holdout_tokens.npy")
out = tl.evaluate(m, hold, torch.device("cuda"), n_decode=a.n)
(run / "eval.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
