"""Verify space.py (our implementation) against the reference-backed latent model on a trained checkpoint (1 Dec 2026):
decoder logits, greedy and sampled decodes, the training loss, and the lr schedule must match.
    python experiments/01dec_evodex/latent/check_space.py [--model <model.pt>]"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import tokens as T  # noqa: E402
import space as S  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--model", default=str(HERE.parents[2] / "debug_outputs/coevolve/evodex/latent/space_200k/model.pt"))
a = ap.parse_args()
import latent_model as L  # noqa: E402  (still the reference-backed version when this check was written)
from evodex_ref.generate import generate as ref_generate  # noqa: E402
from evodex_ref.space_step import space_loss as ref_loss, lr_lambda as ref_lr  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
ref = L.load(a.model, dev)
ar = ref.arch
dec = S.ARDecoder(T.V, T.PAD, ar["d_model"], ar["n_heads"], ar["dim_ff"], ar["n_layers"], 0.0, T.MAX_LEN, ar["latent_dim"], ar["mem_tokens"]).to(dev).eval()
dec.load_state_dict(ref.decoder.state_dict()); proj = S.SphereProjection(ref.encoder.repr_dim, ar["latent_dim"]).to(dev)
proj.load_state_dict(ref.proj.state_dict())
g = torch.Generator(device="cpu").manual_seed(0)
z = torch.nn.functional.normalize(torch.randn(128, ar["latent_dim"], generator=g), dim=-1).to(dev)
seq = torch.randint(3, T.V, (128, 40), generator=g).to(dev); seq[:, 0] = T.BOS
with torch.no_grad():
    d = (dec(z, seq) - ref.decoder(z, seq)).abs().max().item()
    h = torch.randn(64, ref.encoder.repr_dim, device=dev); dp = (proj(h) - ref.proj(h)).abs().max().item()
print("logits max |diff|", d, "| projection", dp)
A = ref_generate(ref.decoder, z, T.GrammarMask, T.BOS, T.END, T.PAD, mode="greedy")
B = S.generate(dec, z, T.GrammarMask, T.BOS, T.END, T.PAD, mode="greedy")
print("greedy decodes identical:", all(np.array_equal(x, y) for x, y in zip(A, B)), len(A))
# sampled mode: the reference's sampler crashes once a row has finished (no legal token left); search.py only decodes
# greedily, so only check ours runs and returns grammar-complete sequences
B = S.generate(dec, z[:32], T.GrammarMask, T.BOS, T.END, T.PAD, mode="sample", generator=torch.Generator(device=dev).manual_seed(5))
print("ours sampled decode ok:", len(B), "sequences, ending in END:", sum(int(x[-1] == T.END) for x in B))
toks = [np.asarray(t) for t in B[:16]]; n = max(len(t) for t in toks)
tok = torch.full((16, n), T.PAD, dtype=torch.long)
for i, t in enumerate(toks):
    tok[i, :len(t)] = torch.as_tensor(t)
tok = tok.to(dev); tok_b = tok.clone()
ref.decoder = ref.decoder; ours = type("M", (), {})(); ours.encoder, ours.proj, ours.decoder = ref.encoder, proj, dec
for train in (False, True):
    torch.manual_seed(1); la, sa = ref_loss(ref, tok, tok_b, 0.1, 1.0, 0.05, 0.1, train)
    torch.manual_seed(1); lb, sb = S.space_loss(ours, tok, tok_b, 0.1, 1.0, 0.05, 0.1, train, T.PAD)
    print(f"loss (training={train}): ref {float(la):.6f} ours {float(lb):.6f}", {k: (round(sa[k], 6), round(sb[k], 6)) for k in sa})
print("lr schedule identical:", all(abs(ref_lr(e, 5, 60) - S.lr_lambda(e, 5, 60)) < 1e-12 for e in range(60)))
