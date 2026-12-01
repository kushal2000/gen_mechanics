"""Our implementation of the SPaCE latent-design components (1 Dec 2026), so this branch runs without any third-party code.

SPaCE (EvoDex, arXiv 2609.33101: Spherical Projection autoencoder with Contrastive Embeddings) is described in the paper;
everything here is written from that description with standard PyTorch parts:
  * `SphereProjection` -- linear map to the latent, L2-normalised onto the unit sphere.
  * `ARDecoder`        -- pre-LN transformer decoder over design tokens, conditioned on the latent through `mem_tokens`
                          memory tokens (one linear map latent -> mem_tokens x d_model), causal self-attention, GELU FF.
  * `generate`         -- batched autoregressive decode, every step masked by the grammar (greedy or top-k sampling).
  * `perturb_on_sphere`, `nt_xent_loss` (SimCLR), `token_recon_loss` / `token_accuracy` (PAD ignored),
    `space_loss` (contrastive term on two views + recon_coeff x token cross-entropy of the clean view), `lr_lambda`
    (linear warm-up, then cosine to 0, per epoch).
Module attribute names (proj.fc, decoder.tok / pos / mem / dec / head) are kept so checkpoints trained before this file
existed (debug_outputs/coevolve/evodex/latent/*/model.pt) load unchanged; check_space.py verified identical outputs.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class SphereProjection(nn.Module):
    def __init__(self, repr_dim: int, latent_dim: int):
        super().__init__()
        self.fc = nn.Linear(repr_dim, latent_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fc(h), dim=-1)


class ARDecoder(nn.Module):
    def __init__(self, vocab_size: int, pad: int, d_model: int = 384, n_heads: int = 8, dim_ff: int = 1536,
                 n_layers: int = 4, dropout: float = 0.0, max_len: int = 384, latent_dim: int = 32, mem_tokens: int = 8):
        super().__init__()
        self.d_model, self.max_len, self.mem_tokens = d_model, int(max_len), max(1, int(mem_tokens))
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad)
        self.pos = nn.Embedding(self.max_len, d_model)
        self.mem = nn.Linear(latent_dim, self.mem_tokens * d_model)
        block = nn.TransformerDecoderLayer(d_model, n_heads, dim_ff, dropout=dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.dec = nn.TransformerDecoder(block, n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, z: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """z [B, latent], seq [B, N] (starting with BOS) -> next-token logits [B, N, vocab]"""
        n = seq.shape[1]
        memory = self.mem(z).reshape(z.shape[0], self.mem_tokens, self.d_model)
        x = self.tok(seq) + self.pos.weight[:n].unsqueeze(0)
        future = torch.ones(n, n, dtype=torch.bool, device=seq.device).triu(1)
        return self.head(self.dec(x, memory, tgt_mask=future))


@torch.no_grad()
def generate(decoder: ARDecoder, z: torch.Tensor, grammar_cls, bos: int, eos: int, pad: int, mode: str = "greedy",
             top_k: int = 8, temperature: float = 1.0, generator: torch.Generator | None = None) -> list[np.ndarray]:
    """Decode one token sequence per latent; illegal tokens (grammar_cls().legal_mask()) get -inf before the pick.
    Finished sequences are padded; each output is cut after its first eos."""
    dev, n = z.device, z.shape[0]
    gram = [grammar_cls() for _ in range(n)]
    for g in gram:
        g.step(bos)
    seq = torch.full((n, 1), bos, dtype=torch.long, device=dev)
    running = torch.ones(n, dtype=torch.bool, device=dev)
    while seq.shape[1] < decoder.max_len and bool(running.any()):
        logit = decoder(z, seq)[:, -1].float()
        legal = torch.from_numpy(np.stack([g.legal_mask() for g in gram])).to(dev)
        legal[~running] = False
        legal[~running, pad] = True                   # finished rows: only padding (keeps sampling well defined)
        logit = logit.masked_fill(~legal, float("-inf"))
        if mode == "greedy":
            pick = logit.argmax(-1)
        else:
            logit = logit / max(temperature, 1e-6)
            if top_k:
                cut = logit.topk(min(top_k, logit.shape[-1]), dim=-1).values[:, -1:]
                logit = logit.masked_fill(logit < cut, float("-inf"))
            pick = torch.multinomial(logit.softmax(-1), 1, generator=generator)[:, 0]
        pick = torch.where(running, pick, torch.full_like(pick, pad))
        for i in torch.nonzero(running).flatten().tolist():
            gram[i].step(int(pick[i]))
        running &= torch.tensor([not g.done for g in gram], device=dev)
        seq = torch.cat([seq, pick[:, None]], dim=1)
    out = []
    for row in seq.cpu().numpy().astype(np.int64):
        stop = np.flatnonzero(row == eos)
        out.append(row[: stop[0] + 1] if len(stop) else row)
    return out


def perturb_on_sphere(z: torch.Tensor, std: float) -> torch.Tensor:
    return z if std <= 0 else F.normalize(z + std * torch.randn_like(z), dim=-1)


def nt_xent_loss(za: torch.Tensor, zb: torch.Tensor, tau: float) -> tuple[torch.Tensor, dict]:
    """SimCLR loss on unit vectors: each of the 2B embeddings must pick its other view among the 2B - 1 others."""
    b = za.shape[0]
    z = torch.cat([za, zb])
    logits = (z @ z.T / tau).masked_fill(torch.eye(2 * b, dtype=torch.bool, device=z.device), float("-inf"))
    target = (torch.arange(2 * b, device=z.device) + b) % (2 * b)
    loss = F.cross_entropy(logits, target)
    return loss, {"ntxent": float(loss), "pos_cos": float((za * zb).sum(-1).mean())}


def token_recon_loss(logits: torch.Tensor, target: torch.Tensor, pad: int, label_smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=pad,
                           label_smoothing=label_smoothing)


@torch.no_grad()
def token_accuracy(logits: torch.Tensor, target: torch.Tensor, pad: int) -> float:
    keep = target != pad
    return float((logits.argmax(-1)[keep] == target[keep]).float().mean())


def space_loss(model, tok_a: torch.Tensor, tok_b: torch.Tensor, tau: float, recon_coeff: float, latent_noise_std: float,
               label_smoothing: float, training: bool, pad: int = 0):
    """tok_a: the canonical (clean) view -- contrastive anchor AND reconstruction target; tok_b: the augmented view
    (contrastive term only). Optional on-sphere noise on the reconstruction latent while training."""
    b = tok_a.shape[0]
    z = model.proj(model.encoder(torch.cat([tok_a, tok_b])))
    z_rec = perturb_on_sphere(z[:b], latent_noise_std) if training else z[:b]
    logits = model.decoder(z_rec, tok_a[:, :-1])
    contrast, parts = nt_xent_loss(z[:b].float(), z[b:].float(), tau)
    ce = token_recon_loss(logits, tok_a[:, 1:], pad, label_smoothing)
    loss = contrast + recon_coeff * ce
    return loss, {"loss": float(loss), "ntxent": parts["ntxent"], "pos_cos": parts["pos_cos"], "recon_ce": float(ce),
                  "token_acc": token_accuracy(logits, tok_a[:, 1:], pad)}


def lr_lambda(epoch: int, warmup_epochs: int, epochs: int) -> float:
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)))
