"""The latent design model (1 Dec 2026), SPaCE (EvoDex: Spherical Projection autoencoder with Contrastive Embeddings) on our
grammar. Decoder and sphere projection are the REFERENCE modules, imported unchanged from the EvoDex ICLR submission code
(/share/portal/kk837/evo-dex-bots: model/decoder.py ARDecoder + SphereProjection, at their trained configuration: 4 layers,
d 384, 8 heads, FF 1536 GELU, 8 memory tokens, latent 32). Ours: the ENCODER -- a transformer over our design tokens in
place of their 3D-voxel ResNet + kinematic-graph GNN (our designs are fully parametric, so the token sequence carries the
whole body plan) -- and the grammar (tokens.GrammarMask) the decoder is masked with."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import tokens as T  # noqa: E402
from evodex_ref import REF_ROOT  # noqa: E402
from evodex_ref.generate import generate as ref_generate  # noqa: E402

if REF_ROOT not in sys.path:
    sys.path.append(REF_ROOT)
from model.decoder import ARDecoder, SphereProjection  # noqa: E402  (reference code, unchanged)

ARCH = dict(latent_dim=32, d_model=384, n_heads=8, dim_ff=1536, n_layers=4, mem_tokens=8, enc_layers=4)


class TokenEncoder(nn.Module):
    """Transformer over the design token sequence -> representation h (CLS token, pre-LN, GELU)."""

    def __init__(self, d_model=384, n_heads=8, dim_ff=1536, n_layers=4, max_len=T.MAX_LEN + 1):
        super().__init__()
        self.repr_dim = d_model
        self.tok = nn.Embedding(T.V + 1, d_model, padding_idx=T.PAD)          # + CLS
        self.cls_id = T.V
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, N = tokens.shape
        x = torch.cat([torch.full((B, 1), self.cls_id, dtype=tokens.dtype, device=tokens.device), tokens], dim=1)
        pad = x == T.PAD
        h = self.tok(x) + self.pos.weight[: N + 1][None]
        h = self.enc(h, src_key_padding_mask=pad)
        return self.norm(h[:, 0])


class LatentDesignModel(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        a = {**ARCH, **kw}; self.arch = a
        self.encoder = TokenEncoder(a["d_model"], a["n_heads"], a["dim_ff"], a["enc_layers"])
        self.proj = SphereProjection(self.encoder.repr_dim, a["latent_dim"])
        self.decoder = ARDecoder(vocab_size=T.V, d_model=a["d_model"], n_heads=a["n_heads"], dim_ff=a["dim_ff"],
                                 n_layers=a["n_layers"], dropout=0.0, max_len=T.MAX_LEN, latent_dim=a["latent_dim"],
                                 mem_tokens=a["mem_tokens"])

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(tokens))

    @torch.no_grad()
    def decode_tokens(self, z: torch.Tensor, mode: str = "greedy") -> list[np.ndarray]:
        """grammar-masked decode (z is normalised onto the sphere first, as the reference DesignDecoder does)"""
        z = torch.nn.functional.normalize(z.float(), dim=-1)
        return ref_generate(self.decoder, z, T.GrammarMask, T.BOS, T.END, T.PAD, mode=mode)


def save(model: LatentDesignModel, path: str | Path, extra: dict | None = None) -> None:
    torch.save({"arch": model.arch, "state_dict": model.state_dict(), "vocab": T.V, "max_len": T.MAX_LEN, **(extra or {})}, path)


def load(path: str | Path, device: str = "cpu") -> LatentDesignModel:
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck["vocab"] == T.V and ck["max_len"] == T.MAX_LEN, "token layout changed since this checkpoint"
    m = LatentDesignModel(**ck["arch"]); m.load_state_dict(ck["state_dict"]); m.to(device).eval()
    return m
