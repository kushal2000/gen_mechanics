"""Train the latent design model (1 Dec 2026) with the EvoDex reference recipe (ICLR submission code,
scripts/embed/train_space_ae_lat_32/main.py + model/space_ae.py): SPaCE loss (NT-Xent tau 0.5 + 1.0 x token CE, recon on
the clean view A, no latent noise, no label smoothing), AdamW lr 1e-3 wd 1e-6, linear warmup 5 epochs then cosine to 0
(stepped per epoch), grad clip 10, bf16 autocast, 50 epochs. Their batch is 200 per GPU on 8 GPUs (NT-Xent negatives per
GPU; DDP averages the 8 gradients): here ONE GPU with 200-design micro-batches (the same in-batch negatives) and 8-step
gradient accumulation, i.e. the same per-step effective batch of 1,600.

    .venv_isaacsim/bin/python experiments/01dec_evodex/latent/train_latent.py --data debug_outputs/coevolve/evodex/latent/designs_200k.npz \
        --out debug_outputs/coevolve/evodex/latent/space_200k
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE)]
import tokens as T  # noqa: E402
from augment import augment  # noqa: E402
from evodex_ref.space_step import lr_lambda, space_loss  # noqa: E402
from latent_model import LatentDesignModel, save  # noqa: E402


class Pairs(torch.utils.data.Dataset):
    def __init__(self, toks: np.ndarray, seed: int = 0):
        self.toks = toks; self.seed = seed; self.epoch = 0

    def __len__(self):
        return len(self.toks)

    def __getitem__(self, i):
        a = self.toks[i]
        rng = np.random.default_rng([self.seed, self.epoch, int(i)])
        b = T.pad(T.encode(augment(T.decode(a[a != T.PAD]), rng), clip=True))
        return torch.from_numpy(a.astype(np.int64)), torch.from_numpy(b.astype(np.int64))


def valid_design(d: dict) -> bool:
    from hand_sampler.grammar import v3
    if v3.VARIANT != "v10":                          # 1 Dec fix: unconfigured, v3.valid checks the v3 rules (0% valid)
        v3.configure("v10")
    try:
        return bool(v3.valid(v3.hand_from_dict(d)))
    except Exception:
        return False


@torch.no_grad()
def evaluate(model, hold: np.ndarray, dev, n_decode: int = 128, seed: int = 1) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    A = torch.from_numpy(hold.astype(np.int64)).to(dev)
    B = torch.from_numpy(np.stack([T.pad(T.encode(augment(T.decode(a[a != T.PAD]), rng), clip=True)) for a in hold]).astype(np.int64)).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        za = torch.cat([model.embed(A[k:k + 500]) for k in range(0, len(A), 500)]).float()
        zb = torch.cat([model.embed(B[k:k + 500]) for k in range(0, len(B), 500)]).float()
    recall1 = float((zb @ za.T).argmax(1).eq(torch.arange(len(za), device=dev)).float().mean())
    pos_cos = float((za * zb).sum(1).mean())
    idx = rng.choice(len(hold), size=min(n_decode, len(hold)), replace=False)
    out = {"recall@1": recall1, "pos_cos": pos_cos}
    for name, z in (("recon", za[idx]),
                    ("random_sphere", torch.nn.functional.normalize(torch.randn(n_decode, za.shape[1], device=dev), dim=-1)),
                    ("perturb_0.25", torch.nn.functional.normalize(za[idx] + 0.25 * torch.randn_like(za[idx]), dim=-1))):
        toks = model.decode_tokens(z)
        designs = []
        for t in toks:
            try:
                designs.append(T.decode(t))
            except ValueError:
                designs.append(None)
        out[f"{name}/parsed"] = float(np.mean([d is not None for d in designs]))
        out[f"{name}/valid"] = float(np.mean([d is not None and valid_design(d) for d in designs]))
        out[f"{name}/unique"] = len({json.dumps(d, sort_keys=True) for d in designs if d is not None}) / max(1, len(designs))
        if name == "recon":
            tgt = [hold[i][hold[i] != T.PAD] for i in idx]
            out["recon/exact_design"] = float(np.mean([d is not None and T.canonical(d) == T.canonical(T.decode(g)) for d, g in zip(designs, tgt)]))
            acc = [np.mean([x == y for x, y in zip(t[:len(g)], g)]) if len(t) else 0.0 for t, g in zip(toks, tgt)]
            out["recon/token_acc"] = float(np.mean(acc))
            out["recon/same_fingers"] = float(np.mean([d is not None and len(d["fingers"]) == len(T.decode(g)["fingers"]) for d, g in zip(designs, tgt)]))
            out["recon/same_joint_counts"] = float(np.mean([d is not None and [len(f["joints"]) for f in d["fingers"]] == [len(f["joints"]) for f in T.decode(g)["fingers"]] for d, g in zip(designs, tgt)]))
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--micro", type=int, default=200); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-6); ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--clip", type=float, default=10.0); ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--recon", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.0); ap.add_argument("--smoothing", type=float, default=0.0)
    ap.add_argument("--holdout", type=int, default=2000); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=5); ap.add_argument("--max-micro-per-epoch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); dev = torch.device("cuda")
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=True)
    data = np.load(REPO / a.data)["tokens"]
    perm = np.random.default_rng(a.seed).permutation(len(data))
    hold, train = data[perm[: a.holdout]], data[perm[a.holdout:]]
    np.save(out / "holdout_tokens.npy", hold)
    ds = Pairs(train, a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.micro, shuffle=True, drop_last=True, num_workers=a.workers, persistent_workers=False)
    model = LatentDesignModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_lambda(e, a.warmup, a.epochs))
    print(f"[latent] {len(train)} train / {len(hold)} holdout designs; params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M; "
          f"micro {a.micro} x accum {a.accum}; {a.epochs} epochs", flush=True)
    log = open(out / "train_log.jsonl", "a"); t0 = time.time()
    for ep in range(a.epochs):
        ds.epoch = ep; model.train(); stats = []; opt.zero_grad(set_to_none=True)
        for k, (ta, tb) in enumerate(dl):
            if a.max_micro_per_epoch and k >= a.max_micro_per_epoch:
                break
            ta, tb = ta.to(dev, non_blocking=True), tb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, comps = space_loss(model, ta, tb, a.tau, a.recon, a.noise, a.smoothing, training=True)
            (loss / a.accum).backward(); stats.append(comps)
            if (k + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step(); opt.zero_grad(set_to_none=True)
        sched.step()
        rec = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60,
               **{k: float(np.mean([s[k] for s in stats])) for k in stats[0]}}
        if (ep + 1) % a.eval_every == 0 or ep == a.epochs - 1:
            rec.update(evaluate(model, hold, dev))
            save(model, out / "model.pt", {"epoch": ep, "eval": rec})
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("[latent] " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
    save(model, out / "model.pt", {"epoch": a.epochs - 1, "eval": rec, "args": vars(a)})
    print(f"[latent] done in {(time.time() - t0) / 60:.1f} min -> {out / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
