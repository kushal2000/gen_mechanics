# EvoDex-style baseline on the v15 design space (1 Dec 2026)

The user's comparison arm: **greedy evolution, one MLP policy per design trained from scratch**, nothing shared between
designs, no MAP-Elites. It's the "EvoDex-style" arm of the 3 Nov protocol (memory `baseline-protocol-50b`), on v15's design
space so that only search and sharing differ from `v15/evo_xsec`. **It is not evaluated for cross-embodiment transfer**
(the user, 1 Dec). Its outputs are design quality: the best designs' own performance, then the protocol's final fine-tune
of the top designs. Every design's final policy is saved for that.

| | |
|---|---|
| design space | grammar v10, v15 cells (`experiments/30nov_v15_seed/niches_v15.py`), v15 seeds (`debug_outputs/coevolve/v15/seeds_evo`), v3_ops mutations (unchanged) |
| environment | v15's exactly: `XSectionOlympicsEnv` (all-fingers rule, 15-25 mm cross-sections), pen repose v2, wrist 0.1 m/s, fixed joint range, EMA (`train_ensemble.env_overrides`) |
| policy | per design: actor MLP [512, 256, 128] ELU on the policy observation, state-independent log-std; **separate** critic MLP of the same shape on the privileged state; ghost joint slots and the locked wrist-rotation dims masked |
| PPO | lr 5e-4 with adaptive KL (target 0.02, x/÷1.5, 1e-6..1e-3), clip 0.2, 5 epochs x 1 minibatch (the design's 32,768-sample rollout), value coef 4 (clipped value loss), entropy 0, bounds loss 1e-4, γ 0.99, λ 0.95, horizon 16, per-design obs / state / value normalisation, per-design grad-norm clip 1.0 |
| batching | `ensemble_ppo.py`: weights stacked [E, in, out], `baddbmm`, one optimiser with a per-design lr; designs share no parameters (cross-design gradient leak measured 0.0) |
| budget | 2,048 envs x 977 updates x 16 steps = **32 M steps per design**; 32 designs per generation (4 GPUs x 8); 49 generations; about 50 B total |
| evolution | gen 0: 32 seeds, round-robin over the 18 fingers x spread groups; then the top 8 of the hall of fame (every design ever evaluated) each make 4 children with one `v3_ops.mutate`; children must pass the seed rules and be new |
| fitness | goals/episode over the last 25% of the design's training episodes (env design-stats dumps, v15's label window) + 1e-3 x (mean per-episode keypoint reward in that window / the generation's max, clipped to [0, 1]) |
| hardware | 4 dedicated GPUs on portal-compute-01 (8x RTX A6000), one independent process per GPU (`evodex.sub`); `--gpus` / `--designs-per-gpu` set at init |

## Files
- `ensemble_ppo.py`: the batched-ensemble agent (pure torch).
- `train_ensemble.py`: one GPU's designs on the v15 env; writes `policies/<id>.pt`, `design_stats/`, `train_summary.json`.
- `evodex.py`: `init` / `trained` (fitness, `hall_of_fame.json`, `gen_XXXX/summary.json`) / `next` (breed, build, manifests).
- `evodex.sub`: one generation per SLURM job; resubmits itself until `MAX_GEN` (49).

## Measured (1 Dec, local smoke tests on an RTX 6000 Ada shared with other jobs)
- **Unit test (CPU, fake bandit env):** every design learns its own target; masked dims stay 0; cross-design gradient
  leak 0.0.
- **Isaac, 4 designs x 256 envs x 20 updates:** per-design lr adapts (1e-6 .. 6.7e-4), KL 0.01-0.05, value loss
  0.84 -> 0.06-0.1. `trained` / `next` produce a valid gen 1 (4 new children by 4 operators); the children train;
  policies reload.
- **Full per-GPU load, 8 designs x 2,048 envs = 16,384 envs:** about 140k env steps/s steady (138k over 30 updates
  incl. warm-up); the process peaks at about 24 GB; startup about 4 min.
- **Projection:** 8 x 32 M = 256 M steps per GPU per generation is about 31 min of training on Ada. On the A6000s
  (Ampere, older) expect roughly 1.5-2x slower, i.e. 45-60 min, plus about 5 min startup and driver: about 50-65 min
  per generation, about 41-53 h for 49 generations. Not yet measured on compute-01.

## Launch
Run one generation first (MAX_GEN=1) to check compute-01; the other subs exclude that node.
```
python experiments/01dec_evodex/evodex.py init --run debug_outputs/coevolve/evodex/greedy_v15 --gpus 4 --designs-per-gpu 8
sbatch --job-name=EVODEX_greedy_v15 --export=ALL,RUN=debug_outputs/coevolve/evodex/greedy_v15 experiments/01dec_evodex/evodex.sub
```
wandb project `evodex_v15`, a group per run, one wandb run per GPU process per generation (per-design reward / KL / lr / std).

## Latent CMA-ES search (faithful EvoDex, 1 Dec 2026)

The user: "Let's do faithful". `evodex.py init --search latent_cmaes` replaces greedy breeding with EvoDex's own search:
CMA-ES in the 32-d sphere latent of a fixed, pretrained contrastive design model with a grammar-masked autoregressive
decoder. Greedy stays the default; its `trained` / `next` paths are unchanged.

**Code.** All of it is in `latent/`:

| File | Role | Origin |
|---|---|---|
| `tokens.py` | our grammar-v10 tokeniser + `GrammarMask` | ours |
| `make_dataset.py` | 200k designs from our generator | ours |
| `augment.py` | the view-B augmentations, mapped to our parameters | ours |
| `latent_model.py` | our token encoder + the SPaCE decoder and projection from `space.py` | ours |
| `space.py` | SPaCE components written from the paper: sphere projection, memory-token AR decoder, grammar-masked decode, NT-Xent + token CE loss, lr schedule | ours |
| `train_latent.py` | the paper's training recipe | ours |
| `search.py` | the paper's CMA-ES loop mechanics + our checks, builder and trainer | ours |
| `test_latent.py`, `check_space.py` | tests; `check_space.py` compared `space.py` with the reference implementation (needs that code; historical) | ours |
| `_vendor/cma` | pycma 4.0.0, vendored with its BSD-3 licence (`_vendor/cma/LICENSE`) | third-party, BSD-3 |

**Self-contained (1 Dec 2026).** This folder runs with nothing outside the repo: no EvoDex code is needed or included.
The first latent model was trained against the EvoDex ICLR submission code (no licence; kept off this public repo);
`space.py` replaced it and reproduces it exactly on that checkpoint (`check_space.py`: identical decoder logits, greedy
and sampled decodes, losses and lr schedule), so `debug_outputs/coevolve/evodex/latent/space_200k/model.pt` loads
unchanged. Collaborators: `make_dataset.py` -> `train_latent.py` (or `run_pipeline.sh`) -> `evodex.py init --search
latent_cmaes` -> `evodex.sub`, as below.
Not in git (run outputs, regenerated by the scripts): the 200k-design dataset and the trained latent model
(`debug_outputs/coevolve/evodex/latent/`, model.pt is 70 MB; `run_pipeline.sh` rebuilds both, about 1.5 h on one GPU) and
the v15 seeds (`experiments/30nov_v15_seed/make_seed_v15.py`). On the cluster they are under /share/portal/kk837/gen_mechanics.

**Launch** (4 GPUs on compute-01, 1 CPU, 96 GB per the user):

    .venv_isaacsim/bin/python experiments/01dec_evodex/evodex.py init --run debug_outputs/coevolve/evodex/latent_v15 \
        --gpus 4 --designs-per-gpu 8 --search latent_cmaes --latent-model debug_outputs/coevolve/evodex/latent/space_200k/model.pt
    sbatch --job-name=EVODEX_latent_v15 --export=ALL,RUN=debug_outputs/coevolve/evodex/latent_v15,MAX_GEN=50 experiments/01dec_evodex/evodex.sub

MAX_GEN 50 matches the reference's `generations`.

**Budget matching** (1 Dec 2026; the user: "Match total steps by increasing budget after rejection"):
- **Rule:** rejected CMA-ES samples are not trained. The valid designs are spread evenly over the 4 GPUs, and each GPU
  keeps its full 8 x 2,048 = 16,384 envs, split evenly over its designs (rounded down to multiples of 64;
  `evodex.gpu_env_split`). 977 updates x horizon 16 are unchanged.
- **Effect:** every generation spends 98.4-100% of 32 x 32M = 1.0245B env steps (verified for 1-32 valid designs), at
  unchanged wall-clock.
- **Deviation:** a design trained with more than 2,048 envs gets a proportionally larger PPO batch (its whole rollout,
  1 minibatch), forced by matching the budget. EvoDex itself gives each valid design the same fixed budget and simply
  trains fewer designs.
- **Records:** each design's envs and env steps are in hall_of_fame.json; each generation's `env_steps_total` is in
  state.json.
- **Rare case:** with fewer than 4 valid designs, a design is repeated so no GPU idles.
