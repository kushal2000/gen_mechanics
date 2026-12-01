"""EvoDex-style greedy evolution driver (1 Dec 2026), the v15 comparison arm with NO shared policy and NO MAP-Elites:
every generation trains each of its designs from scratch with its own MLP (train_ensemble.py, batched over `designs_per_gpu`
designs per GPU), scores it, adds it to a hall of fame of every design ever evaluated, and breeds the next generation from
the top `parents` designs of that hall of fame ((mu + lambda), elitist: an elite is never retrained, its score stands).

Same design space as v15/evo_xsec: grammar v10 (hand_sampler/grammar/v3, configure("v10")), gen 0 drawn from v15's seeds
(debug_outputs/coevolve/v15/seeds_evo) stratified over fingers x spread (niches_v15 cells), children by v3_ops.mutate (one
operator, the same operators v15 uses), valid under the seed rules and never a design already evaluated.

Fitness (stated): goals per episode over the last 25% of the design's training episodes (the env's design-stats dumps, the
window v15's labels use) + 1e-3 x (its mean per-episode keypoint reward in that window / the generation's largest, clipped to
[0, 1]) -- a tie-break below one goal in a thousand episodes, so selection is not random while every design scores ~0 goals.

    python experiments/01dec_evodex/evodex.py init --run debug_outputs/coevolve/evodex/<run> [--gpus 4 --designs-per-gpu 8]
    python experiments/01dec_evodex/evodex.py trained --run <run>          # after a generation's training: fitness, hall of fame
    python experiments/01dec_evodex/evodex.py next --run <run>             # breed + build the next generation
One SLURM job per generation: experiments/01dec_evodex/evodex.sub.

LATENT CMA-ES search (1 Dec 2026, the user: "Let's do faithful"): `init --search latent_cmaes --latent-model <model.pt>`
replaces the greedy breeding with EvoDex's own search -- CMA-ES (popsize 32, sigma0 0.25) in a 32-d unit-sphere latent of a
pretrained, fixed contrastive design model, decoded with a grammar-masked autoregressive decoder; rejected designs get the
sentinel fitness and are not trained (experiments/01dec_evodex/latent/search.py). The default search stays greedy; the
greedy `trained` / `next` paths are unchanged."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/30nov_v15_seed")]
from hand_sampler.grammar import v3 as _v3  # noqa: E402
_v3.configure("v10")
SEEDS = "debug_outputs/coevolve/v15/seeds_evo"
FIT_WINDOW = 0.25
TIE = 1e-3


def gen_dir(run: Path, g: int) -> Path:
    return run / f"gen_{g:04d}"


def load(p: Path):
    return json.loads(p.read_text())


def save(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp"); tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(p)


def key_of(design: dict) -> str:
    return json.dumps(design, sort_keys=True)


def write_manifests(run: Path, g: int, hands: list[dict], cfg: dict, grid: dict) -> None:
    """Split the generation's designs over the GPUs: p<r>_manifest.json with designs_per_gpu each."""
    gd = gen_dir(run, g); gd.mkdir(parents=True, exist_ok=True)
    k = cfg["designs_per_gpu"]
    assert len(hands) == k * cfg["gpus"], (len(hands), k, cfg["gpus"])
    for r in range(cfg["gpus"]):
        save(gd / f"p{r}_manifest.json", {"generation": g, "grid": grid, "hands": hands[r * k:(r + 1) * k]})


ENV_QUANTUM = 64                                                # envs per design are a multiple of this


def gpu_env_split(n_designs: int, gpu_envs: int) -> int:
    """envs per design when a GPU's full env budget is split evenly over its designs (rounded down to ENV_QUANTUM)"""
    return max(ENV_QUANTUM, (gpu_envs // max(1, n_designs)) // ENV_QUANTUM * ENV_QUANTUM)


def write_manifests_var(run: Path, g: int, per_gpu: list[list[dict]], grid: dict, cfg: dict | None = None) -> None:
    """latent mode: each GPU process gets its own list of designs. Budget matching (1 Dec, the user: "Match total steps by
    increasing budget after rejection"): every GPU keeps its full env budget (designs_per_gpu x envs_per_design, 16,384)
    split evenly over its designs, so a generation spends ~ the same env steps (~1.024B) however many samples were
    rejected; each design's PPO batch (its whole rollout, 1 minibatch) grows accordingly."""
    gd = gen_dir(run, g); gd.mkdir(parents=True, exist_ok=True)
    gpu_envs = (cfg or {}).get("designs_per_gpu", 8) * (cfg or {}).get("envs_per_design", 2048)
    for r, hands in enumerate(per_gpu):
        save(gd / f"p{r}_manifest.json", {"generation": g, "grid": grid, "hands": hands,
                                          "envs_per_design": gpu_env_split(len(hands), gpu_envs)})


def _latent_propose(run: Path, cfg: dict, es, g: int, fame: dict, grid: dict, S: dict) -> int:
    """propose generation g; a generation with no trainable design is told its sentinels at once (no training, as the
    reference loop) and the next one is proposed. Returns the generation that will be trained."""
    sys.path.insert(0, str(REPO / "experiments/01dec_evodex/latent"))
    import search as ls
    g_first = g
    while True:
        if g - g_first >= 20:
            raise SystemExit(f"[evodex] 20 consecutive generations without a single valid design (from gen {g_first}): "
                             "the latent model decodes nothing buildable; check it before burning more generations")
        out = ls.propose(run, cfg, es, g, fame, grid, write_manifests_var)
        n_ok = sum(c["status"] == "ok" for c in out["cands"]); n_u = sum(c["duplicate_of"] is None for c in out["cands"])
        print(f"[evodex] gen {g}: {n_ok}/{len(out['cands'])} samples decode to a valid design, {len(out['hands'])} unique trainable "
              f"({n_u} unique decodes; {out['seconds']:.0f} s)", flush=True)
        if out["hands"]:
            return g
        es.tell(list(out["X"]), [-ls.INVALID_FITNESS] * len(out["X"]))
        S["history"].append({"generation": g, "trained": False, "note": "no valid design: all sentinels", "cma_sigma": float(es.sigma)})
        gd = gen_dir(run, g); gd.mkdir(parents=True, exist_ok=True)
        (gd / "candidates.json").write_text(json.dumps(out["cands"]))
        g += 1


def _latent_init(a) -> None:
    sys.path.insert(0, str(REPO / "experiments/01dec_evodex/latent"))
    import search as ls
    run = Path(a.run)
    if (run / "state.json").exists():
        raise SystemExit(f"{run} already initialised")
    run.mkdir(parents=True, exist_ok=True)
    cfg = {"gpus": a.gpus, "designs_per_gpu": a.designs_per_gpu, "designs_per_gen": a.gpus * a.designs_per_gpu,
           "envs_per_design": a.envs_per_design, "updates": a.updates, "horizon": a.horizon, "parents": a.parents,
           "seed": a.seed, "seeds": a.seeds, "fitness": f"goals/ep over the last {FIT_WINDOW:.0%} + {TIE} x normalised keypoint reward",
           "steps_per_design": a.envs_per_design * a.updates * a.horizon,
           "search": "latent_cmaes", "latent_model": a.latent_model, "latent_dim": 32, "sigma0": a.sigma0,
           "popsize": a.gpus * a.designs_per_gpu, "cma_seed": a.cma_seed,
           "invalid_fitness": ls.INVALID_FITNESS}
    save(run / "config.json", cfg)
    es = ls.make_es(cfg); fame = {}; S = {"generation": 0, "trained": False, "history": []}
    grid = load(REPO / a.seeds / "manifest.json")["grid"]
    g = _latent_propose(run, cfg, es, 0, fame, grid, S)
    ls.save_es(run, es, g)
    save(run / "hall_of_fame.json", fame)
    S["generation"] = g; save(run / "state.json", S)
    print(f"[evodex] {run.name}: latent CMA-ES (popsize {cfg['popsize']}, sigma0 {cfg['sigma0']}, model {a.latent_model}); "
          f"gen {g} ready; {cfg['gpus']} GPUs, {cfg['envs_per_design']} envs and {cfg['steps_per_design'] / 1e6:.1f}M steps per design", flush=True)


def _latent_next(a) -> None:
    sys.path.insert(0, str(REPO / "experiments/01dec_evodex/latent"))
    import search as ls
    run = Path(a.run); cfg, S, fame = load(run / "config.json"), load(run / "state.json"), load(run / "hall_of_fame.json")
    g = S["generation"]
    if not S["trained"]:
        raise SystemExit(f"gen {g} is not trained yet")
    es, asked = ls.load_es(run)
    assert asked == g, (asked, g)
    gd = gen_dir(run, g)
    fit, cands = ls.fitness_vector(gd, fame)
    X = np.load(gd / "population.npz")["X"]
    es.tell(list(X), [-f for f in fit])
    np.savez(gd / "population.npz", X=X, fitness=np.asarray(fit))
    S["history"][-1].update(cma_sigma=float(es.sigma), samples_valid=int(sum(c["status"] == "ok" for c in cands)),
                            samples=len(cands), fitness_cma_best=float(max(fit)), fitness_cma_mean=float(np.mean(fit)))
    g = _latent_propose(run, cfg, es, g + 1, fame, load(gd / "p0_manifest.json")["grid"], S)
    ls.save_es(run, es, g)
    save(run / "hall_of_fame.json", fame)
    S.update(generation=g, trained=False); save(run / "state.json", S)
    print(f"[evodex] gen {g} ready (CMA sigma {float(es.sigma):.3f})", flush=True)


def init(a) -> None:
    if getattr(a, "search", "greedy") == "latent_cmaes":
        return _latent_init(a)
    import niches_v15 as nv
    run = Path(a.run)
    if (run / "state.json").exists():
        raise SystemExit(f"{run} already initialised")
    run.mkdir(parents=True, exist_ok=True)
    cfg = {"gpus": a.gpus, "designs_per_gpu": a.designs_per_gpu, "designs_per_gen": a.gpus * a.designs_per_gpu,
           "envs_per_design": a.envs_per_design, "updates": a.updates, "horizon": a.horizon, "parents": a.parents,
           "seed": a.seed, "seeds": a.seeds, "fitness": f"goals/ep over the last {FIT_WINDOW:.0%} + {TIE} x normalised keypoint reward",
           "steps_per_design": a.envs_per_design * a.updates * a.horizon}
    seeds = load(REPO / a.seeds / "manifest.json")
    rng = np.random.default_rng(a.seed)
    by = defaultdict(list)                                  # fingers x spread groups of the v15 cells
    for h in seeds["hands"]:
        p = h["niche"].split("_"); by[(p[0], p[2])].append(h)
    groups = sorted(by); picks = []
    while len(picks) < cfg["designs_per_gen"]:              # round-robin over the groups, random within each
        for gk in rng.permutation(len(groups)):
            pool = [h for h in by[groups[gk]] if h not in picks]
            if pool and len(picks) < cfg["designs_per_gen"]:
                picks.append(pool[int(rng.integers(len(pool)))])
    hands = [{"id": h["id"], "spec": h["spec"], "niche": h["niche"]} for h in picks]
    fame = {h["id"]: {"gen": 0, "spec": h["spec"], "niche": h["niche"], "parent": None, "operator": None,
                      "design": load(REPO / h["spec"])["design"]} for h in hands}
    save(run / "config.json", cfg); save(run / "hall_of_fame.json", fame)
    write_manifests(run, 0, hands, cfg, seeds["grid"])
    save(run / "state.json", {"generation": 0, "trained": False, "history": []})
    print(f"[evodex] {run.name}: gen 0 = {len(hands)} seeds over {len({(h['niche'].split('_')[0], h['niche'].split('_')[2]) for h in hands})} "
          f"fingers x spread groups; {cfg['gpus']} GPUs x {cfg['designs_per_gpu']} designs x {cfg['envs_per_design']} envs, "
          f"{cfg['steps_per_design'] / 1e6:.1f}M steps per design", flush=True)


def fitness_of(gd: Path, cfg: dict) -> dict:
    """id -> {goals, kp, episodes, fitness} from every process's design-stats dumps (last FIT_WINDOW of the dumps)."""
    raw = {}
    for r in range(cfg["gpus"]):
        man = load(gd / f"p{r}_manifest.json"); d = gd / f"p{r}" / "design_stats"
        dumps = sorted(d.glob("step_*.npz"))
        if not dumps:
            raise SystemExit(f"no design stats in {d}")
        hoe = np.load(d / "meta.npz")["hand_of_env"].astype(int); names = load(d / "hands.json")
        id_of = {h["spec"]: h["id"] for h in man["hands"]}
        to_id = [id_of.get(n) or id_of.get(str(Path(n).relative_to(REPO)) if Path(n).is_absolute() else n) for n in names]
        win = dumps[-max(1, math.ceil(FIT_WINDOW * len(dumps))):]
        env = np.concatenate([np.load(f)["env"] for f in win]).astype(int)
        goals = np.concatenate([np.load(f)["goals"] for f in win])
        kp = np.concatenate([np.load(f)["reward_keypoint"] for f in win]) if "reward_keypoint" in np.load(win[0]) else np.zeros_like(goals)
        h = hoe[env]
        for k, i in enumerate(to_id):
            m = h == k
            raw[i] = {"goals": float(goals[m].mean()) if m.any() else 0.0, "kp": float(kp[m].mean()) if m.any() else 0.0,
                      "episodes": int(m.sum())}
    kmax = max([v["kp"] for v in raw.values()] + [1e-9])
    for v in raw.values():
        v["fitness"] = v["goals"] + TIE * float(np.clip(v["kp"] / kmax, 0.0, 1.0))
    return raw


def trained(a) -> None:
    run = Path(a.run); cfg, S, fame = load(run / "config.json"), load(run / "state.json"), load(run / "hall_of_fame.json")
    g = S["generation"]; gd = gen_dir(run, g)
    fit = fitness_of(gd, cfg)
    secs = []
    steps_total = 0
    for r in range(cfg["gpus"]):
        s = load(gd / f"p{r}" / "train_summary.json"); secs.append(s["seconds"]); steps_total += int(s.get("env_steps", 0))
        for i in s["designs"]:
            pol = gd / f"p{r}" / "policies" / f"{i}.pt"
            fame[i].update(**fit[i], policy=str(pol.resolve().relative_to(REPO)), trained_gen=g,
                           envs=int(s["envs_per_design"]), env_steps=int(s["envs_per_design"]) * int(s["updates"]) * int(s["horizon"]))
    save(run / "hall_of_fame.json", fame)
    top = sorted((v["fitness"], i) for i, v in fame.items() if "fitness" in v)[::-1][: cfg["parents"]]
    gen_f = [fit[i]["fitness"] for i in fit]
    S["history"].append({"generation": g, "fitness_mean": float(np.mean(gen_f)), "fitness_max": float(np.max(gen_f)),
                         "goals_max": float(max(v["goals"] for v in fit.values())), "train_seconds_max": float(max(secs)),
                         "env_steps_total": steps_total,
                         "hall_of_fame_top": [[i, round(f, 5)] for f, i in top]})
    S["trained"] = True; save(run / "state.json", S)
    save(gd / "summary.json", {"generation": g, "designs": fit, **S["history"][-1]})
    print(f"[evodex] gen {g}: fitness mean {np.mean(gen_f):.4f}, max {np.max(gen_f):.4f} (goals max {S['history'][-1]['goals_max']:.3f}); "
          f"best ever {top[0][1]} {top[0][0]:.4f}; training {max(secs) / 60:.1f} min", flush=True)


def _child(job):
    pid, design, seed, seen = job
    from hand_sampler.grammar import v3, v3_ops
    rng = np.random.default_rng(seed)
    h = v3.hand_from_dict(design)
    for _ in range(50):
        res = v3_ops.mutate(h, rng, tries=3)
        if res is None:
            continue
        c, op, mv = res
        if not v3.valid(c):                                   # the seed rules, not the relaxed mutant priors
            continue
        d = v3.hand_to_dict(c)
        if key_of(d) in seen:
            continue
        return pid, op, d
    return pid, None, None


def _build(job):
    rid, design, out = job
    from hand_sampler.grammar import v3
    import niches_v15 as nv
    hand = v3.hand_from_dict(design)
    row = v3.build(hand, rid, Path(out) / rid)
    sp = Path(row["spec"]); sp = sp.relative_to(REPO) if sp.is_absolute() and sp.is_relative_to(REPO) else sp
    return rid, str(sp), nv.cell(hand)


def next_gen(a) -> None:
    if load(Path(a.run) / "config.json").get("search") == "latent_cmaes":
        return _latent_next(a)
    run = Path(a.run); cfg, S, fame = load(run / "config.json"), load(run / "state.json"), load(run / "hall_of_fame.json")
    g = S["generation"]
    if not S["trained"]:
        raise SystemExit(f"gen {g} is not trained yet")
    t0 = time.time()
    ranked = sorted((v["fitness"], i) for i, v in fame.items() if "fitness" in v)[::-1]
    parents = [i for _, i in ranked[: cfg["parents"]]]
    seen = {key_of(v["design"]) for v in fame.values()}
    n = cfg["designs_per_gen"]; rng = np.random.default_rng(cfg["seed"] * 1_000_003 + g)
    kids, k = [], 0
    with Pool(min(16, n)) as pool:
        while len(kids) < n and k < 20 * n:
            jobs = [(parents[(k + j) % len(parents)], fame[parents[(k + j) % len(parents)]]["design"],
                     int(rng.integers(2 ** 31)), seen) for j in range(n - len(kids))]
            k += len(jobs)
            for pid, op, d in pool.map(_child, jobs):
                if d is not None and key_of(d) not in seen and len(kids) < n:
                    seen.add(key_of(d)); kids.append((pid, op, d))
        if len(kids) < n:
            raise SystemExit(f"only {len(kids)} new children after {k} tries")
        ids = [f"e{g + 1:03d}_{j:02d}" for j in range(n)]
        built = pool.map(_build, [(i, d, str(run / "hands")) for i, (_, _, d) in zip(ids, kids)])
    hands = []
    for (i, spec, cell), (pid, op, d) in zip(built, kids):
        fame[i] = {"gen": g + 1, "spec": spec, "niche": cell, "parent": pid, "operator": op, "design": d}
        hands.append({"id": i, "spec": spec, "niche": cell})
    save(run / "hall_of_fame.json", fame)
    write_manifests(run, g + 1, hands, cfg, load(gen_dir(run, g) / "p0_manifest.json")["grid"])
    S.update(generation=g + 1, trained=False); save(run / "state.json", S)
    print(f"[evodex] gen {g + 1} ready: {n} children of {len(parents)} parents ({time.time() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("init", "trained", "next"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--gpus", type=int, default=4); ap.add_argument("--designs-per-gpu", type=int, default=8)
    ap.add_argument("--envs-per-design", type=int, default=2048); ap.add_argument("--updates", type=int, default=977)
    ap.add_argument("--horizon", type=int, default=16); ap.add_argument("--parents", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seeds", default=SEEDS)
    ap.add_argument("--search", choices=("greedy", "latent_cmaes"), default="greedy")
    ap.add_argument("--latent-model", default="debug_outputs/coevolve/evodex/latent/space_200k/model.pt")
    ap.add_argument("--sigma0", type=float, default=0.25); ap.add_argument("--cma-seed", type=int, default=1,
                    help="numpy seed of the initial mean and pycma's seed (pycma treats 0 as 'random', so not 0)")
    a = ap.parse_args()
    {"init": init, "trained": trained, "next": next_gen}[a.phase](a)


if __name__ == "__main__":
    main()
