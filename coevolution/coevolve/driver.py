"""The general co-evolution driver (17 Dec 2026): v16's MAP-Elites co-design loop (experiments/01dec_v16/coevolve_v16.py,
the run debug_outputs/coevolve/v16/evo_shell_motor = "ours"), promoted out of experiments/ and parameterised by the run's
config.json. Every default reproduces evo_shell_motor; the old experiments/01dec_v16 files stay as they were.

What a run's config sets (``init`` writes it; ``run_gen.sh`` and the phases below read it):
  designs   seeds (gen-0 archive + training sample), cells (feasible niche list), niche_module (cell(hand) -> name),
            grammar (hand_sampler.grammar.v3.configure), per_cell, max_new_per_cell, train (designs per generation)
  search    k (rounds per generation; 0 = House of Dextra), label (goals | lp), lp_window, child_margin_std,
            anchor_fraction, rule (none | global), seed
  training  tasks, pen_shape, obs_list, state_list, agent (an entry point of coevolution/coevolve/train.py: the v16
            symmetric transformer, or the asymmetric-critic YAMLs), env_extra / agent_extra (further Hydra overrides,
            e.g. the SimToolReal sensing DR, env.dr.*), gpus, envs_per_gpu, epochs_per_gen, global_minibatch,
            expl_reward_coef_scale, wrist_max_speed_lin, allf_*, train_seed
  slurm     job_name, max_gen, mem_gb, cpus, exclude, hold (submit the next generation held, for a slot scheduler),
            wandb_project
  init_from optional: {"run", "gen", "checkpoint"} -- gen 0 is that run's generation-`gen` archive and training sample,
            and training starts from its policy with a FRESH critic (coevolution/coevolve/fresh_critic.py)

    python -m coevolution.coevolve.driver init --run <dir> [options]          # see --help
    python -m coevolution.coevolve.driver submit --run <dir>                  # sbatch the next generation
    bash coevolution/coevolve/run_gen.sh                                      # one generation (RUN in the environment)
       = precompute shell caps -> train (train_mgpu.sh) -> `trained` -> `next` -> resubmit until max_gen
    python -m coevolution.coevolve.driver hydra --run <dir>                   # the generation's Hydra overrides

Run folder: config.json state.json designs.json hands/ MAX_GEN (optional override) ; gen_XXXX/{archive.json,
manifest.json (the training sample), labels.json, value_net.pt, policy.pth, train.log, search/round_RR_*}.

v16's own notes (experiments/01dec_v16/coevolve_v16.py) document the history (v3 -> v16) of every rule kept here.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hand_sampler.grammar import v3 as _v3  # noqa: E402

GRAMMAR = "v10"
_v3.configure(GRAMMAR)                       # re-configured from the run's config in main() (forked workers inherit it)
PER_CELL = 16
TRAIN = 4096
LABEL_FRACTION = 0.25
LABEL_INDEX = {"goals": 0, "lp": 2}       # which labels.json entry the search ranks on
NICHE_MODULE = "coevolution.coevolve.niches_v16"
CELLS = "debug_outputs/coevolve/v16/feasible_cells.json"
SEEDS = "debug_outputs/coevolve/v16/seeds_evo"
TASK_ID = "GenMech-InHandOlympics-Coevolve-v0"

# v16's training settings (experiments/01dec_v16/coevolve_v16.sub), verbatim.
V16_OBS = ["joint_pos", "joint_vel", "prev_joint_pos", "prev_joint_vel", "prev_action_targets", "joint_origin",
           "joint_axis", "joint_link_vec", "joint_enabled", "keypoints_rel_ee", "keypoints_rel_goal", "object_vel",
           "palm_extents", "task_onehot"]
V16_STATE = V16_OBS + ["object_keypoints_rel_joint", "palm_keypoints", "ee_pos", "ee_rot", "ee_vel", "object_rot",
                       "fingertip_pos_rel_palm", "closest_keypoint_max_dist", "closest_fingertip_dist", "progress",
                       "successes", "reward"]
V16_NET = ("agent.params.network.token_mode=finger agent.params.network.d_model=128 agent.params.network.n_layers=2 "
           "agent.params.network.n_heads=4 agent.params.network.ff_mult=4 agent.params.network.decoder_units=[256] "
           "agent.params.network.arm_head_units=[1024,512] agent.params.network.value_head_units=[512,256] "
           "agent.params.network.compile_net=true agent.params.network.affine_norm=false "
           "agent.params.network.packed_tokens=true agent.params.network.mask_ghost_actions=true "
           "agent.params.network.masked_arm_dims=[3,4,5]")
AGENT_SYM = "rl_games_joint_transformer_cfg_entry_point"


def hydra_overrides(cfg: dict) -> str:
    """The Hydra overrides of one generation's training (EXTRA_HYDRA of train_mgpu.sh): v16's ENV + NET + LEARN, the
    run's obs / state lists, then env_extra and agent_extra (applied last, so they win)."""
    obs = "[" + ",".join(cfg.get("obs_list", V16_OBS)) + "]"
    state = "[" + ",".join(cfg.get("state_list", V16_STATE)) + "]"
    env = (f"env.goal.first_goal_tolerance=0.03 env.pen_repose.random_first_goal=True env.pen_repose.goal_sampling=uniform "
           f"env.action.wrist_max_speed_ang=0.0 env.action.wrist_max_speed_lin={cfg.get('wrist_max_speed_lin', 0.1)} "
           f"env.action.finger_target=home env.action.use_action_delay=False env.reset.table_safe=True "
           f"env.obs.obs_list={obs} env.obs.state_list={state} env.log.group_stats=True env.log.design_stats=True "
           f"env.obs.fixed_joint_range_deg=[-30.0,90.0] env.action.fixed_finger_range_deg=[-30.0,90.0]")
    learn = (f"agent.params.config.rollout_autocast=true agent.params.config.minibatch_size=16384 "
             f"agent.params.config.mini_epochs=2 "
             f"agent.params.config.expl_reward_coef_scale={cfg.get('expl_reward_coef_scale', 0.001)} "
             f"agent.params.config.save_best_after=1000000000")
    if cfg.get("agent", AGENT_SYM) != AGENT_SYM:          # the critic's minibatch, per rank, as the actor's
        gpus = int(cfg.get("gpus", 2))
        learn += f" agent.params.config.central_value_config.minibatch_size={int(cfg.get('global_minibatch', 32768)) // gpus}"
    parts = [env, cfg.get("net", V16_NET), learn, cfg.get("env_extra", ""), cfg.get("agent_extra", "")]
    toks = " ".join(p for p in parts if p).split()
    last = {t.split("=", 1)[0]: i for i, t in enumerate(toks)}        # a key set twice: the later value only
    return " ".join(t for i, t in enumerate(toks) if last[t.split("=", 1)[0]] == i)


def log_group(cell: str) -> str:
    """v15e (1 Dec 2026): the training manifest's "niche" is what the env groups its logging and its wandb pose viewers
    by (isaacsimenvs/common/robots/multi_hand.manifest_groups); one viewer wrapper per group nests 969 deep over the
    full cells and overflowed Python's recursion limit on the first reset (gen 0's first launch). So the manifest carries
    a coarse group, fingers x spread (<= 19, e.g. f5_s60), as "niche" and the full cell as "cell"; the driver's own
    bookkeeping (designs.json, archive.json) keeps the full cells."""
    p = cell.split("_")
    return f"{p[0]}_{p[2]}"


def drop_motors(cell: str | None) -> str | None:
    """v11: the v3 cell name without its motor bin (f5_m14-17_spread0-120_kn1dof_mid -> f5_spread0-120_kn1dof_mid)."""
    if cell is None:
        return None
    p = cell.split("_")
    return "_".join([p[0]] + p[2:])


def gen_dir(run: Path, g: int) -> Path:
    return run / f"gen_{g:04d}"


def load(run: Path, name: str):
    return json.loads((run / name).read_text())


def save(run: Path, name: str, obj) -> None:
    tmp = run / f".{name}.tmp"
    tmp.write_text(json.dumps(obj))
    tmp.replace(run / name)


def key_of(design: dict) -> str:
    return json.dumps(design, sort_keys=True)


def stratified(archive: dict, pred: dict, total: int, rng) -> list[str]:
    """`total` ids, an equal share from every non-empty cell (the remainder one by one, cells in random order); within
    a cell the top by prediction."""
    cells = sorted(c for c, v in archive.items() if v)
    quota = {c: 0 for c in cells}
    left = min(total, sum(len(archive[c]) for c in cells))
    while left > 0:
        moved = False
        for c in rng.permutation(cells):
            if left == 0:
                break
            if quota[c] < len(archive[c]):
                quota[c] += 1
                left -= 1
                moved = True
        if not moved:
            break
    out = []
    for c in cells:
        out += sorted(archive[c], key=lambda i: -pred.get(i, 0.0))[:quota[c]]
    return out


def init(args) -> None:
    run = Path(args.run)
    if (run / "state.json").exists():
        raise SystemExit(f"{run} already initialised")
    gd = gen_dir(run, 0)
    cfg = {"k": args.k, "rule": args.rule, "seeds": args.seeds, "seed": args.seed, "per_cell": args.per_cell,
           "train": TRAIN, "label_fraction": LABEL_FRACTION, "cells": args.cells, "niche_module": args.niche_module,
           "grammar": args.grammar, "expl_reward_coef_scale": args.expl_scale, "anchor_fraction": args.anchor_fraction,
           "child_margin_std": args.child_margin_std, "max_new_per_cell": args.max_new_per_cell,
           "cell_regex": args.cell_regex, "label": args.label, "lp_window": args.lp_window,
           "wrist_max_speed_lin": args.wrist_max_speed_lin, "allf_on": int(args.allf_on), "allf_dist": args.allf_dist,
           "allf_window": args.allf_window, "gpus": args.gpus,
           "envs_per_gpu": args.envs_per_gpu if args.envs_per_gpu else args.total_envs // args.gpus,
           "epochs_per_gen": args.epochs_per_gen, "global_minibatch": args.global_minibatch,
           "tasks": args.tasks.split(","), "pen_shape": args.pen_shape,
           "obs_list": args.obs_list.split(",") if args.obs_list else V16_OBS,
           "state_list": args.state_list.split(",") if args.state_list else V16_STATE,
           "agent": args.agent, "env_extra": args.env_extra, "agent_extra": args.agent_extra,
           "train_seed": args.train_seed, "job_name": args.job_name or f"CO_{run.name}", "max_gen": args.max_gen,
           "mem_gb": args.mem_gb, "cpus": args.cpus, "exclude": args.exclude, "hold": bool(args.hold),
           "wandb_project": args.wandb_project, "wandb": int(args.wandb)}
    if cfg["envs_per_gpu"] * cfg["gpus"] % 6 or cfg["global_minibatch"] % cfg["gpus"]:
        raise SystemExit("envs per GPU must split into 6 SAPG blocks and the minibatch over the GPUs")
    if args.init_from:
        # Seed from a previous run (17 Dec 2026, thread 2's fine-tuning): its generation-G archive, training sample and
        # design registry, and its gen-G policy with a fresh critic.
        src = Path(args.init_from)
        sS = load(src, "state.json")
        g = args.init_gen if args.init_gen is not None else (sS["generation"] if sS["trained"] else sS["generation"] - 1)
        sg = gen_dir(src, g)
        ck = Path(args.init_checkpoint) if args.init_checkpoint else sg / "policy.pth"
        if not ck.exists():
            raise SystemExit(f"no checkpoint {ck} (generation {g} of {src} is not trained?)")
        gd.mkdir(parents=True)
        shutil.copy(sg / "archive.json", gd / "archive.json")
        man = json.loads((sg / "manifest.json").read_text())
        (gd / "manifest.json").write_text(json.dumps({**man, "generation": 0, "init_from": [str(src), g]}))
        save(run, "designs.json", load(src, "designs.json"))
        from coevolution.coevolve.fresh_critic import fresh_critic
        reset = fresh_critic(str(ck), str(gd / "init_policy.pth"))
        print(f"[coevolve] {run.name}: gen 0 = {src.name} gen {g} ({len(man['hands'])} trained designs); policy {ck} "
              f"with a fresh critic ({', '.join(reset)})", flush=True)
        cfg["init_from"] = {"run": str(src), "gen": g, "checkpoint": str(ck)}
        cfg["seeds"] = None
        save(run, "config.json", cfg)
        save(run, "state.json", {"generation": 0, "trained": False, "checkpoint": str(gd / "init_policy.pth"),
                                 "train_run": None, "history": []})
        return
    sd = REPO / args.seeds
    allm = json.loads((sd / "manifest.json").read_text())
    train = json.loads((sd / "train_manifest.json").read_text())
    if args.cell_regex:       # targeted map (16 Nov 2026): only the cells matching it, its own stratified training sample
        rx = re.compile(args.cell_regex)
        allm = {**allm, "hands": [h for h in allm["hands"] if rx.search(h["niche"])]}
        by = defaultdict(list)
        for h in allm["hands"]:
            by[h["niche"]].append(h["id"])
        rng0 = np.random.default_rng(args.seed + 11)
        pick = set(stratified(by, {h["id"]: float(rng0.random()) for h in allm["hands"]}, TRAIN, rng0))
        train = {**train, "hands": [h for h in allm["hands"] if h["id"] in pick]}
    gd.mkdir(parents=True)
    reg = {h["id"]: {"design": json.loads((REPO / h["spec"]).read_text())["design"], "niche": h["niche"], "born": 0,
                     "parent": None, "operator": None, "edit": None, "spec": h["spec"]} for h in allm["hands"]}
    archive = defaultdict(list)
    for h in allm["hands"]:
        archive[h["niche"]].append(h["id"])
    (gd / "archive.json").write_text(json.dumps(archive))
    (gd / "manifest.json").write_text(json.dumps({"generation": 0, "grid": train["grid"], "hands": [
        {**h, "niche": log_group(h["niche"]), "cell": h["niche"]} for h in train["hands"]]}))
    save(run, "designs.json", reg)
    cfg["grid"] = train["grid"]
    save(run, "config.json", cfg)
    save(run, "state.json", {"generation": 0, "trained": False, "checkpoint": None, "train_run": None, "history": []})
    print(f"[coevolve] {run.name}: gen 0 = {len(reg)} designs in {len(archive)} cells, training {len(train['hands'])} "
          f"(K {args.k}, rule {args.rule})", flush=True)


def trained(args) -> None:
    run = Path(args.run)
    S = load(run, "state.json")
    S.update({"trained": True, "checkpoint": args.checkpoint, "train_run": args.train_run})
    S.setdefault("train_runs", {})[str(S["generation"])] = args.train_run
    save(run, "state.json", S)


def labels_from_logs(train_run: Path, manifest: dict, lp_window: float = LABEL_FRACTION) -> dict:
    """id -> [goals/ep over the last LABEL_FRACTION of the dumps, its episodes, learning progress (goals/ep over the last
    lp_window minus over the first lp_window; 0.0 when a window has no episode of the design), goals/ep first window]."""
    dirs = sorted(p for p in train_run.rglob("design_stats*") if p.is_dir() and (p / "meta.npz").exists())   # v12: one per rank
    if not dirs:
        raise SystemExit(f"no design_stats under {train_run}")
    hands = json.loads((dirs[0] / "hands.json").read_text())
    tot = {k: np.zeros(len(hands)) for k in ("ep", "gl", "e0", "g0", "e1", "g1")}
    for d in dirs:
        dumps = sorted(d.glob("step_*.npz"))
        if not dumps:
            continue
        hoe = np.load(d / "meta.npz")["hand_of_env"].astype(int)
        hd = json.loads((d / "hands.json").read_text())
        col = np.array([hands.index(h) for h in hd])                 # this rank's hand order -> rank 0's

        def window(fs):
            env = np.concatenate([np.load(f)["env"] for f in fs]).astype(int)
            goals = np.concatenate([np.load(f)["goals"] for f in fs])
            n, g_ = np.bincount(hoe[env], minlength=len(hd)), np.bincount(hoe[env], goals, minlength=len(hd))
            out_n, out_g = np.zeros(len(hands)), np.zeros(len(hands))
            np.add.at(out_n, col, n); np.add.at(out_g, col, g_)
            return out_n, out_g
        a, b = window(dumps[-max(1, math.ceil(LABEL_FRACTION * len(dumps))):]); tot["ep"] += a; tot["gl"] += b
        w = max(1, math.ceil(lp_window * len(dumps)))
        a, b = window(dumps[:w]); tot["e0"] += a; tot["g0"] += b
        a, b = window(dumps[-w:]); tot["e1"] += a; tot["g1"] += b
    ep, gl, e0, g0, e1, g1 = (tot[k] for k in ("ep", "gl", "e0", "g0", "e1", "g1"))
    id_of = {h["spec"]: h["id"] for h in manifest["hands"]}
    out = {}
    for k, s in enumerate(hands):
        if ep[k] > 0 and s in id_of:
            first = float(g0[k] / e0[k]) if e0[k] else float("nan")
            lp = float(g1[k] / e1[k]) - first if (e0[k] and e1[k]) else 0.0
            out[id_of[s]] = [float(gl[k] / ep[k]), int(ep[k]), lp, first]
    return out


def _children(job):
    """Every operator applied once to one parent: [(operator, design, move)]."""
    pid, design, seed = job
    from hand_sampler.grammar import v3, v3_ops
    rng = np.random.default_rng(seed)
    h = v3.hand_from_dict(design)
    out = []
    for op in v3_ops.OPERATORS:
        res = v3_ops.apply_operator(h, op.name, rng)
        if res is not None:
            out.append((op.name, v3.hand_to_dict(res[0]), list(res[1]) if isinstance(res[1], tuple) else res[1]))
    return pid, out


def _cell(job):
    design, niche_module, grammar = job
    import importlib
    from hand_sampler.grammar import v3
    v3.configure(grammar)
    return importlib.import_module(niche_module).cell(v3.hand_from_dict(design))


XSEC_WIDTHS = (15.0, 17.0, 19.0, 21.0, 23.0, 25.0)


def _xsec_cap(spec_path: str):
    """The widest square finger (mm) at which the design still passes v3.clear -- the same rule and cache file
    (xsection_wmax.json next to the spec) as experiments/30nov_v15/xsection_env._wmax."""
    from hand_sampler.grammar import hand as gh, v3
    cache = Path(spec_path).with_name("xsection_wmax.json")
    if cache.exists():
        return
    d = json.loads(Path(spec_path).read_text())["design"]
    h = v3.hand_from_dict(d if isinstance(d, dict) else json.loads(d))
    best = min(XSEC_WIDTHS)
    for w in sorted(XSEC_WIDTHS, reverse=True):
        if w <= 20 or v3.clear(gh.Hand(fingers=tuple(v3.as_v3(f, width=int(round(w))) for f in h.fingers))):
            best = w
            break
    cache.write_text(json.dumps({"wmax_mm": best, "widths_tested": list(XSEC_WIDTHS)}))


def precompute_xsec(manifest_path: Path, workers: int = 12) -> int:
    """1 Dec 2026: cache every training design's cross-section width cap here, on CPU, so the training process never
    forks a Pool after CUDA init (that crashed v15 gen 6 setup). Returns how many caches were written."""
    man = json.loads(Path(manifest_path).read_text())["hands"]
    todo = [str(REPO / h["spec"]) for h in man if not (REPO / h["spec"]).with_name("xsection_wmax.json").exists()]
    if todo:
        with Pool(workers) as pool:
            pool.map(_xsec_cap, todo, chunksize=8)
    return len(todo)


def _build(job):
    rid, design, out_dir = job
    from hand_sampler.grammar import v3
    row = v3.build(v3.hand_from_dict(design), rid, Path(out_dir) / rid)
    return rid, row["spec"]


def next_gen(args) -> None:
    run = Path(args.run)
    cfg, S, reg = load(run, "config.json"), load(run, "state.json"), load(run, "designs.json")
    g = S["generation"]
    if not S["trained"]:
        raise SystemExit(f"gen {g} is not trained yet")
    t0 = time.time()
    gd, nd = gen_dir(run, g), gen_dir(run, g + 1)
    man = json.loads((gd / "manifest.json").read_text())
    archive = json.loads((gd / "archive.json").read_text())
    lab = labels_from_logs(Path(S["train_run"]), man, float(cfg.get("lp_window", LABEL_FRACTION)))
    (gd / "labels.json").write_text(json.dumps(lab))
    nd.mkdir(parents=True, exist_ok=True)
    hist = {"generation": g, "labels_mean": float(np.mean([v[0] for v in lab.values()])),
            "lp_mean": float(np.mean([v[2] for v in lab.values()])), "label": cfg.get("label", "goals"), "rounds": []}
    if cfg["k"] == 0:
        (nd / "archive.json").write_text(json.dumps(archive))
        (nd / "manifest.json").write_text(json.dumps({**man, "generation": g + 1}))
    else:
        hist.update(search(run, cfg, reg, man, archive, lab, g, nd))
    n_x = precompute_xsec(nd / "manifest.json")
    print(f"[coevolve] {run.name}: cross-section caps precomputed for {n_x} new designs", flush=True)
    S["history"].append({**hist, "propose_s": time.time() - t0})
    S.update({"generation": g + 1, "trained": False, "checkpoint": str(gd / "policy.pth"), "train_run": None})
    save(run, "state.json", S)
    print(f"[coevolve] {run.name}: gen {g + 1} ready ({time.time() - t0:.0f} s)", flush=True)


def search(run: Path, cfg: dict, reg: dict, man: dict, archive: dict, lab: dict, g: int, nd: Path) -> dict:
    import torch
    from coevolution.coevolve import design_value_net as dvn
    from coevolution.evolution import value_tokens_v3
    dvn.finger_tokens = value_tokens_v3.finger_tokens          # value_tokens_v3.install(), for this package's copy
    niches = set(json.loads((REPO / cfg["cells"]).read_text())["cells"])
    if cfg.get("cell_regex"):                            # targeted map: children outside it are off the map
        niches = {c for c in niches if re.search(cfg["cell_regex"], c)}
    gd = gen_dir(run, g)
    sd = gd / "search"
    sd.mkdir(exist_ok=True)
    ids = [h["id"] for h in man["hands"] if h["id"] in lab]
    t = time.time()
    li = LABEL_INDEX[cfg.get("label", "goals")]
    net = dvn.fit_transformer([reg[i]["design"] for i in ids], [lab[i][li] for i in ids], seed=cfg["seed"] + g)
    torch.save(net.net.state_dict(), gd / "value_net.pt")
    fit_s = time.time() - t
    per_cell = int(cfg.get("per_cell", PER_CELL))          # v11: 35 by default
    flat = cfg["rule"] == "global"                       # the no-MAP-Elites ablation: one pool, no per-cell quota
    # child_margin_std (15 Nov 2026): a child displaces an archive member only if predicted better by this many
    # standard deviations of the generation's labels -- v4's archive turned over 100% every generation on the value
    # net's say-so, drifting to designs only the co-adapted policy could use
    margin = float(cfg.get("child_margin_std", 0.0)) * float(np.std([lab[i][li] for i in ids]))
    size = sum(len(v) for v in archive.values())
    members = [i for v in archive.values() for i in v]
    niche_of = {i: reg[i]["niche"] for i in members}
    pred = dict(zip(members, net([reg[i]["design"] for i in members]).tolist()))
    keys = {key_of(r["design"]) for r in reg.values()}
    kids_all, rounds = {}, []
    before = {c: list(v) for c, v in archive.items()}    # the archive as it entered (the rounds edit `work` in place)
    work = archive if not flat else {"all": members}
    for r in range(1, cfg["k"] + 1):
        parents = [i for v in work.values() for i in v]
        seeds = [cfg["seed"] * 1_000_003 + g * 100_003 + r * 10_007 + k for k in range(len(parents))]
        t1 = time.time()
        with Pool(cfg.get("workers", 12)) as pool:
            res = pool.map(_children, [(p, (reg.get(p) or kids_all[p])["design"], s) for p, s in zip(parents, seeds)],
                           chunksize=16)
        mut_s = time.time() - t1
        kids, n_raw, n_dup, off = [], 0, 0, Counter()
        flat_kids = [(p, op, d, mv) for p, cs in res for op, d, mv in cs]
        with Pool(cfg.get("workers", 12)) as pool:
            cells = pool.map(_cell, [(d, cfg.get("niche_module", NICHE_MODULE), cfg.get("grammar", GRAMMAR))
                                       for _, _, d, _ in flat_kids], chunksize=64)
        for (p, op, d, mv), c in zip(flat_kids, cells):
            n_raw += 1
            k = key_of(d)
            if k in keys:
                n_dup += 1
                continue
            if c not in niches:
                off[str(c)] += 1
                continue
            keys.add(k)
            kids.append((p, op, mv, d, c))
        P = net([d for *_, d, _ in kids]).tolist() if kids else []
        cids = []
        for j, ((p, op, mv, d, c), v) in enumerate(zip(kids, P)):
            cid = f"g{g + 1:04d}r{r:02d}_{j:06d}"
            kids_all[cid] = {"design": d, "niche": c, "born": g + 1, "parent": p, "operator": op, "edit": mv,
                             "spec": None}
            pred[cid] = v
            niche_of[cid] = c
            (work["all"] if flat else work.setdefault(c, [])).append(cid)
            cids.append(cid)
        for c in work:                                   # children rank margin below their prediction (child_margin)
            work[c] = sorted(work[c], key=lambda i: -(pred[i] - (margin if i in kids_all else 0.0)))[
                : (size if flat else per_cell)]
        inside = {i for v in work.values() for i in v}
        with gzip.open(sd / f"round_{r:02d}_children.jsonl.gz", "wt") as fh:
            for cid in cids:
                ch = kids_all[cid]
                fh.write(json.dumps({"id": cid, "parent": ch["parent"], "operator": ch["operator"],
                                     "niche": ch["niche"], "pred": pred[cid], "admitted": cid in inside,
                                     "design": ch["design"]}) + "\n")
        if off:
            (sd / f"round_{r:02d}_offmap.json").write_text(json.dumps(off))
        pm = float(np.mean([pred[i] for i in inside]))
        ops_in = Counter(kids_all[i]["operator"] for i in inside if i in kids_all)
        rounds.append({"round": r, "children_raw": n_raw, "duplicates": n_dup, "off_map": sum(off.values()),
                       "children": len(cids), "admitted": sum(c in inside for c in cids), "pred_mean": pm,
                       "occupied_cells": len({niche_of[i] for i in inside}), "admitted_by_operator": dict(ops_in),
                       "mutate_s": mut_s})
        print(f"[coevolve] gen {g} round {r}/{cfg['k']}: {len(cids)} children ({rounds[-1]['admitted']} admitted, "
              f"{n_dup} duplicates, {sum(off.values())} off the map), predicted mean {pm:.3f}, "
              f"{rounds[-1]['occupied_cells']} cells ({mut_s:.0f} s mutating)", flush=True)
    cap = int(cfg.get("max_new_per_cell", 0))
    if cap and not flat:      # turnover cap (15 Nov 2026): per cell at most `cap` new members, the rest stay old ones
        for c in work:
            old = [i for i in before.get(c, []) if i not in kids_all]
            new = [i for i in work[c] if i in kids_all][:cap]
            keep_old = sorted(old, key=lambda i: -pred.get(i, 0.0))[: max(0, per_cell - len(new))]
            if len(new) + len(keep_old) < per_cell:          # a cell short of old members: more new ones fill it
                extra = [i for i in work[c] if i in kids_all and i not in new]
                new += extra[: per_cell - len(new) - len(keep_old)]
            work[c] = sorted(new + keep_old, key=lambda i: -pred.get(i, 0.0))
    final = {i for v in work.values() for i in v}
    by_cell = defaultdict(list)
    for i in final:
        by_cell[niche_of[i]].append(i)
    new = [i for i in final if i not in reg]
    for i in new:
        reg[i] = kids_all[i]
    t2 = time.time()
    with Pool(cfg.get("workers", 12)) as pool:
        for i, spec in pool.map(_build, [(i, reg[i]["design"], str(run / "hands")) for i in new], chunksize=8):
            reg[i]["spec"] = spec
    rng_t = np.random.default_rng(cfg["seed"] * 7919 + g)
    n_anchor = int(round(cfg.get("anchor_fraction", 0.0) * cfg["train"]))
    train = stratified(by_cell, pred, cfg["train"] - n_anchor, rng_t)
    anchors = anchor_sample(reg, set(train), n_anchor, rng_t, cfg.get("cell_regex", "")) if n_anchor else []
    niche_of.update({i: reg[i]["niche"] for i in anchors})
    train = train + anchors
    (nd / "archive.json").write_text(json.dumps({c: sorted(v, key=lambda i: -pred[i]) for c, v in by_cell.items()}))
    (nd / "manifest.json").write_text(json.dumps({"generation": g + 1, "grid": man["grid"], "hands": [
        {"id": i, "spec": reg[i]["spec"], "niche": log_group(niche_of[i]), "cell": niche_of[i]}
        for i in sorted(train, key=lambda i: (niche_of[i], i))]}))
    save(run, "designs.json", reg)
    return {"rounds": rounds, "fit_s": fit_s, "build_s": time.time() - t2, "new_designs": len(new),
            "archive": len(final), "cells": len(by_cell), "train": len(train), "anchors": len(anchors)}


def anchor_sample(reg: dict, exclude: set, n: int, rng, cell_regex: str = "") -> list[str]:
    """n gen-0 seed designs (config anchor_fraction, 15 Nov 2026), an equal share from every cell, at random within a
    cell, none already in the sample: the training sample keeps a fixed share of ordinary hands every generation, so
    the shared policy cannot specialise to the archive's drift (v4's MAP-Elites policy scored 0 on its own gen-0
    designs by gen 48). Anchors are trained and labelled (the value net sees them) but never enter the archive."""
    by = defaultdict(list)
    for i, r in reg.items():
        if (r.get("born", 0) == 0 and r.get("parent") is None and i not in exclude
                and (not cell_regex or re.search(cell_regex, r["niche"]))):
            by[r["niche"]].append(i)
    return stratified(by, {i: float(rng.random()) for v in by.values() for i in v}, n, rng)


def hydra(args) -> None:
    print(hydra_overrides(load(Path(args.run), "config.json")))


def shell_vars(args) -> None:
    """The generation's settings as shell assignments, for run_gen.sh (eval'd there)."""
    run = Path(args.run)
    cfg, S = load(run, "config.json"), load(run, "state.json")
    mg = (run / "MAX_GEN").read_text().strip() if (run / "MAX_GEN").exists() else cfg.get("max_gen", 50)
    v = {"G": S["generation"], "TRAINED": int(S["trained"]), "CKPT": S["checkpoint"] or "-",
         "GPUS": cfg.get("gpus", 2), "ENVS_PER_GPU": cfg.get("envs_per_gpu", 24576 // cfg.get("gpus", 2)),
         "EPOCHS_CFG": cfg.get("epochs_per_gen", 2604), "GLOBAL_MINIBATCH": cfg.get("global_minibatch", 32768),
         "ALLF_ON": cfg.get("allf_on", 1), "ALLF_DIST": cfg.get("allf_dist", 0.02), "ALLF_WINDOW": cfg.get("allf_window", 1.0),
         "TASKS": ",".join(cfg.get("tasks", ["pen_repose"])), "PEN_SHAPE": cfg.get("pen_shape", "box"),
         "AGENT": cfg.get("agent", AGENT_SYM), "TRAIN_SEED": cfg.get("train_seed", 100),
         "JOB_NAME": cfg.get("job_name", f"CO_{run.name}"), "MAXG": mg, "MEM_GB": cfg.get("mem_gb", 160),
         "CPUS": cfg.get("cpus", 16), "EXCLUDE": cfg.get("exclude", "portal-compute-01"), "HOLD": int(cfg.get("hold", False)),
         "WANDB_PROJECT_CFG": cfg.get("wandb_project", "coevolve"), "WANDB_CFG": cfg.get("wandb", 1),
         "EXTRA_HYDRA_CFG": hydra_overrides(cfg)}
    for k, x in v.items():
        print(f"{k}={shlex.quote(str(x))}")


def sbatch_cmd(run: Path, cfg: dict, hold: bool | None = None) -> list[str]:
    g = int(cfg.get("gpus", 2))
    cmd = ["sbatch", f"--job-name={cfg.get('job_name', 'CO_' + run.name)}", "--partition=portal", "--nodes=1",
           "--ntasks=1", f"--cpus-per-task={cfg.get('cpus', 16)}", f"--mem={int(cfg.get('mem_gb', 160)) * 1000}",
           "--time=12:00:00", f"--gres=gpu:{g}",
           f"--output={REPO}/debug_outputs/train_logs/coevolve/%x-%j.log", f"--export=ALL,RUN={run}"]
    if cfg.get("exclude"):
        cmd.append(f"--exclude={cfg['exclude']}")
    if cfg.get("hold", False) if hold is None else hold:
        cmd.append("--hold")
    return cmd + [str(REPO / "coevolution/coevolve/run_gen.sh")]


def submit(args) -> None:
    run = Path(args.run).resolve()
    cmd = sbatch_cmd(run, load(run, "config.json"), hold=True if args.hold else None)
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("init", "trained", "next", "hydra", "shell_vars", "submit"))
    ap.add_argument("--run", required=True)
    # designs + search (defaults: debug_outputs/coevolve/v16/evo_shell_motor)
    ap.add_argument("--seeds", default=SEEDS)
    ap.add_argument("--cells", default=CELLS)
    ap.add_argument("--niche-module", default=NICHE_MODULE)
    ap.add_argument("--grammar", default=GRAMMAR)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rule", choices=("none", "global"), default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expl-scale", type=float, default=0.001)
    ap.add_argument("--cell-regex", default="", help="targeted map: only the cells matching this regex (16 Nov)")
    ap.add_argument("--max-new-per-cell", type=int, default=3)
    ap.add_argument("--child-margin-std", type=float, default=0.0)
    ap.add_argument("--anchor-fraction", type=float, default=0.0)
    ap.add_argument("--label", choices=tuple(LABEL_INDEX), default="goals")
    ap.add_argument("--lp-window", type=float, default=LABEL_FRACTION)
    ap.add_argument("--per-cell", type=int, default=10)
    # training
    ap.add_argument("--tasks", default="pen_repose", help="comma-separated env.task.names")
    ap.add_argument("--pen-shape", default="box")
    ap.add_argument("--obs-list", default="", help="comma-separated actor fields (default: v16's)")
    ap.add_argument("--state-list", default="", help="comma-separated critic fields (default: v16's)")
    ap.add_argument("--agent", default=AGENT_SYM, help="agent entry point of coevolution/coevolve/train.py")
    ap.add_argument("--env-extra", default="", help="further env Hydra overrides (space-separated)")
    ap.add_argument("--agent-extra", default="", help="further agent Hydra overrides (space-separated)")
    ap.add_argument("--wrist-max-speed-lin", type=float, default=0.1)
    ap.add_argument("--allf-on", type=int, default=1)
    ap.add_argument("--allf-dist", type=float, default=0.02)
    ap.add_argument("--allf-window", type=float, default=1.0)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--total-envs", type=int, default=49152, help="v16: 2 x 24,576 (ignored with --envs-per-gpu)")
    ap.add_argument("--envs-per-gpu", type=int, default=0)
    ap.add_argument("--epochs-per-gen", type=int, default=1302)
    ap.add_argument("--global-minibatch", type=int, default=32768, help="v16: 16,384 per rank x 2 ranks")
    ap.add_argument("--train-seed", type=int, default=100)
    # seeding from a previous run
    ap.add_argument("--init-from", default="", help="a previous run dir: gen 0 = its archive + policy, fresh critic")
    ap.add_argument("--init-gen", type=int, default=None, help="its generation (default: its last trained one)")
    ap.add_argument("--init-checkpoint", default="", help="a policy other than <init-from>/gen_G/policy.pth")
    # slurm
    ap.add_argument("--job-name", default="")
    ap.add_argument("--max-gen", type=int, default=50)
    ap.add_argument("--mem-gb", type=int, default=160)
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--exclude", default="portal-compute-01")
    ap.add_argument("--hold", type=int, default=0)
    ap.add_argument("--wandb-project", default="coevolve")
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="submit: print the sbatch command only")
    ap.add_argument("--train-run")
    ap.add_argument("--checkpoint")
    args = ap.parse_args()
    cfgp = Path(args.run) / "config.json"
    if cfgp.exists():
        g = json.loads(cfgp.read_text()).get("grammar", GRAMMAR)
        if g != GRAMMAR:
            _v3.configure(g)
    {"init": init, "trained": trained, "next": next_gen, "hydra": hydra, "shell_vars": shell_vars,
     "submit": submit}[args.phase](args)


if __name__ == "__main__":
    main()
