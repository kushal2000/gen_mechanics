"""Multi-task co-evolution on the v3 grammar: Kushal's v3 driver (experiments/07nov_v3/coevolve_v3.py) with per-task labels,
a design value net with one output per task, and the selection rule as the variable.

    python experiments/07nov_me_grids/coevolve_mo.py fork --run <dir> --from <gen-0 run dir> --rule mean|mtme|mome|lexicase|random|rnd
    python experiments/07nov_me_grids/coevolve_mo.py trained --run <dir> --train-run <dir> --checkpoint <pth>
    python experiments/07nov_me_grids/coevolve_mo.py next --run <dir>

Selection signal: each hand's mean episode RETURN per task (cfg label, default "return"): at 1B steps three of the four
tasks have no goals at all (7 Nov), while return is reliable on all four (split-half 0.83-0.94); goals stay the outcome.
Every run starts from the same trained gen 0 (conflict.sh: the v3 seed archive, 16 per cell, its stratified 4,096 trained
on four tasks). Each iteration: per-task labels from the training logs (each hand's mean goals per task over the last
25% of the iteration) -> the value net (tasks z-scored, missing hand-task labels masked) -> K rounds, each applying
every operator to every member, the children de-duplicated and placed in their v3 cell -> the rule picks the
survivors -> the new members built -> the next 4,096 trained. Predictions are compared in z units (per task), so no
task's goal scale dominates. Rules, every one keeping the same archive size so none trains fewer, better-sampled hands:

  mean      v3's rule: each cell keeps its top 16 by the mean over tasks (the single-objective control)
  mtme      per-task elites (in the spirit of MT-ME): each cell keeps its top 16/T on each task, topped up by the mean
  mome      MOME-style: each cell keeps 16 by non-dominated sorting over the tasks, the last front cut by crowding
            distance (NSGA-II inside the cell)
  lexicase  no cells: one population of the same total size, chosen by epsilon-lexicase over the tasks without
            replacement (epsilon = the median absolute deviation of each task's predictions over the pool); children
            off the cell map are dropped, as for the grids
Labels (--label): return; goals; progress, the residual of a hand's return this iteration on its return the previous
one (only hands trained in both, so it needs a capped archive); progress_within, the same residual of the last
LABEL_FRACTION of this iteration on its first LABEL_FRACTION, so every trained hand has one and no cap is needed.
--train-label decouples the two uses of the label: the archive keeps hands by --label, and a second value net fit on
--train-label picks the training sample, drawn from the whole archive without replacement with probability proportional
to 1/rank of its mean predicted z (PLR's rank prioritisation) mixed with TRAIN_UNIFORM uniform, no per-cell quota.

  random    the selection control: each cell keeps 16 drawn uniformly at random, ignoring the value net (still fit and
            logged). With --cap 1 it isolates the cap: the same turnover limit as capped MOME, no selection signal
  static    House of Dextra's training: no search, the same 4,096 gen-0 hands trained every iteration (labels and the
            value net are still logged); its one design search afterwards is a fork of the final iteration with --rule mome
  rnd       no cells: one population of the archive's size, kept by novelty alone, and trained by the label. Novelty is
            random network distillation in the value net's representation: the target is this iteration's value net
            trunk (frozen) with a fixed random head; a predictor (same architecture, from scratch) is fit to it on every
            hand trained in any iteration so far; a hand's novelty is the predictor's error on it. Each round keeps the
            most novel hands, at most cap * size / 16 of them new (the grids' cap of `cap` per 16-hand cell); the
            training sample is NSGA-II (non-dominated sort, crowding) over the predicted labels, population-wide.

The training sample: 4,096 hands, an equal share from every occupied cell, the top of each by the mean (grids); for
lexicase, the first 4,096 the lexicase order picked.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/05nov_noevolution/studies"))
sys.path.insert(0, str(REPO / "experiments/07nov_v3"))
import coevolve_v3 as cv  # noqa: E402

PER_CELL, TRAIN, LABEL_FRACTION = cv.PER_CELL, cv.TRAIN, cv.LABEL_FRACTION
TRAIN_UNIFORM = 0.1                 # --train-label sampling: the uniform share of the mixture
PROGRESS_MIN_RELIABILITY = 0.3      # split-half Spearman a task's progress label needs to count as an objective
RANDOM_RNG = np.random.default_rng(0)   # the random rule's draws; reseeded per iteration in next()


def fork(args) -> None:
    """A new run sharing <from>'s trained gen 0 (its archive, manifest, designs, policy and training run)."""
    run, src = Path(args.run), Path(args.src)
    if (run / "state.json").exists():
        raise SystemExit(f"{run} already exists")
    S0 = cv.load(src, "state.json")
    if not S0["trained"] or S0["generation"] != 0:
        raise SystemExit(f"{src} has no trained gen 0")
    (run / "gen_0000").mkdir(parents=True)
    for f in ("archive.json", "manifest.json", "policy.pth"):
        shutil.copy(src / "gen_0000" / f, run / "gen_0000" / f)
    shutil.copy(src / "designs.json", run / "designs.json")
    cfg = {**cv.load(src, "config.json"), "rule": args.rule, "k": args.k, "seed": args.seed, "cap": args.cap,
           "label": args.label, "train_label": args.train_label,
           "tasks": cv.load(src, "tasks.json"), "forked_from": str(src)}
    cv.save(run, "config.json", cfg)
    cv.save(run, "tasks.json", cfg["tasks"])
    cv.save(run, "state.json", {"generation": 0, "trained": True, "checkpoint": str(run.resolve() / "gen_0000/policy.pth"),
                                "train_run": S0["train_run"], "train_runs": {"0": S0["train_run"]}, "history": []})
    print(f"[coevolve_mo] {run.name}: forked from {src.name} (rule {args.rule}, K {args.k}, cap {args.cap}, "
          f"label {args.label})", flush=True)


def init_gen0(args) -> None:
    """The shared gen 0: the seed archive and its stratified 4,096, trained by conflict.sh (--train-run, --checkpoint)."""
    run = Path(args.run)
    ns = argparse.Namespace(run=args.run, seeds=args.seeds, k=0, rule="none", seed=0, expl_scale=0.001)
    cv.init(ns)
    shutil.copy(args.checkpoint, run / "gen_0000" / "policy.pth")
    cv.save(run, "tasks.json", json.loads(Path(args.tasks).read_text()))
    S = cv.load(run, "state.json")
    S.update({"trained": True, "checkpoint": args.checkpoint, "train_run": args.train_run,
              "train_runs": {"0": args.train_run}})
    cv.save(run, "state.json", S)


def labels_from_logs(train_run: Path, manifest: dict, T: int, first: bool = False) -> dict:
    """id -> [[mean goals per task], [episodes per task], [mean episode return per task],
    [mean return over the even-indexed episodes], [... odd-indexed]] (None where no episode); the halves are for
    progress's split-half check. Over the last LABEL_FRACTION of the iteration's dumps, or the first (first=True)."""
    d = next(Path(train_run).rglob("design_stats"))
    dumps = sorted(d.glob("step_*.npz"))
    if not dumps:
        raise SystemExit(f"no design_stats under {d}")
    w = max(1, math.ceil(LABEL_FRACTION * len(dumps)))
    use = dumps[:w] if first else dumps[-w:]
    hands = json.loads((d / "hands.json").read_text())
    hand = np.concatenate([np.load(f)["hand"] for f in use]).astype(int)
    task = np.concatenate([np.load(f)["task"] for f in use]).astype(int)
    n = np.zeros((len(hands), T))
    np.add.at(n, (hand, task), 1)
    means = []
    for col in ("goals", "return"):
        y = np.concatenate([np.load(f)[col] for f in use]).astype(float)
        s = np.zeros((len(hands), T))
        np.add.at(s, (hand, task), y)
        means.append(np.where(n > 0, s / np.maximum(n, 1), np.nan))
    halves = []
    for par in (0, 1):
        m = np.arange(len(y)) % 2 == par
        nh, sh = np.zeros((len(hands), T)), np.zeros((len(hands), T))
        np.add.at(nh, (hand[m], task[m]), 1)
        np.add.at(sh, (hand[m], task[m]), y[m])
        halves.append(np.where(nh > 0, sh / np.maximum(nh, 1), np.nan))
    id_of = {h["spec"]: h["id"] for h in manifest["hands"]}

    def row(m, k):
        return [None if np.isnan(v) else float(v) for v in m[k]]
    return {id_of[sp]: [row(means[0], k), n[k].astype(int).tolist(), row(means[1], k), row(halves[0], k),
                         row(halves[1], k)]
            for k, sp in enumerate(hands) if sp in id_of and n[k].sum() > 0}


def fit_multi(designs, Y, seed: int, steps: int = 15000, lr: float = 3e-4, wd: float = 1e-4, dropout: float = 0.3,
              warmup: int = 200):
    """dvn.fit_transformer with one output per task and a masked MSE (NaN = no label)."""
    import torch
    from torch import nn
    import design_value_net as dvn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    X, M, H = (t.to(dev) for t in dvn.batch(designs))
    y = torch.as_tensor(np.nan_to_num(Y, nan=0.0), dtype=torch.float32, device=dev)
    w = torch.as_tensor(~np.isnan(Y), dtype=torch.float32, device=dev)
    net = dvn._net(dropout=dropout)
    net.head[-1] = nn.Linear(256, Y.shape[1])
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warmup))
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        net.train()
        b = torch.randint(len(y), (256,), generator=g).to(dev)
        loss = (((net(X[b], M[b], H[b]) - y[b]) ** 2) * w[b]).sum() / w[b].sum().clamp(min=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()

    def predict(ds):
        out = []
        with torch.no_grad():
            for k in range(0, len(ds), 2048):
                Xc, Mc, Hc = (t.to(dev) for t in dvn.batch(ds[k:k + 2048]))
                out.append(net(Xc, Mc, Hc).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, Y.shape[1]))
    predict.net = net
    return predict


def value_net_check(designs, Z, seed: int) -> dict:
    """The value net refitted on 90% of the hands, scored on the other 10%: per task, Spearman of prediction vs label;
    and 'profile', the same on each hand's task profile (its z per task minus its own mean over tasks) pooled, i.e.
    whether the net sees which tasks a hand is relatively good at, not only how good it is overall. Never fatal."""
    try:
        from scipy.stats import spearmanr
        rng = np.random.default_rng(seed)
        test = rng.random(len(designs)) < 0.1
        net = fit_multi([d for d, k in zip(designs, test) if not k], Z[~test], seed=seed + 1)
        P, Y = net([d for d, k in zip(designs, test) if k]), Z[test]
        per = []
        for t in range(Z.shape[1]):
            ok = ~np.isnan(Y[:, t])
            per.append(round(float(spearmanr(P[ok, t], Y[ok, t]).statistic), 3))
        full = ~np.isnan(Y).any(1)
        dp = P[full] - P[full].mean(1, keepdims=True)
        dy = Y[full] - Y[full].mean(1, keepdims=True)
        prof = float(spearmanr(dp.ravel(), dy.ravel()).statistic)
        return {"n_test": int(test.sum()), "spearman": per, "profile_spearman": round(prof, 3)}
    except Exception as e:                                # noqa: BLE001
        return {"error": repr(e)}


def nondominated_sort(P: np.ndarray) -> list[np.ndarray]:
    """Fronts (index arrays) of P (n x T, larger is better)."""
    n = len(P)
    ge = (P[:, None, :] >= P[None, :, :]).all(-1)
    gt = (P[:, None, :] > P[None, :, :]).any(-1)
    dom = ge & gt                                              # dom[i, j]: i dominates j
    count = dom.sum(0)
    fronts, left = [], np.ones(n, bool)
    while left.any():
        f = np.flatnonzero(left & (count == 0))
        fronts.append(f)
        left[f] = False
        count = count - dom[f].sum(0)
        count[~left] = -1
    return fronts


def crowding(P: np.ndarray) -> np.ndarray:
    n, T = P.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for t in range(T):
        o = np.argsort(P[:, t])
        span = P[o[-1], t] - P[o[0], t]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (P[o[2:], t] - P[o[:-2], t]) / span
    return d


def keep_cell(ids: list, Z: dict, rule: str, k: int) -> list:
    if len(ids) <= k:
        return sorted(ids, key=lambda i: -Z[i].mean())
    if rule == "random":
        return [ids[j] for j in RANDOM_RNG.permutation(len(ids))[:k]]
    P = np.array([Z[i] for i in ids])
    mean = P.mean(1)
    if rule == "mean":
        return [ids[j] for j in np.argsort(-mean)[:k]]
    if rule == "mtme":
        T = P.shape[1]
        per = max(1, k // T)
        chosen = []
        for t in range(T):
            for j in np.argsort(-P[:, t])[:per]:
                if j not in chosen:
                    chosen.append(j)
        for j in np.argsort(-mean):
            if len(chosen) >= k:
                break
            if j not in chosen:
                chosen.append(j)
        return [ids[j] for j in chosen[:k]]
    if rule == "mome":
        out = []
        for f in nondominated_sort(P):
            if len(out) + len(f) <= k:
                out += f.tolist()
            else:
                cd = crowding(P[f])
                out += f[np.argsort(-cd)][: k - len(out)].tolist()
                break
        return [ids[j] for j in out]
    raise ValueError(rule)


def keep_capped(ids: list, old: set, Z: dict, rule: str, k: int, cap) -> list:
    """keep_cell, except that at most `cap` of the cell's current members (`old`) may be displaced by new children;
    empty slots fill freely. cap None: keep_cell."""
    kept = keep_cell(ids, Z, rule, k)
    if cap is None:
        return kept
    olds = [i for i in ids if i in old]
    allowed = max(0, k - len(olds)) + cap
    new = [i for i in kept if i not in old]
    if len(new) <= allowed:
        return kept
    chosen = keep_cell(new, Z, rule, allowed)
    return keep_cell(olds, Z, rule, k - len(chosen)) + chosen


def rnd_novelty(vnet, hist: list, seed: int, out: int = 64, steps: int = 4000):
    """Random network distillation in the value net's representation: target = vnet's pooled features (frozen) through
    a fixed random linear head, z-scored over `hist`; predictor = a fresh design_value_net transformer fit by MSE on
    `hist` (the designs trained so far). Returns novelty(designs) -> per-design mean squared prediction error."""
    import torch
    from torch import nn
    import design_value_net as dvn
    dev = next(vnet.parameters()).device
    torch.manual_seed(seed)
    vnet.eval()
    head = nn.Linear(vnet.head[0].in_features, out).to(dev)
    grab = {}
    vnet.head.register_forward_pre_hook(lambda m, i: grab.__setitem__("f", i[0]))

    def target(ds):
        res = []
        with torch.no_grad():
            for k in range(0, len(ds), 2048):
                vnet(*(t.to(dev) for t in dvn.batch(ds[k:k + 2048])))
                res.append(head(grab["f"]))
        return torch.cat(res)
    Yh = target(hist)
    mu, sd = Yh.mean(0), Yh.std(0) + 1e-6
    Yh = (Yh - mu) / sd
    X, M, H = (t.to(dev) for t in dvn.batch(hist))
    pred = dvn._net(dropout=0.0)
    pred.head[-1] = nn.Linear(256, out)
    pred = pred.to(dev)
    opt = torch.optim.AdamW(pred.parameters(), lr=3e-4, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(len(Yh), (256,), generator=g).to(dev)
        loss = ((pred(X[b], M[b], H[b]) - Yh[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    pred.eval()

    def novelty(ds):
        res = []
        with torch.no_grad():
            for k in range(0, len(ds), 2048):
                Xc, Mc, Hc = (t.to(dev) for t in dvn.batch(ds[k:k + 2048]))
                y = (target(ds[k:k + 2048]) - mu) / sd
                res.append(((pred(Xc, Mc, Hc) - y) ** 2).mean(-1).cpu().numpy())
        return np.concatenate(res) if res else np.zeros(0)
    h_err = novelty(hist)
    print(f"[coevolve_mo] rnd: predictor fit on {len(hist)} trained hands, error on them {h_err.mean():.4f}", flush=True)
    return novelty


def keep_novel(ids: list, old: set, N: dict, k: int, allowed_new: int) -> list:
    """The k most novel of ids, at most allowed_new + (empty slots) of them not in `old`."""
    olds = sorted((i for i in ids if i in old), key=lambda i: -N[i])
    new = sorted((i for i in ids if i not in old), key=lambda i: -N[i])
    kept = sorted(ids, key=lambda i: -N[i])[:k]
    allowed = max(0, k - len(olds)) + allowed_new
    if sum(i not in old for i in kept) <= allowed:
        return kept
    return olds[: k - allowed] + new[:allowed]


def lexicase_order(P: np.ndarray, n: int, rng) -> list[int]:
    """n distinct indices of P by epsilon-lexicase without replacement (MAD epsilon per task over the pool)."""
    eps = np.median(np.abs(P - np.median(P, 0)), 0)
    alive = np.ones(len(P), bool)
    out = []
    T = P.shape[1]
    for _ in range(min(n, len(P))):
        cand = np.flatnonzero(alive)
        for t in rng.permutation(T):
            v = P[cand, t]
            cand = cand[v >= v.max() - eps[t]]
            if len(cand) == 1:
                break
        j = int(rng.choice(cand))
        out.append(j)
        alive[j] = False
    return out


def add_progress(lab: dict, prev: dict, T: int) -> dict:
    """Learning progress, appended to each label as column 5: how much more the shared policy's return on the hand
    rose since the previous iteration than its previous return predicts (the residual of this iteration's mean return,
    last LABEL_FRACTION of the iteration, on the previous one's, a linear fit per task over the hands trained in both,
    which removes regression to the mean); None for hands not trained in both. Also the split-half Spearman per task
    of that residual (even- vs odd-indexed episodes in both iterations, each half fit on its own)."""
    from scipy.stats import spearmanr
    both = [i for i in lab if i in prev]

    def resid(c, t):
        x = np.array([np.nan if prev[i][c][t] is None else prev[i][c][t] for i in both])
        y = np.array([np.nan if lab[i][c][t] is None else lab[i][c][t] for i in both])
        m = ~np.isnan(x) & ~np.isnan(y)
        out = np.full(len(both), np.nan)
        if m.sum() > 10 and np.std(x[m]) > 0:
            b, a = np.polyfit(x[m], y[m], 1)
            out[m] = y[m] - (a + b * x[m])
        return out
    rel, R = [], np.full((len(both), T), np.nan)
    for t in range(T):
        R[:, t] = resid(2, t)
        h0, h1 = resid(3, t), resid(4, t)
        m = ~np.isnan(h0) & ~np.isnan(h1)
        rel.append(float(spearmanr(h0[m], h1[m])[0]) if m.sum() > 10 else None)
    row = {i: [None if np.isnan(v) else float(v) for v in R[k]] for k, i in enumerate(both)}
    for i in lab:
        lab[i] = lab[i][:5] + [row.get(i, [None] * T)]
    return {"progress_hands": len(both), "progress_split_half": rel}


def next_gen(args) -> None:
    run = Path(args.run)
    cfg, S, reg = cv.load(run, "config.json"), cv.load(run, "state.json"), cv.load(run, "designs.json")
    tasks = cfg["tasks"]
    T = len(tasks)
    g = S["generation"]
    if not S["trained"]:
        raise SystemExit(f"gen {g} is not trained yet")
    t0 = time.time()
    gd, nd = cv.gen_dir(run, g), cv.gen_dir(run, g + 1)
    man = json.loads((gd / "manifest.json").read_text())
    archive = json.loads((gd / "archive.json").read_text())
    lab = labels_from_logs(Path(S["train_run"]), man, T)
    prog = {}
    plabel = next((x for x in (cfg.get("train_label"), cfg.get("label")) if x in ("progress", "progress_within")), None)
    if plabel:
        pf = cv.gen_dir(run, g - 1) / "labels.json"
        if plabel == "progress_within":       # this iteration's first LABEL_FRACTION as the baseline
            prog = add_progress(lab, labels_from_logs(Path(S["train_run"]), man, T, first=True), T)
        elif g > 0 and pf.exists():
            prog = add_progress(lab, json.loads(pf.read_text()), T)
        if prog:
            print(f"[coevolve_mo] progress labels for {prog['progress_hands']} hands, split-half Spearman per task "
                  f"{np.round(prog['progress_split_half'], 2).tolist()}", flush=True)
    (gd / "labels.json").write_text(json.dumps(lab))
    L = np.array([[np.nan if v is None else v for v in lab[i][0]] for i in lab])
    R = np.array([[np.nan if v is None else v for v in lab[i][2]] for i in lab])
    hist = {"generation": g, "return_mean": np.nanmean(R, 0).tolist(), "labels_mean": np.nanmean(L, 0).tolist(), "labels_top10": [
        float(np.sort(L[~np.isnan(L[:, t]), t])[-10:].mean()) for t in range(T)], "tasks": tasks}
    hist.update(prog)
    nd.mkdir(parents=True, exist_ok=True)
    if cfg["rule"] == "static":
        shutil.copy(gd / "archive.json", nd / "archive.json")
        (nd / "manifest.json").write_text(json.dumps({**man, "generation": g + 1}))
        S["history"].append({**hist, "propose_s": time.time() - t0})
        S.update({"generation": g + 1, "trained": False, "checkpoint": str(gd / "policy.pth"), "train_run": None})
        cv.save(run, "state.json", S)
        print(f"[coevolve_mo] {run.name}: gen {g + 1} ready (static, same {len(man['hands'])} hands)", flush=True)
        return
    hist.update(search(run, {**cfg, "progress_rel": prog.get("progress_split_half")}, reg, man, archive, lab, g, nd, T))
    S["history"].append({**hist, "propose_s": time.time() - t0})
    S.update({"generation": g + 1, "trained": False, "checkpoint": str(gd / "policy.pth"), "train_run": None})
    cv.save(run, "state.json", S)
    print(f"[coevolve_mo] {run.name}: gen {g + 1} ready ({time.time() - t0:.0f} s)", flush=True)


def label_net(cfg, label, lab, ids, reg, T, seed):
    """The value net on one label column, tasks z-scored; progress tasks below PROGRESS_MIN_RELIABILITY are held at
    z = 0 (no previous iteration or no reliable task: the return column instead). Returns (net, held-out check, fit s)."""
    col = {"return": 2, "goals": 0, "progress": 5, "progress_within": 5}[label or "return"]
    unreliable = np.zeros(T, bool)
    if col == 5:
        rel = np.array([np.nan if r is None else r for r in (cfg.get("progress_rel") or [None] * T)], dtype=float)
        unreliable = ~(rel >= PROGRESS_MIN_RELIABILITY)  # a task whose progress is noise this iteration steers nothing
        if unreliable.all() or not any(len(lab[i]) > 5 for i in lab):
            col, unreliable = 2, np.zeros(T, bool)       # no previous iteration, or no task reliable: select on return
        print(f"[coevolve_mo] {label} net on {'progress' if col == 5 else 'return'}; progress tasks ignored as "
              f"unreliable: {unreliable.astype(int).tolist()}", flush=True)
    Y = np.array([[np.nan if v is None else v for v in lab[i][col]] for i in ids], dtype=float)
    mu, sdv = np.nanmean(Y, 0), np.nanstd(Y, 0)
    dead = (sdv < 1e-6) | unreliable                     # a task with no spread in its labels carries no signal:
    sdv = np.where(dead, 1.0, sdv)                       # z = 0 for every hand, so it cannot steer any rule
    Y = np.where(dead, mu, Y)
    t = time.time()
    net = fit_multi([reg[i]["design"] for i in ids], (Y - mu) / sdv, seed=seed)
    fit_s = time.time() - t
    check = value_net_check([reg[i]["design"] for i in ids], (Y - mu) / sdv, seed)
    print(f"[coevolve_mo] {label} value net, 10% held out: per-task Spearman {check.get('spearman')}, task profile "
          f"{check.get('profile_spearman')}", flush=True)
    return net, check, fit_s


def lp_sample(ids: list, Zt: dict, n: int, rng) -> list:
    """n of ids without replacement, P(i) = (1 - TRAIN_UNIFORM) (1/rank_i) / sum(1/rank) + TRAIN_UNIFORM / len(ids),
    rank by mean predicted z (1 = highest)."""
    if len(ids) <= n:
        return list(ids)
    order = np.argsort(-np.array([Zt[i].mean() for i in ids]))
    w = np.empty(len(ids))
    w[order] = 1.0 / np.arange(1, len(ids) + 1)
    p = (1 - TRAIN_UNIFORM) * w / w.sum() + TRAIN_UNIFORM / len(ids)
    return [ids[j] for j in rng.choice(len(ids), size=n, replace=False, p=p)]


def search(run, cfg, reg, man, archive, lab, g, nd, T) -> dict:
    import torch
    from coevolution.evolution import value_tokens_v3
    value_tokens_v3.install()
    rule = cfg["rule"]
    niches = set(json.loads((REPO / cfg["cells"]).read_text())["cells"])
    gd = cv.gen_dir(run, g)
    sd = gd / "search"
    sd.mkdir(exist_ok=True)
    ids = [h["id"] for h in man["hands"] if h["id"] in lab]
    net, vf_check, fit_s = label_net(cfg, cfg.get("label"), lab, ids, reg, T, cfg["seed"] + g)
    torch.save(net.net.state_dict(), gd / "value_net.pt")
    (gd / "value_net_check.json").write_text(json.dumps(vf_check))
    tnet = None
    if cfg.get("train_label") and rule not in ("lexicase", "rnd"):
        tnet, tcheck, _ = label_net(cfg, cfg["train_label"], lab, ids, reg, T, cfg["seed"] + g + 500)
        torch.save(tnet.net.state_dict(), gd / "train_value_net.pt")
        (gd / "train_value_net_check.json").write_text(json.dumps(tcheck))
    members = [i for v in archive.values() for i in v]
    size = len(members)
    niche_of = {i: reg[i]["niche"] for i in members}
    Z = dict(zip(members, net([reg[i]["design"] for i in members])))
    N, novelty = {}, None
    if rule == "rnd":
        hist = sorted({h["id"] for p in run.glob("gen_*/manifest.json") if int(p.parent.name[4:]) <= g
                       for h in json.loads(p.read_text())["hands"]})
        novelty = rnd_novelty(net.net, [reg[i]["design"] for i in hist], seed=cfg["seed"] + g)
        N = dict(zip(members, novelty([reg[i]["design"] for i in members])))
    keys = {cv.key_of(r["design"]) for r in reg.values()}
    kids_all, rounds = {}, []
    work = {c: list(v) for c, v in archive.items()} if rule not in ("lexicase", "rnd") else {"all": members}
    rng = np.random.default_rng(cfg["seed"] * 7919 + g)
    global RANDOM_RNG
    RANDOM_RNG = np.random.default_rng(cfg["seed"] * 7919 + g + 1)
    workers = cfg.get("workers", 12)
    order = members
    for r in range(1, cfg["k"] + 1):
        parents = [i for v in work.values() for i in v]
        before = {c: set(v) for c, v in work.items()}
        seeds = [cfg["seed"] * 1_000_003 + g * 100_003 + r * 10_007 + k for k in range(len(parents))]
        t1 = time.time()
        with Pool(workers) as pool:
            res = pool.map(cv._children, [(p, (reg.get(p) or kids_all[p])["design"], s) for p, s in zip(parents, seeds)],
                           chunksize=16)
            flat_kids = [(p, op, d, mv) for p, cs in res for op, d, mv in cs]
            cells = pool.map(cv._cell, [d for _, _, d, _ in flat_kids], chunksize=64)
        mut_s = time.time() - t1
        kids, n_dup, off = [], 0, Counter()
        for (p, op, d, mv), c in zip(flat_kids, cells):
            k = cv.key_of(d)
            if k in keys:
                n_dup += 1
                continue
            if c not in niches:
                off[str(c)] += 1
                continue
            keys.add(k)
            kids.append((p, op, mv, d, c))
        P = net([d for *_, d, _ in kids]) if kids else np.zeros((0, T))
        if novelty is not None and kids:
            N.update(zip((f"g{g + 1:04d}r{r:02d}_{j:06d}" for j in range(len(kids))), novelty([d for *_, d, _ in kids])))
        cids = []
        for j, ((p, op, mv, d, c), v) in enumerate(zip(kids, P)):
            cid = f"g{g + 1:04d}r{r:02d}_{j:06d}"
            kids_all[cid] = {"design": d, "niche": c, "born": g + 1, "parent": p, "operator": op, "edit": mv, "spec": None}
            Z[cid] = v
            niche_of[cid] = c
            (work["all"] if rule in ("lexicase", "rnd") else work.setdefault(c, [])).append(cid)
            cids.append(cid)
        if rule == "lexicase":
            pool_ids = work["all"]
            o = lexicase_order(np.array([Z[i] for i in pool_ids]), size, rng)
            order = [pool_ids[j] for j in o]
            work["all"] = order
        elif rule == "rnd":
            work["all"] = keep_novel(work["all"], before["all"], N, size, (size // PER_CELL) * (cfg.get("cap") or PER_CELL))
        else:
            for c in work:
                work[c] = keep_capped(work[c], before.get(c, set()), Z, rule, PER_CELL, cfg.get("cap"))
        inside = {i for v in work.values() for i in v}
        with gzip.open(sd / f"round_{r:02d}_children.jsonl.gz", "wt") as fh:
            for cid in cids:
                ch = kids_all[cid]
                fh.write(json.dumps({"id": cid, "parent": ch["parent"], "operator": ch["operator"], "niche": ch["niche"],
                                     "pred": [float(x) for x in Z[cid]], "admitted": cid in inside,
                                     **({"novelty": float(N[cid])} if N else {})}) + "\n")
        pz = np.array([Z[i] for i in inside])
        if N:
            print(f"[coevolve_mo] rnd round {r}: novelty kept {np.mean([N[i] for i in inside]):.4f}, children "
                  f"{np.mean([N[i] for i in cids]):.4f}", flush=True)
        rounds.append({"round": r, "children": len(cids), "duplicates": n_dup, "off_map": sum(off.values()),
                       "admitted": sum(c in inside for c in cids), "pred_mean_z": pz.mean(0).tolist(),
                       "occupied_cells": len({niche_of[i] for i in inside}), "mutate_s": mut_s})
        print(f"[coevolve_mo] {rule} gen {g} round {r}/{cfg['k']}: {len(cids)} children, {rounds[-1]['admitted']} "
              f"admitted, predicted z {np.round(pz.mean(0), 3).tolist()}, {rounds[-1]['occupied_cells']} cells "
              f"({mut_s:.0f} s mutating)", flush=True)
    final = [i for v in work.values() for i in v]
    by_cell = defaultdict(list)
    for i in final:
        by_cell[niche_of[i]].append(i)
    if tnet is not None:
        Zt = dict(zip(final, tnet([(reg.get(i) or kids_all[i])["design"] for i in final])))
        train = lp_sample(final, Zt, cfg["train"], rng)
        (nd / "train_pred_z.json").write_text(json.dumps({i: [float(x) for x in Zt[i]] for i in final}))
    elif rule == "lexicase":
        train = order[:cfg["train"]]
    elif rule == "rnd":
        train = keep_cell(final, Z, "mome", cfg["train"])
    else:
        meanp = {i: float(Z[i].mean()) for i in final}
        quota = Counter(niche_of[i] for i in cv.stratified(by_cell, meanp, cfg["train"], rng))   # equal share per cell
        # each cell's training slots filled by the arm's own rule (8 Nov: before, every rule took its cells' top by the
        # mean here, so MT-ME's per-task elites and MOME's front could be left untrained); the mean rule is unchanged
        train = [i for c, q in quota.items() for i in keep_cell(by_cell[c], Z, rule, q)]
    new = [i for i in set(final) if i not in reg]
    for i in new:
        reg[i] = kids_all[i]
    t2 = time.time()
    with Pool(workers) as pool:
        for i, spec in pool.map(cv._build, [(i, reg[i]["design"], str(run / "hands")) for i in new], chunksize=8):
            reg[i]["spec"] = spec
    (nd / "archive.json").write_text(json.dumps({c: v for c, v in by_cell.items()}))
    (nd / "manifest.json").write_text(json.dumps({"generation": g + 1, "grid": man["grid"], "hands": [
        {"id": i, "spec": reg[i]["spec"], "niche": niche_of[i]} for i in sorted(train, key=lambda i: (niche_of[i], i))]}))
    (nd / "pred_z.json").write_text(json.dumps({i: [float(x) for x in Z[i]] for i in final}))
    if N:
        (nd / "novelty.json").write_text(json.dumps({i: float(N[i]) for i in final}))
    cv.save(run, "designs.json", reg)
    return {"rounds": rounds, "fit_s": fit_s, "value_net_check": vf_check, "build_s": time.time() - t2, "new_designs": len(new),
            "archive": len(final), "cells": len(by_cell), "train": len(train),
            "train_cells": len({niche_of[i] for i in train})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("gen0", "fork", "trained", "next"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--from", dest="src")
    ap.add_argument("--rule", choices=("mean", "mtme", "mome", "lexicase", "random", "rnd", "static"), default="mean")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=None, help="at most this many of a cell's members replaced per round")
    ap.add_argument("--label", choices=("return", "goals", "progress", "progress_within"), default="return")
    ap.add_argument("--train-label", choices=("return", "goals", "progress", "progress_within"), default=None)
    ap.add_argument("--seeds", default="debug_outputs/me_grids/seeds")
    ap.add_argument("--tasks")
    ap.add_argument("--train-run")
    ap.add_argument("--checkpoint")
    args = ap.parse_args()
    {"gen0": init_gen0, "fork": fork, "trained": cv.trained, "next": next_gen}[args.phase](args)


if __name__ == "__main__":
    main()
