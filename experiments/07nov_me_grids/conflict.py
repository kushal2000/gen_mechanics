"""Do tasks trade off across hands? Reads one multi-task training run's per-episode records (conflict.sh) and asks whether
a per-cell Pareto front (MOME) or a per-cell best-per-task set (MT-ME) would keep more than one hand per cell.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/conflict.py [--run debug_outputs/me_grids/conflict]
        [--fraction 0.25] [--metric goals|return]

Labels: each hand's mean over the episodes of each task that ended in the last --fraction of the run (the v3 loop's
LABEL_FRACTION), split by episode parity into two independent halves for the noise estimate. Prints:
  per task      mean, the fraction of hands above zero, split-half reliability (Spearman-Brown)
  task x task   Spearman correlation across hands, raw and disattenuated (r / sqrt(rel_a rel_b))
  effective objectives   participation ratio of the disattenuated correlation matrix's eigenvalues (1 = one objective)
  per cell      Pareto front size (dominance needs a margin of --eps standard errors on some task and no task worse by
                more than that), and the number of distinct hands that win some task (MT-ME's per-task elites), with how
                often a task's winner in one half is also the winner in the other half
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def load(run: Path, fraction: float, metric: str):
    tr = Path((run / "train_run.txt").read_text().strip())
    d = next(tr.rglob("design_stats"))
    dumps = sorted(d.glob("step_*.npz"))
    use = dumps[-max(1, int(np.ceil(fraction * len(dumps)))):]
    hands = json.loads((d / "hands.json").read_text())
    cols = defaultdict(list)
    for f in use:
        z = np.load(f)
        if "task" not in z.files:
            raise SystemExit(f"{f} has no task column: run with the patched env.py")
        for k in ("hand", "task", "goals", "return"):
            cols[k].append(z[k])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    return hands, c["hand"].astype(int), c["task"].astype(int), c[metric].astype(float), len(use), len(dumps)


def table(hand, task, y, H, T, mask):
    s = np.zeros((H, T)); n = np.zeros((H, T))
    np.add.at(s, (hand[mask], task[mask]), y[mask])
    np.add.at(n, (hand[mask], task[mask]), 1)
    return s / np.maximum(n, 1), n


def front_size(X, eps):
    keep = 0
    for i in range(len(X)):
        dominated = np.any(np.all(X <= X[i] + eps, axis=1) & np.any(X > X[i] + eps, axis=1) &
                           (np.arange(len(X)) != i))
        keep += not dominated
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="debug_outputs/me_grids/conflict")
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--metric", default="goals", choices=["goals", "return"])
    ap.add_argument("--min-episodes", type=int, default=4)
    ap.add_argument("--eps", type=float, default=2.0, help="dominance margin in standard errors of a hand's task mean")
    a = ap.parse_args()
    run = Path(a.run)
    tasks = json.loads((run / "tasks.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    niche = {h["spec"]: h["niche"] for h in manifest["hands"]}
    hands, hand, task, y, used, total = load(run, a.fraction, a.metric)
    H, T = len(hands), len(tasks)
    order = np.argsort(hand * 10 + task, kind="stable")
    parity = np.zeros(len(y), bool)
    _, first = np.unique(hand[order] * 10 + task[order], return_index=True)
    rank = np.arange(len(y)) - np.repeat(first, np.diff(np.append(first, len(y))))
    parity[order] = rank % 2 == 0
    M, N = table(hand, task, y, H, T, np.ones(len(y), bool))
    A, _ = table(hand, task, y, H, T, parity)
    B, _ = table(hand, task, y, H, T, ~parity)
    ok = (N >= a.min_episodes).all(axis=1)
    print(f"{a.metric}, last {used} of {total} dumps; {ok.sum()} of {H} hands with {a.min_episodes}+ episodes of every task; "
          f"median episodes per hand-task {np.median(N):.0f}")
    M, A, B, N = M[ok], A[ok], B[ok], N[ok]
    cells = np.array([niche[hands[i]] for i in np.flatnonzero(ok)])
    rel = []
    print(f"\n{'task':14s} {'mean':>7s} {'>0':>5s} {'reliab':>6s}")
    for t in range(T):
        r = spearmanr(A[:, t], B[:, t]).statistic
        r = 2 * r / (1 + r) if r > 0 else 0.0
        rel.append(r)
        print(f"{tasks[t]:14s} {M[:, t].mean():7.3f} {(M[:, t] > 0).mean():5.2f} {r:6.2f}")
    R = np.eye(T)
    for i in range(T):
        for j in range(i + 1, T):
            r = spearmanr(M[:, i], M[:, j]).statistic if M[:, i].std() > 0 and M[:, j].std() > 0 else 0.0
            R[i, j] = R[j, i] = 0.0 if np.isnan(r) else r
    D = R.copy()
    for i in range(T):
        for j in range(T):
            if i != j:
                D[i, j] = np.clip(R[i, j] / np.sqrt(max(rel[i], 0.1) * max(rel[j], 0.1)), -1, 1)   # unreliable tasks: capped
    print("\nSpearman across hands, raw (upper) / disattenuated (lower):")
    print(" " * 14 + "".join(f"{t[:10]:>11s}" for t in tasks))
    for i in range(T):
        print(f"{tasks[i]:14s}" + "".join(f"{(R[i, j] if j > i else D[i, j] if j < i else 1):11.2f}" for j in range(T)))
    ev = np.clip(np.linalg.eigvalsh(np.clip(D, -1, 1)), 0, None)
    print(f"effective objectives (participation ratio): raw {np.linalg.eigvalsh(R).sum() ** 2 / (np.linalg.eigvalsh(R) ** 2).sum():.2f}, "
          f"disattenuated {ev.sum() ** 2 / (ev ** 2).sum():.2f} of {T}")
    sd = np.sqrt(((A - B) ** 2).mean(axis=0)) / 2 * np.sqrt(2)     # per task: SE of a hand's full-sample mean
    fronts, winners, agree = [], [], []
    for c in np.unique(cells):
        idx = np.flatnonzero(cells == c)
        if len(idx) < 2:
            continue
        X = M[idx] / np.maximum(sd, 1e-9)
        fronts.append((len(idx), front_size(X, a.eps), front_size(X, 0.0)))
        winners.append(len({int(idx[np.argmax(M[idx, t])]) for t in range(T)}))
        agree.append(np.mean([np.argmax(A[idx, t]) == np.argmax(B[idx, t]) for t in range(T)]))
    f = np.array(fronts)
    print(f"\nper cell ({len(f)} cells, median {np.median(f[:, 0]):.0f} hands): Pareto front median {np.median(f[:, 1]):.0f} "
          f"(mean {f[:, 1].mean():.1f}) at {a.eps} SE, {np.median(f[:, 2]):.0f} at 0; distinct per-task winners median "
          f"{np.median(winners):.0f} (mean {np.mean(winners):.2f}) of {T}; a task's winner is the same in both halves "
          f"{np.mean(agree):.2f} of the time")


if __name__ == "__main__":
    main()
