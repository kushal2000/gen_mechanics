"""Learn per-feature weights for the design distance, so that near hands get similar scores from the policy.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/metric_alignment.py

Features: descriptor_alignment.raw_vec (the value net's per-finger tokens, mean + max pooled, plus finger and motor
counts), z-scored. Distance d_w(i, j) = sum_k w_k (x_ik - x_jk)^2, w_k >= 0. Fit like NCA for regression: in a batch
of one arm's gen-11 training hands, each hand's goals (rank-normalised per task within the arm) are predicted as the
softmax(-d_w)-weighted mean of the others'; minimise squared error. Training hands come from all 7 arms' gen-11
training logs (labels.json), never the held-out hands.

Then the same two tests as descriptor_alignment.py on the held-out hands: T1 (10-NN prediction of gen-11 held-out
scores) and T2b (arm-level coverage of the held-out hands vs held-out score, gens 5-11), for me, raw and learned.
Prints the learned weights summed by feature group.
"""
import json

import numpy as np
from scipy.stats import rankdata, spearmanr

import descriptor_alignment as A

FIELDS = ["joint point x", "joint point y", "joint point z", "axis x", "axis y", "axis z", "link x", "link y", "link z",
          "limit lo", "limit hi", "present"]


def group(k):
    if k >= 122:
        return ["finger count", "motor count"][k - 122]
    part, j = ("mean", k) if k < 61 else ("max", k - 61)
    if j == 60:
        return f"joints per finger ({part})"
    return f"{FIELDS[j % 12]} ({part})"


def fit_weights(Xs, Ys, steps=3000, batch=768, seed=0):
    import torch
    torch.manual_seed(seed)
    th = torch.zeros(Xs[0].shape[1], requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.03)
    Xt = [torch.as_tensor(x, dtype=torch.float32) for x in Xs]
    Yt = [torch.as_tensor(y, dtype=torch.float32) for y in Ys]
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        a = int(torch.randint(len(Xt), (1,), generator=g))
        b = torch.randint(len(Xt[a]), (batch,), generator=g)
        x, y = Xt[a][b], Yt[a][b]
        w = torch.nn.functional.softplus(th - 3)
        d = (((x[:, None] - x[None]) ** 2) * w).sum(-1)
        d = d + torch.eye(batch) * 1e9
        p = torch.softmax(-d, 1) @ y
        loss = ((p - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 1000 == 0 or s == steps - 1:
            print(f"  step {s}: loss {loss.item():.4f}")
    return torch.nn.functional.softplus(th - 3).detach().numpy()


def main():
    held = json.loads((A.HELD / "manifest.json").read_text())["hands"]
    hid = [h["id"] for h in held]
    spec2id = {h["spec"]: h["id"] for h in held}
    raw_h = np.array([A.raw_vec(json.loads((A.REPO / h["spec"]).read_text())["design"]) for h in held])
    me_h = np.array([A.me_vec(h["niche"]) for h in held], float)
    score, train, Xs, Ys, cache, me_cache = {}, {}, [], [], {}, {}
    for a in A.ARMS:
        reg = json.loads((A.CAMP / a / "designs.json").read_text())
        for g in A.GENS:
            cols = []
            for t in A.TASKS:
                H = json.loads((A.EVAL / f"{a}_g{g}" / f"{t}.json").read_text())["hands"]
                v = {spec2id[s]: x["goals_per_episode"] for s, x in H.items()}
                cols.append([v[i] for i in hid])
            score[a, g] = np.array(cols).T
            hs = json.loads((A.CAMP / a / f"gen_{g:04d}/manifest.json").read_text())["hands"]
            for h in hs:
                if h["id"] not in cache:
                    cache[h["id"]] = A.raw_vec(reg[h["id"]]["design"])
                    me_cache[h["id"]] = A.me_vec(h["niche"])
            train[a, g] = [h["id"] for h in hs]
        lab = json.loads((A.CAMP / a / "gen_0011/labels.json").read_text())
        ids = [i for i in train[a, 11] if i in lab]
        Xs.append(np.array([cache[i] for i in ids]))
        Ys.append(np.stack([rankdata([lab[i][0][t] for i in ids]) / len(ids) for t in range(4)], 1))
    ref = np.vstack([np.array(list(cache.values())), raw_h])
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    z = lambda X: (X - mu) / sd
    print(f"fitting weights on {sum(len(x) for x in Xs)} gen-11 training hands from {len(Xs)} arms")
    w = fit_weights([z(x) for x in Xs], Ys)
    tot = {}
    for k, v in enumerate(w):
        tot[group(k)] = tot.get(group(k), 0) + v
    print("\nlearned weight by feature group (share of total):")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:14]:
        print(f"  {k:28s} {v / w.sum():6.1%}")
    allme = np.vstack([np.array(list(me_cache.values()), float), me_h])
    mme, sme = allme.mean(0), allme.std(0) + 1e-6
    spaces = {"me": (lambda i: (np.array(me_cache[i], float) - mme) / sme, (me_h - mme) / sme),
              "raw": (lambda i: z(cache[i]), z(raw_h)),
              "learned": (lambda i: z(cache[i]) * np.sqrt(w), z(raw_h) * np.sqrt(w))}
    print(f"\n{'space':8s} T1 neighbours: " + " ".join(f"{t[4:]:>8s}" for t in A.TASKS) + "  | T2b coverage: " +
          " ".join(f"{t[4:]:>8s}" for t in A.TASKS))
    for nm, (f, B) in spaces.items():
        d = ((B[:, None] - B[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, 1)[:, :10]
        t1 = np.nanmean([[spearmanr(score[a, 11][nn, t].mean(1), score[a, 11][:, t])[0] for t in range(4)]
                         for a in A.ARMS], 0)
        dist = {k: A.knn_dist(B, np.array([f(i) for i in v])).mean() for k, v in train.items()}
        xs, ys = [], [[] for _ in A.TASKS]
        for g in A.GENS:
            dg = np.array([dist[a, g] for a in A.ARMS]); sg = np.array([score[a, g].mean(0) for a in A.ARMS])
            xs += list(-(dg - dg.mean()) / (dg.std() + 1e-9))
            for t in range(4):
                ys[t] += list((sg[:, t] - sg[:, t].mean()) / (sg[:, t].std() + 1e-9))
        t2 = [spearmanr(xs, y)[0] for y in ys]
        print(f"{nm:8s}               " + " ".join(f"{x:8.3f}" for x in t1) + "  |              " +
              " ".join(f"{x:8.3f}" for x in t2))


if __name__ == "__main__":
    main()
