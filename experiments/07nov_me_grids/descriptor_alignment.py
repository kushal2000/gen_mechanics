"""Does a learned descriptor space line up with what the policy cares about better than the MAP-Elites axes?

    .venv_isaacsim/bin/python experiments/07nov_me_grids/descriptor_alignment.py

Spaces, one vector per hand design:
  me      the archive's five axes from the cell name: fingers, motor bin, layout gap bin, reach class (ordinal) and
          knuckle type (one-hot)
  raw     the value net's per-finger tokens (joint points, axes, link vectors, limits), mean + max pooled over
          fingers, plus finger and motor counts
  ae      an 8-d autoencoder latent of raw, fit on every design any arm made (AURORA-style, unsupervised)
  vn      the gen-0 value net's pooled embedding (the 256 units before its output layer): supervised on gen-0
          training returns (saved under mome_cap/gen_0000; every arm forks the same gen 0), blind to later policies
  random  8-d Gaussian noise per hand (the floor)
Each space is z-scored per dimension before distances.

Tests, on the 375 held-out hands:
  T1 neighbours   leave-one-out 10-NN regression of each held-out hand's goals per episode from the other held-out
                  hands, for each arm's gen-11 policy; Spearman of prediction vs truth, per task, mean over arms.
                  High means hands that are close in the space get similar scores from the policy.
  T2 coverage     per arm and gen 5-11: each held-out hand's mean distance to its 5 nearest training hands of that
                  gen. (a) per hand: Spearman of -distance vs the hand's score with that gen's policy, mean over
                  (arm, gen). (b) per arm: mean distance vs mean held-out score across the 7 arms, each gen
                  centred, pooled Spearman. High means the training set covering a hand predicts the policy doing
                  well on it.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/05nov_noevolution/studies")]
import design_value_net as dvn  # noqa: E402

CAMP = REPO / "debug_outputs/me_grids/campaign_ptn"
EVAL = REPO / "debug_outputs/me_grids/eval"
HELD = REPO / "debug_outputs/me_grids/heldout"
ARMS = ["mtme", "mome", "lexicase", "mean", "mome_cap", "mome_cap_lp", "random_cap"]
TASKS = ["pen_spin", "pen_lift", "pen_flip_air", "pen_repose"]
GENS = range(5, 12)
REACH = {"tiny": 0, "mid": 1, "large": 2}
KNUCKLE = ["kn1dof", "knFA", "knAF"]
rng = np.random.default_rng(0)


def me_vec(niche):
    f, m, gap, kn, reach = niche.split("_")[:5]
    return [int(f[1:]), int(m[1:].split("-")[0]), int(gap[3:].split("-")[0]), REACH[reach]] + [kn == k for k in KNUCKLE]


def raw_vec(design):
    t, h = dvn.finger_tokens(design)
    return np.concatenate([t.mean(0), t.max(0), h])


def zscore(X, ref):
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    return (X - mu) / sd


def fit_ae(X, dim=8, steps=6000):
    import torch
    from torch import nn
    torch.manual_seed(0)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    enc = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, dim))
    dec = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, X.shape[1]))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3)
    for k in range(steps):
        b = Xt[torch.randint(len(Xt), (512,))]
        loss = ((dec(enc(b)) - b) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        recon = ((dec(enc(Xt)) - Xt) ** 2).mean().item()
    print(f"autoencoder: {len(X)} designs, {X.shape[1]} -> {dim}, reconstruction MSE {recon:.3f} (z-scored inputs)")
    return lambda Z: enc(torch.as_tensor(Z, dtype=torch.float32)).detach().numpy()


def vn_embed(designs):
    import torch
    net = dvn._net()
    sd = torch.load(CAMP / "mome_cap/gen_0000/value_net.pt", map_location="cpu")
    net.head[-1] = torch.nn.Linear(256, sd["head.3.weight"].shape[0])
    net.load_state_dict(sd); net.eval()
    out, grab = [], {}
    net.head[-1].register_forward_hook(lambda m, i, o: grab.__setitem__("e", i[0]))
    with torch.no_grad():
        for k in range(0, len(designs), 2048):
            net(*dvn.batch(designs[k:k + 2048]))
            out.append(grab["e"].numpy())
    return np.concatenate(out)


def knn_dist(A, B, k=5):
    d = ((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T).clip(min=0)
    return np.sqrt(np.sort(d, 1)[:, :k]).mean(1)


def main():
    held = json.loads((HELD / "manifest.json").read_text())["hands"]
    hid = [h["id"] for h in held]
    hdes = [json.loads((REPO / h["spec"]).read_text())["design"] for h in held]
    spec2id = {h["spec"]: h["id"] for h in held}
    score = {}                                              # (arm, gen) -> [375 x 4] goals per episode
    for a in ARMS:
        for g in GENS:
            cols = []
            for t in TASKS:
                H = json.loads((EVAL / f"{a}_g{g}" / f"{t}.json").read_text())["hands"]
                v = {spec2id[s]: x["goals_per_episode"] for s, x in H.items()}
                cols.append([v[i] for i in hid])
            score[a, g] = np.array(cols).T
    train = {}                                              # (arm, gen) -> (ids, designs, niches)
    pool = {}
    for a in ARMS:
        reg = json.loads((CAMP / a / "designs.json").read_text())
        for g in GENS:
            hs = json.loads((CAMP / a / f"gen_{g:04d}/manifest.json").read_text())["hands"]
            train[a, g] = [(h["id"], h["niche"]) for h in hs]
            for h in hs:
                pool.setdefault(h["id"], reg[h["id"]]["design"])
    ids = list(pool)
    print(f"{len(ids)} distinct trained designs across {len(ARMS)} arms, gens {GENS.start}-{GENS.stop - 1}")
    raw_all = np.array([raw_vec(pool[i]) for i in ids]); raw_h = np.array([raw_vec(d) for d in hdes])
    niche = {i: n for v in train.values() for i, n in v}
    me_all = np.array([me_vec(niche[i]) for i in ids], float); me_h = np.array([me_vec(h["niche"]) for h in held], float)
    ref_raw = np.vstack([raw_all, raw_h])
    ae = fit_ae(zscore(ref_raw, ref_raw))
    vn_all = vn_embed([pool[i] for i in ids]); vn_h = vn_embed(hdes)
    S = {"me": (me_all, me_h), "raw": (raw_all, raw_h),
         "ae": (ae(zscore(raw_all, ref_raw)), ae(zscore(raw_h, ref_raw))), "vn": (vn_all, vn_h),
         "random": (rng.normal(size=(len(ids), 8)), rng.normal(size=(len(hid), 8)))}
    S = {k: (zscore(A, np.vstack([A, B])), zscore(B, np.vstack([A, B]))) for k, (A, B) in S.items()}
    row = {i: k for k, i in enumerate(ids)}

    print("\nT1 neighbours: Spearman of 10-NN prediction vs truth on held-out hands, gen-11 policies, mean over arms")
    print(f"{'space':8s} " + " ".join(f"{t[4:]:>9s}" for t in TASKS) + f" {'mean':>7s}")
    for k, (_, B) in S.items():
        d = ((B[:, None] - B[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
        nn_ = np.argsort(d, 1)[:, :10]
        r = np.array([[spearmanr(score[a, 11][nn_, t].mean(1), score[a, 11][:, t])[0] for t in range(4)] for a in ARMS])
        r = np.nanmean(r, 0)
        print(f"{k:8s} " + " ".join(f"{x:9.3f}" for x in r) + f" {np.nanmean(r):7.3f}")

    print("\nT2a coverage per hand: Spearman(-distance to 5 nearest training hands, score), mean over arm x gen")
    print("T2b coverage per arm: Spearman(-mean distance, mean score) across arms, gens 5-11 centred and pooled")
    print(f"{'space':8s} " + " ".join(f"{t[4:]:>9s}" for t in TASKS) + " | " + " ".join(f"{t[4:]:>9s}" for t in TASKS))
    for k, (A, B) in S.items():
        per_hand, arm_d, arm_s = [], {}, {}
        for (a, g), hs in train.items():
            D = knn_dist(B, A[[row[i] for i, _ in hs]])
            sc = score[a, g]
            per_hand.append([spearmanr(-D, sc[:, t])[0] for t in range(4)])
            arm_d[a, g], arm_s[a, g] = D.mean(), sc.mean(0)
        pa = np.nanmean(np.array(per_hand), 0)
        xs, ys = [], [[] for _ in TASKS]
        for g in GENS:
            dg = np.array([arm_d[a, g] for a in ARMS]); sg = np.array([arm_s[a, g] for a in ARMS])
            xs += list(-(dg - dg.mean()) / (dg.std() + 1e-9))
            for t in range(4):
                ys[t] += list((sg[:, t] - sg[:, t].mean()) / (sg[:, t].std() + 1e-9))
        pb = [spearmanr(xs, y)[0] for y in ys]
        print(f"{k:8s} " + " ".join(f"{x:9.3f}" for x in pa) + " | " + " ".join(f"{x:9.3f}" for x in pb))
        print(f"         gen-11 mean distance per arm: " + ", ".join(f"{a} {arm_d[a, 11]:.2f}" for a in ARMS))


if __name__ == "__main__":
    main()
