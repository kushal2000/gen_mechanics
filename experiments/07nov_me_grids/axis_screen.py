"""Which hand axes organise the policy's held-out scores? Screen the grid axes and candidate new ones.

    .venv_isaacsim/bin/python experiments/07nov_me_grids/axis_screen.py

For each candidate axis set: leave-one-out 10-NN regression of each held-out hand's goals per episode from the other
374 held-out hands (z-scored axes, Euclidean), for every arm's gen-11 policy; Spearman of prediction vs truth, mean
over the 7 arms, per task. Ties in 1-D are broken at random. Axes come from the design (hand_sampler grammar), not the
cell name, so the grid axes enter as continuous values.
"""
import json

import numpy as np
from scipy.stats import spearmanr

import descriptor_alignment as A

rng = np.random.default_rng(0)


def axes(design, niche):
    t, _ = A.dvn.finger_tokens(design)
    F = design["fingers"]
    f, m, gap, kn, reach = niche.split("_")[:5]
    kinds = [((int(j["axis"][0]) - int(fi.get("roll", 0))) % 180 != 0) for fi in F for j in fi["joints"]]
    lens = [sum(j["length"] for j in fi["joints"]) for fi in F]
    tips = []
    for row in t:
        n = int(round(row[-1] * 5))
        s = row[12 * (n - 1): 12 * n]
        tips.append(s[0:3] + s[6:9])                        # last joint point + its link = fingertip (per 100 mm)
    tips = np.array(tips)
    bases = np.array([row[0:3] for row in t])
    rng_lim = [row[12 * k + 10] - row[12 * k + 9] for row in t for k in range(5) if row[12 * k + 11] > 0]
    ang = np.sort(np.mod(np.degrees(np.arctan2(bases[:, 2], bases[:, 1])), 360))
    gaps = np.diff(np.r_[ang, ang[0] + 360])
    return {"fingers": len(F), "motors": len(kinds), "layout gap": gaps.max(), "knuckle": KN[kn],
            "reach": np.linalg.norm(tips, axis=1).max(),
            "abduction joints": sum(kinds), "flexion joints": len(kinds) - sum(kinds),
            "max joints/finger": max(len(fi["joints"]) for fi in F), "total length": sum(lens),
            "length spread": np.std(lens), "mean limit range": np.mean(rng_lim),
            "base spread": np.linalg.norm(bases - bases.mean(0), axis=1).mean(),
            "tip spread": np.linalg.norm(tips - tips.mean(0), axis=1).mean(),
            "tip-palm height": -tips[:, 0].mean()}


KN = {"kn1dof": 0, "knFA": 1, "knAF": 2}


def t1(X, score):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = X + rng.normal(scale=1e-6, size=X.shape)
    d = ((X[:, None] - X[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, 1)[:, :10]
    return np.nanmean([[spearmanr(s[nn, t].mean(1), s[:, t])[0] for t in range(4)] for s in score], 0)


def main():
    held = json.loads((A.HELD / "manifest.json").read_text())["hands"]
    spec2id = {h["spec"]: h["id"] for h in held}
    hid = [h["id"] for h in held]
    rows = [axes(json.loads((A.REPO / h["spec"]).read_text())["design"], h["niche"]) for h in held]
    names = list(rows[0])
    V = np.array([[r[n] for n in names] for r in rows], float)
    score = []
    for a in A.ARMS:
        cols = []
        for t in A.TASKS:
            H = json.loads((A.EVAL / f"{a}_g11" / f"{t}.json").read_text())["hands"]
            v = {spec2id[s]: x["goals_per_episode"] for s, x in H.items()}
            cols.append([v[i] for i in hid])
        score.append(np.array(cols).T)
    col = {n: k for k, n in enumerate(names)}
    grid = ["fingers", "motors", "layout gap", "knuckle", "reach"]
    show = lambda lab, r: print(f"  {lab:44s} " + " ".join(f"{x:6.3f}" for x in r) + f"  {np.mean(r):6.3f}")
    print(f"  {'axes':44s} " + " ".join(f"{t[4:9]:>6s}" for t in A.TASKS) + "    mean")
    show("grid (5, continuous)", t1(V[:, [col[n] for n in grid]], score))
    print("single axes:")
    for n in names:
        show(n, t1(V[:, [col[n]]], score))
    print("grid minus one:")
    for n in grid:
        show(f"- {n}", t1(V[:, [col[x] for x in grid if x != n]], score))
    print("grid plus one:")
    for n in names:
        if n not in grid:
            show(f"+ {n}", t1(V[:, [col[x] for x in grid + [n]]], score))
    chosen, best = [], -1
    print("greedy forward selection from nothing:")
    while True:
        cand = [(np.mean(t1(V[:, [col[x] for x in chosen + [n]]], score)), n) for n in names if n not in chosen]
        if not cand:
            break
        s, n = max(cand)
        if s <= best + 0.005:
            break
        chosen.append(n); best = s
        show(" + ".join(chosen), t1(V[:, [col[x] for x in chosen]], score))


if __name__ == "__main__":
    main()
