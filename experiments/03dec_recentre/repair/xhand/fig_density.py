"""XHand repair (4 Dec 2026): figure for the v15 / v16 difference. (a) joints per finger in the training hands of
v15/evo_xsec:19 and v16/evo_shell_motor:18 (300 hands each; XHand's middle/ring/pinky have 2, its index and thumb 3,
Wuji's 4). (b) nearest-training-finger distance of each XHand / Wuji finger token (finger_pool.py).
-> debug_outputs/recentre_03dec/repair/xhand/finger_density_v15_v16.png      .venv_isaacsim/bin/python fig_density.py"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); from finger_pool import pool, fingers_of, ftok, tokens, R, O, NS  # noqa: E402
P = {k: pool(k) for k in ("v15", "v16")}; sdf = np.tile(P["v16"][2].std(0) + 1e-9, NS)
C = {"v15": "#E08214", "v16": "#2C7BB6"}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for i, k in enumerate(P):
    n = np.array([len(x) for x in P[k][1]]); sh = [np.mean(n == m) for m in (2, 3, 4, 5)]
    ax[0].bar(np.arange(4) + (i - .5) * .38, sh, .38, color=C[k], label=f"{k} training fingers")
    for m, s in zip((2, 3, 4, 5), sh): ax[0].text(m - 2 + (i - .5) * .38, s + .01, f"{s:.1%}", ha="center", fontsize=6)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["2\nXHand\nmid/ring/pinky", "3\nXHand\nindex, thumb", "4\nWuji", "5"], fontsize=7)
ax[0].set_ylabel("share of training fingers"); ax[0].set_title("(a) joints per finger", fontsize=9); ax[0].legend(fontsize=7, frameon=False)
labels, xs = [], 0
for h, sp in (("XHand", "debug_outputs/recentre_03dec/cal2/xhand_gkc2.spec.json"), ("Wuji", "debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json")):
    X, _ = tokens(R / sp)
    for t, ks in fingers_of(R / sp):
        q = ftok(X, ks).ravel()
        for i, k in enumerate(P):
            T = P[k][0]; d = np.sqrt((((T.reshape(len(T), -1) - q) / sdf) ** 2).sum(1)).min()
            ax[1].bar(xs + (i - .5) * .38, d, .38, color=C[k], label=k if xs == 0 else None)
        f = next(w for w in ("thumb", "index", "mid", "ring", "pinky") if w in t)
        labels.append(f"{h}\n{f}\n({len(ks)}j)"); xs += 1
ax[1].set_xticks(range(xs)); ax[1].set_xticklabels(labels, fontsize=6); ax[1].set_ylabel("NN distance (sd units)")
ax[1].set_title("(b) finger token to nearest training finger", fontsize=9); ax[1].legend(fontsize=7, frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(O / "finger_density_v15_v16.png", dpi=150); print("->", O / "finger_density_v15_v16.png")
