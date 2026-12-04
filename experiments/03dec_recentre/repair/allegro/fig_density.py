"""Figure: training-pool density around each Allegro q = 0 joint token, v15 g19 vs v16 g18 (density.py numbers), and the
v16 policy's use of each joint on the gk asset (rollout_q.py: share of actions pinned at a window end).
-> debug_outputs/recentre_03dec/repair/allegro/token_density_v15_v16.png"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/allegro"
P = {k: np.load(O / f"pool_{k}.npz") for k in ("v15", "v16")}
sd = np.concatenate([P[k]["tok"] for k in P]).std(0) + 1e-9
X, s = tokens(R / "debug_outputs/recentre_03dec/cal2/allegro_gkc2.spec.json")
lab = ["roll", "MCP", "PIP", "DIP"] * 3 + ["opp", "t-roll", "t-flex", "t-flex"]
fing = ["F1"] * 4 + ["F2"] * 4 + ["F3"] * 4 + ["T"] * 4
den = {k: [np.mean(np.sqrt((((P[k]["tok"] - x) / sd) ** 2).sum(1)) < 1.5) * 1000 for x in X] for k in P}
fig, ax = plt.subplots(figsize=(9, 3.2)); x = np.arange(16)
ax.bar(x - 0.2, den["v15"], 0.4, color="#2C7BB6", label="v15 evo_xsec g19 (Allegro 1.71 goals/ep)")
ax.bar(x + 0.2, den["v16"], 0.4, color="#E66101", label="v16 evo_shell_motor g18 (Allegro 0.94)")
ax.set_xticks(x); ax.set_xticklabels([f"{f}\n{l}" for f, l in zip(fing, lab)], fontsize=7)
ax.set_ylabel("training joints within 1.5 sd\nof Allegro's token (per mille)", fontsize=8)
ax.set_title("Allegro q = 0 joint tokens: how many training-hand joints look like each one (400 hands per run)", fontsize=9)
ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(O / "token_density_v15_v16.png", dpi=140); print("->", O / "token_density_v15_v16.png")
