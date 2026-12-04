"""q = 0 views (palm face-on and side-on) of Wuji, SHARPA fbf and the SHARPA repair variants given on the command line.
    .venv_isaacsim/bin/python viz_variants.py out.png spec.json ..."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
out, files = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(2, len(files), figsize=(2.6 * len(files), 5.6), squeeze=False)
for j, f in enumerate(files):
    T = F.hand_triangles(f); name = Path(f).name.replace(".spec.json", "")
    V.poly(axes[0, j], T, 1, 2, "#2C7BB6"); V.poly(axes[1, j], T, 2, 0, "#2C7BB6")
    axes[0, j].set_xlim(-170, 120); axes[0, j].set_ylim(-110, 190); axes[0, j].set_title(name, fontsize=8)
    axes[1, j].set_xlim(-110, 190); axes[1, j].set_ylim(-70, 90); axes[1, j].invert_yaxis()
    for ax in axes[:, j]: ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=6)
axes[0, 0].set_ylabel("palm face-on (w, l) mm", fontsize=7); axes[1, 0].set_ylabel("side (l, n; pen side down) mm", fontsize=7)
fig.suptitle("q = 0 poses (+ = palm centre / mount)", fontsize=9); fig.tight_layout(); fig.savefig(out, dpi=140); print("->", out)
