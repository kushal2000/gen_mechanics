"""P2 joint-zero check (3 Dec 2026): every calibrated vendor hand (fbf) at q = 0, palm face-on and side-on, same scale.
Grammar convention: at q = 0 each finger is straight along its facing (tilt out of the plate allowed).
-> debug_outputs/recentre_03dec/zero_pose_all.png"""
import glob, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
files = sorted(glob.glob(str(O / "fbf/*_fbf.spec.json")))
fig, axes = plt.subplots(2, len(files), figsize=(2.6 * len(files), 5.6))
for j, f in enumerate(files):
    T = F.hand_triangles(f); name = Path(f).name.replace("_fbf.spec.json", "")
    V.poly(axes[0, j], T, 1, 2, "#2C7BB6"); V.poly(axes[1, j], T, 2, 0, "#2C7BB6")
    axes[0, j].set_xlim(-170, 120); axes[0, j].set_ylim(-110, 190); axes[0, j].set_title(name, fontsize=8)
    axes[1, j].set_xlim(-110, 190); axes[1, j].set_ylim(-70, 90); axes[1, j].invert_yaxis()
    for ax in axes[:, j]: ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=6)
axes[0, 0].set_ylabel("palm face-on (w, l)", fontsize=7); axes[1, 0].set_ylabel("side (l, n; pen side down)", fontsize=7)
fig.suptitle("All calibrated hands at q = 0 (grammar convention: every finger straight)", fontsize=9)
fig.tight_layout(); fig.savefig(O / "zero_pose_all.png", dpi=160); print("->", O / "zero_pose_all.png")
