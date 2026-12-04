"""XHand repair (4 Dec 2026): variants at q = 0, palm face-on (w, l) and side-on (l, n; pen side down), Wuji for
reference.   .venv_isaacsim/bin/python fig_variants.py <out.png> name[=spec.json] ...   (bare name -> xhand_<name>)"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/xhand"
out, items = sys.argv[1], sys.argv[2:]
specs = [(a.split("=")[0], a.split("=")[1] if "=" in a else str(O / f"xhand_{a}.spec.json")) for a in items]
fig, axes = plt.subplots(2, len(specs), figsize=(2.6 * len(specs), 5.6), squeeze=False)
for j, (name, f) in enumerate(specs):
    T = F.hand_triangles(f)
    V.poly(axes[0, j], T, 1, 2, "#2C7BB6"); V.poly(axes[1, j], T, 2, 0, "#2C7BB6")
    axes[0, j].set_xlim(-170, 120); axes[0, j].set_ylim(-110, 190); axes[0, j].set_title(name, fontsize=8)
    axes[1, j].set_xlim(-110, 190); axes[1, j].set_ylim(-70, 110); axes[1, j].invert_yaxis()
    for ax in axes[:, j]: ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=6)
axes[0, 0].set_ylabel("palm face-on (w, l) mm", fontsize=7); axes[1, 0].set_ylabel("side (l, n; pen side down) mm", fontsize=7)
fig.suptitle("XHand repair variants at q = 0", fontsize=9)
fig.tight_layout(); fig.savefig(O / out, dpi=150); print("->", O / out)
