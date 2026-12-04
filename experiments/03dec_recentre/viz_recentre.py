"""Wuji vs SHARPA (as scored, and re-centred) in the palm frame (3 Dec 2026): front view (w across, l along the fingers)
and side view (l, n = grasp normal). Origin = the palm body origin the wrist holds over the pen; the pen starts 135 mm
along +n. Same scale everywhere. -> debug_outputs/recentre_03dec/recentre_views.png"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
HANDS = [("Wuji (scored as)", "wuji2_left_uniform_handonly_canoncmount", "#E08214"),
         ("SHARPA (scored as)", "sharpa_left_uniform_handonly_canonmount_lockcmcaa", "#C0392B"),
         ("SHARPA re-centred: knuckles as Wuji (+32 mm)", str(O / "sharpa_kn.spec.json"), "#2C7BB6"),
         ("SHARPA re-centred: thumb-knuckle mid as Wuji (+21 mm)", str(O / "sharpa_mid.spec.json"), "#6BAED6")]


def poly(ax, T, a, b, col):
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    k = 3 - a - b; sh = 0.45 + 0.55 * np.abs(nrm[:, k]); o = np.argsort(T[:, :, k].mean(1))
    base = np.array(matplotlib.colors.to_rgb(col))
    ax.add_collection(PolyCollection(T[o][:, :, [a, b]], facecolors=np.clip(base[None] * sh[o, None] + 0.15 * (1 - sh[o, None]), 0, 1), edgecolors="none"))


def main():
    fig, axes = plt.subplots(2, len(HANDS), figsize=(11, 6.4))
    for j, (name, ref, col) in enumerate(HANDS):
        T = F.hand_triangles(ref)                       # (n, w, l) mm, origin = palm centre = wrist mount
        a0, a1 = axes[0, j], axes[1, j]
        poly(a0, T, 1, 2, col)                           # front: w horizontal, l vertical
        poly(a1, T, 2, 0, col)                           # side: l horizontal, n vertical (pen below = +n)
        for ax in (a0, a1):
            ax.set_aspect("equal"); ax.tick_params(labelsize=6)
            ax.axhline(0, color="#999", lw=0.5, ls=":"); ax.axvline(0, color="#999", lw=0.5, ls=":")
        a0.plot(0, 0, "k+", ms=10, mew=1.5); a0.set_xlim(-140, 110); a0.set_ylim(-110, 180)
        a0.set_title(name, fontsize=7.5); a0.set_xlabel("w (mm)", fontsize=6.5); a0.set_ylabel("l, along fingers (mm)", fontsize=6.5)
        a1.plot(0, 0, "k+", ms=10, mew=1.5)
        a1.add_patch(plt.Circle((0, 135), 6, color="#333"))   # pen starts 135 mm along the grasp normal
        a1.text(8, 135, "pen", fontsize=6, va="center")
        a1.set_xlim(-110, 180); a1.set_ylim(-60, 160); a1.invert_yaxis()
        a1.set_xlabel("l, along fingers (mm)", fontsize=6.5); a1.set_ylabel("n, grasp normal (mm)", fontsize=6.5)
    fig.suptitle("+ = palm centre = point the wrist holds over the pen.  Top: palm face-on.  Bottom: side view, pen below the palm.",
                 fontsize=8)
    fig.tight_layout(); fig.savefig(O / "recentre_views.png", dpi=170); print("->", O / "recentre_views.png")


if __name__ == "__main__":
    main()
