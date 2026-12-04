"""recentre_views.png + the joint tokens drawn on top (3 Dec 2026, the user): per actuated joint its origin (dot: blue
flexion, red spread / abduction, by the canonical rule -- spread if its axis lies mostly along the palm normal n), its
axis (short black arrow, 12 mm) and its link (line to the next joint or the fingertip point, labelled in mm), all at q = 0
in the palm frame the policy sees. Front (w, l) and side (l, n) views; + = palm centre = wrist mount over the pen.
-> debug_outputs/recentre_03dec/recentre_joints.png"""
import sys
from pathlib import Path
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
FLEX, ABD = "#1F5FBF", "#D62728"


def tokens(ref):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    pf = lambda x: (np.asarray(x) - c) @ B.T * 1000  # noqa: E731
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); fingers = []
    for b, o in zip(s.fingertip_body_names, s.fingertip_offsets):
        chain, link = [], b
        while link in parent:
            J = parent[link]
            if J.name in act: chain.append(J)
            link = J.parent
        chain = chain[::-1]; pts = []
        for J in chain:
            M = r.get_transform(J.child, r.base_link)
            pts.append((pf(M[:3, 3]), B @ (M[:3, :3] @ np.asarray(J.axis, float))))
        tip = pf((r.get_transform(b, r.base_link) @ np.r_[o, 1.0])[:3])
        fingers.append((pts, tip))
    return fingers


def overlay(ax, fingers, a, b, label):
    for pts, tip in fingers:
        P = [p for p, _ in pts] + [tip]
        for k, (p, ax_) in enumerate(pts):
            q = P[k + 1]; L = np.linalg.norm(q - p)
            ax.plot([p[a], q[a]], [p[b], q[b]], color="black", lw=0.9, zorder=5)
            if label and L > 6:
                m = (p + q) / 2; ax.text(m[a] + 2, m[b], f"{L:.0f}", fontsize=4.6, color="black", zorder=7,
                                          bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.7))
            spread = abs(ax_[0]) > 0.7
            ax.scatter([p[a]], [p[b]], s=14, color=ABD if spread else FLEX, edgecolor="white", lw=0.5, zorder=6)
            d = ax_ * 12
            ax.annotate("", xy=(p[a] + d[a], p[b] + d[b]), xytext=(p[a], p[b]), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color="#222", lw=0.7, mutation_scale=5))
        ax.scatter([tip[a]], [tip[b]], s=12, marker="x", color="black", zorder=6, lw=0.8)


def main():
    fig, axes = plt.subplots(2, len(V.HANDS), figsize=(12, 7))
    for j, (name, ref, col) in enumerate(V.HANDS):
        T = F.hand_triangles(ref); Fk = tokens(ref)
        a0, a1 = axes[0, j], axes[1, j]
        V.poly(a0, T, 1, 2, col); V.poly(a1, T, 2, 0, col)
        for ax in (a0, a1):
            ax.collections[-1].set_alpha(0.35); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
            ax.axhline(0, color="#999", lw=0.5, ls=":"); ax.axvline(0, color="#999", lw=0.5, ls=":")
        overlay(a0, Fk, 1, 2, True); overlay(a1, Fk, 2, 0, False)
        a0.plot(0, 0, "k+", ms=11, mew=1.6); a1.plot(0, 0, "k+", ms=11, mew=1.6)
        a0.set_xlim(-140, 110); a0.set_ylim(-110, 180); a0.set_title(name.replace(": ", ":\n"), fontsize=7.5)
        a0.set_xlabel("w (mm)", fontsize=6.5); a0.set_ylabel("l, along fingers (mm)", fontsize=6.5)
        a1.add_patch(plt.Circle((0, 135), 6, color="#333")); a1.text(8, 135, "pen", fontsize=6, va="center")
        a1.set_xlim(-110, 180); a1.set_ylim(-60, 160); a1.invert_yaxis()
        a1.set_xlabel("l, along fingers (mm)", fontsize=6.5); a1.set_ylabel("n, grasp normal (mm)", fontsize=6.5)
    h = [plt.Line2D([], [], marker="o", ls="", color=FLEX, label="flexion joint"), plt.Line2D([], [], marker="o", ls="", color=ABD, label="spread / abduction joint"),
         plt.Line2D([], [], color="black", lw=0.9, label="link (to next joint / tip), length in mm"), plt.Line2D([], [], marker="x", ls="", color="black", label="fingertip point"),
         plt.Line2D([], [], marker=r"$\rightarrow$", ls="", color="#222", label="joint axis"), plt.Line2D([], [], marker="+", ls="", color="black", ms=9, label="palm centre = wrist mount over the pen")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(O / "recentre_joints.png", dpi=170); print("->", O / "recentre_joints.png")


if __name__ == "__main__":
    main()
