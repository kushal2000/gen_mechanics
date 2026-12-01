"""Exp 4 / Result 2 figure (1 Dec 2026): LEAP (anthropomorphic) next to v14's best designs, from the one closest to
anthropomorphic to progressively larger departures. Column 2: the design nearest to LEAP by the finger-matched kinematic
distance of closest_to_leap.py (pool: gens 14-19, own goals/ep >= 20), rendered with the gen-19 policy. Row 1: rest pose (q = 0) seen top-down (palm face-on), one fixed
scale for every hand, links coloured by joint kind (flexion blue, abduction red, skew violet, twist green; solids from
v3.finger_solids_mm, capsule tips; LEAP as its v10 grammar replica). Rows 2-3: frames from the v14 colour renders (same
camera; rest pose and in-hand, 30% into episode 1). Paper style (one-phase-paper/figures_drafts/paper_style.py).
    .venv_isaacsim/bin/python experiments/30nov_evals/fig_designs_vs_leap.py
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R), "/share/portal/kk837/one-phase-paper/figures_drafts"]
import paper_style as ps  # noqa: E402
from hand_sampler.grammar import v3  # noqa: E402
v3.configure("v10")
V = R / "debug_outputs/coevolve/v14/videos"; RUN = R / "debug_outputs/coevolve/v14/k5_allf"
COLS = [  # (clip, design id or None, title, caption)
    ("gen17/leap_left_uniform_handonly_canoncmount_abd30/colour/ep01_1goals.mp4", None, "LEAP Hand\n(Anthropomorphic)",
     "4 fingers (3 + thumb)\n16 joints, narrow spread\nfine-tuned: 44.7 goals/ep"),
    ("gen19/f4_g0018r05_001313/colour/ep01_8goals.mp4|gen19/f4_g0018r05_001313/colour/ep02_50goals.mp4", "g0018r05_001313", "Nearest to\nLEAP",
     "4 fingers: 3 + opposed thumb"),
    ("gen13/f6_g0012r05_026233/colour/ep01_2goals.mp4", "g0012r05_026233", "Extra digit,\nwrap-around",
     "6 fingers, spread > 240°"),
    ("gen17/f4_g0010r05_022461/colour/ep01_50goals.mp4", "g0010r05_022461", "Skewed\njoints",
     "4 fingers, mostly skewed joints"),
    ("gen17/f3_g0016r05_013505/colour/ep01_26goals.mp4", "g0016r05_013505", "Every digit\ndifferent",
     "3 fingers, no two alike"),
    ("gen17/f2_g0016r05_028575/colour/ep01_0goals.mp4", "g0016r05_028575", "Two-finger\ngripper",
     "2 fingers, dissimilar"),
]


LEAP_SPEC = "debug_outputs/coevolve/v14/commercial_snapped/leap_v10/leap_v10.spec.json"
KIND_COL = {"flex": "#2C7BB6", "abd": "#D7301F", "skew": "#6a4ce2", "roll": "#00b894"}


def solids(hand):
    from scipy.spatial import ConvexHull  # noqa: F401
    c = v3.palm_centre_mm(hand); O = v3.palm_outline_mm(hand) - c; t = v3.PALM_THICKNESS_MM / 2
    palm = np.concatenate([np.column_stack([np.full(len(O), -t), O]), np.column_stack([np.full(len(O), t), O])])
    out = [(palm, "#9a9aa0", 0.9)]
    sph = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
    sph /= np.linalg.norm(sph, axis=1)[:, None]
    for f in hand.fingers:
        for jt, so in zip(f.joints, v3.finger_solids_mm(f, c)):
            if so is None:
                continue
            P, r = so
            if r > 0:
                P = np.concatenate([q + r * sph for q in P])
            out.append((P, KIND_COL.get(v3.kind_of(f, jt), "#888888"), 0.7))
    return out


def draw_top(ax, S, half):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial import ConvexHull
    for P, col, al in S:
        h = ConvexHull(P); ax.add_collection3d(Poly3DCollection([P[x] for x in h.simplices], facecolor=col, edgecolor="none", alpha=al))
    A = np.concatenate([P for P, *_ in S]); m = (A.min(0) + A.max(0)) / 2
    ax.set_xlim(m[0] - half, m[0] + half); ax.set_ylim(m[1] - half, m[1] + half); ax.set_zlim(m[2] - half, m[2] + half)
    ax.view_init(elev=0, azim=0); ax.set_axis_off(); ax.set_box_aspect(None, zoom=1.35)


def frame(clip, frac):
    clip = clip.split("|")[0 if frac == 0.0 else -1]          # "rest clip|in-hand clip" when they differ
    cap = cv2.VideoCapture(str(V / clip)); n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frac * n)); ok, f = cap.read(); cap.release()
    return cv2.cvtColor(f[56:440, 128:512], cv2.COLOR_BGR2RGB)


def main():
    reg = json.loads((RUN / "designs.json").read_text())
    lab = {}
    for g in range(14, 20):
        for i, v in json.loads((RUN / f"gen_{g:04d}/labels.json").read_text()).items():
            lab[i] = v[0]
    ps.configure(scale=1.0)
    n = len(COLS)
    fig = plt.figure(figsize=(ps.TEXT_WIDTH, 4.55))
    gs = fig.add_gridspec(3, n, wspace=0.04, hspace=0.04)
    axes = np.array([[fig.add_subplot(gs[r + 1, k]) for k in range(n)] for r in range(2)])
    hands = [v3.hand_from_dict(json.loads((R / (LEAP_SPEC if did is None else reg[did]["spec"])).read_text())["design"]) for _, did, *_ in COLS]
    S = [solids(h) for h in hands]
    half = max(float((np.concatenate([P for P, *_ in s_]).ptp(0)[1:]).max()) for s_ in S) / 2 * 1.04
    tops = []
    for k in range(n):
        ax3 = fig.add_subplot(gs[0, k], projection="3d"); draw_top(ax3, S[k], half); tops.append(ax3)
    for k, (clip, did, title, cap) in enumerate(COLS):
        for r, frac in enumerate((0.0, 0.3)):
            ax = axes[r, k]; ax.imshow(frame(clip, frac)); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(k == 0); s.set_color(ps.COLORS["foil"]); s.set_linewidth(1.2)
        tops[k].set_title(title, fontsize=7.5, color=ps.COLORS["foil"] if k == 0 else ps.COLORS["hero"], pad=-2)
        if did:
            h = v3.hand_from_dict(reg[did]["design"]); nj = sum(len(f.joints) for f in h.fingers)
            cap = f"{cap}\n{nj} joints, {lab[did]:.1f} goals/ep"
        axes[1, k].set_xlabel(cap, fontsize=6, color=ps.COLORS["muted_ink"], labelpad=3)
    fig.text(0.012, 0.73, "rest, top-down", rotation=90, ha="center", va="center", fontsize=6.5, color=ps.COLORS["muted_ink"])
    from matplotlib.patches import Patch
    leg = [Patch(color=KIND_COL["flex"], label="Flexion joint (curl)"), Patch(color=KIND_COL["abd"], label="Abduction joint (side-to-side)"),
           Patch(color=KIND_COL["roll"], label="Twist joint (about the finger)"), Patch(color=KIND_COL["skew"], label="Skew joint (tilted hinge)"),
           Patch(color="#9a9aa0", label="Palm")]
    fig.legend(handles=leg, loc="center", bbox_to_anchor=(0.515, 0.672), ncol=5, frameon=False, fontsize=6, handlelength=1.2,
               columnspacing=1.4, title="Top row (rest pose, top-down, same scale; LEAP as grammar replica): link colour = joint type",
               title_fontsize=6)
    fig.text(0.515, 0.03, "Sim rows: colours only tell the fingers apart (one colour per finger); the box is the object.",
             ha="center", va="bottom", fontsize=6, color=ps.COLORS["muted_ink"])
    axes[0, 0].set_ylabel("rest", fontsize=6.5, color=ps.COLORS["muted_ink"])
    axes[1, 0].set_ylabel("in hand", fontsize=6.5, color=ps.COLORS["muted_ink"])
    fig.text(0.585, 0.995, "← closer to human          CoEvolve best designs (v14)          more different →",
             ha="center", va="top", fontsize=7, color=ps.COLORS["muted_ink"])
    fig.subplots_adjust(left=0.03, right=0.995, top=0.9, bottom=0.14)
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports/designs_vs_leap_v14", formats=("png",))


if __name__ == "__main__":
    main()
