"""Design gallery, one design per row (30 Nov 2026): palm face-on, side and oblique views of the rest pose, each finger in
its own colour (fixed order), joints marked by kind -- o flexion, s abduction, D skew, ^ twist -- and a title with the
design's niche, own score and joints per finger. Solids from v3.finger_solids_mm (link boxes, tip capsules; palm plate).

    .venv_isaacsim/bin/python experiments/29nov_v10_grammar/gallery_rows.py --specs a.spec.json ... --titles "..." ... --out x.png
"""
import argparse, json, math, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from hand_sampler.grammar import v3
FING = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
KIND_COL = {"flex": "#257de0", "abd": "#ec4647", "skew": "#6a4ce2", "roll": "#00b894"}
BY_KIND = False
MK = {"flex": "o", "abd": "s", "skew": "D", "roll": "^"}
SPH = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
SPH /= np.linalg.norm(SPH, axis=1)[:, None]
VIEWS = [("palm face-on", 0, 0), ("oblique", 30, -55)]   # side-on is a line: fingers lie in the palm plane at rest


def draw(ax, hand, elev, azim, title):
    c = v3.palm_centre_mm(hand); O = v3.palm_outline_mm(hand) - c; t = v3.PALM_THICKNESS_MM / 2
    palm = np.concatenate([np.column_stack([np.full(len(O), -t), O]), np.column_stack([np.full(len(O), t), O])])
    h = ConvexHull(palm); ax.add_collection3d(Poly3DCollection([palm[s] for s in h.simplices], facecolor="#9a9aa0", edgecolor="none", alpha=0.85))
    allp = [palm]
    for fi, f in enumerate(hand.fingers):
        col = FING[fi % len(FING)]
        for jt, s in zip(f.joints, v3.finger_solids_mm(f, c)):
            if BY_KIND: col = KIND_COL.get(v3.kind_of(f, jt), "#888888")
            if s is None: continue
            P, r = s
            if r > 0: P = np.concatenate([p + r * SPH for p in P])
            hh = ConvexHull(P); ax.add_collection3d(Poly3DCollection([P[x] for x in hh.simplices], facecolor=col, edgecolor="none", alpha=0.55))
            allp.append(P)
        B = v3.finger_frame(f); p = np.array([0.0, f.y - c[0], f.z - c[1]])
        for jt in f.joints:                                  # joint markers at q = 0, along the finger
            k = v3.kind_of(f, jt)
            if not BY_KIND: ax.scatter(*p, marker=MK.get(k, "x"), s=26, color="#191919", edgecolors="white", linewidths=0.6, depthshade=False, zorder=10)
            p = p + jt.length * B[:, 0]
    A = np.concatenate(allp); lo, hi = A.min(0), A.max(0); m = (lo + hi) / 2; sz = (hi - lo).max() / 2
    ax.set_xlim(m[0] - sz, m[0] + sz); ax.set_ylim(m[1] - sz, m[1] + sz); ax.set_zlim(m[2] - sz, m[2] + sz)
    ax.view_init(elev=elev, azim=azim); ax.set_axis_off(); ax.set_title(title, fontsize=9, color="#666666")
    ax.set_box_aspect(None, zoom=float(__import__("os").environ.get("GALLERY_ZOOM", "1.9")))


ap = argparse.ArgumentParser(); ap.add_argument("--specs", nargs="+", required=True); ap.add_argument("--titles", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--suptitle", default="")
ap.add_argument("--top-only", action="store_true", help="palm face-on view only, designs in a grid")
ap.add_argument("--cols", type=int, default=2)
ap.add_argument("--view", choices=("top", "oblique"), default="top", help="with --top-only: which single view per design")
ap.add_argument("--by-kind", action="store_true", help="colour links by their joint kind (flexion blue, abduction red, skew violet, twist green)")
a = ap.parse_args()
BY_KIND = a.by_kind
v3.configure("v10")
n = len(a.specs)
if a.top_only:
    VIEWS = [VIEWS[0 if a.view == "top" else 1]]
    rows_ = math.ceil(n / a.cols); fig = plt.figure(figsize=(6 * a.cols, 5.2 * rows_), facecolor="white")
else:
    fig = plt.figure(figsize=(10, 3.4 * n), facecolor="white")
for r, (sp, tt) in enumerate(zip(a.specs, a.titles)):
    d = json.loads((R / sp).read_text())["design"]; hand = v3.hand_from_dict(d if isinstance(d, dict) else json.loads(d))
    for c_, (vn, el, az) in enumerate(VIEWS):
        ax = (fig.add_subplot(math.ceil(n / a.cols), a.cols, r + 1, projection="3d") if a.top_only
              else fig.add_subplot(n, len(VIEWS), r * len(VIEWS) + c_ + 1, projection="3d"))
        draw(ax, hand, el, az, "" if a.top_only else vn)
        if c_ == 0:
            ax.text2D(0.0, 1.02 if a.top_only else 1.08, tt, transform=ax.transAxes, fontsize=10, color="#191919", fontweight="bold", va="bottom")
fig.suptitle(a.suptitle + ("\nlinks coloured by their joint: flexion blue, abduction red, skew violet, twist green" if BY_KIND else "\nfinger colours in fixed order (blue, orange, aqua, yellow, pink, violet) · joints: circle flexion, square abduction, diamond skew, triangle twist"),
             fontsize=10, color="#191919", y=1.0 + 0.25 / n)
fig.tight_layout(rect=(0, 0, 1, 1), h_pad=2.5); fig.savefig(a.out, dpi=110, facecolor="white", bbox_inches="tight"); print("->", a.out)
