"""Rest-pose gallery of grammar designs (29 Nov 2026): each design drawn from the grammar's own collision solids
(v3.finger_solids_mm: link boxes, fingertip capsules; the palm plate), coloured by joint kind -- flexion blue, abduction
red, twist green, skew purple -- in two views: the palm plane face-on (palm normal toward the viewer) and an oblique.

    .venv_isaacsim/bin/python experiments/29nov_v10_grammar/gallery_v10.py --specs a.spec.json b.spec.json ... --out x.png
    .venv_isaacsim/bin/python experiments/29nov_v10_grammar/gallery_v10.py --manifest <manifest.json> --sample 24 --out x.png
"""
import argparse, json, math, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from hand_sampler.grammar import v3
COL = {"flex": "#2f6fd6", "abd": "#d63b30", "roll": "#2e9e5b", "skew": "#8a4fd6", "bad": "#888888"}
SPH = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
SPH /= np.linalg.norm(SPH, axis=1)[:, None]


def hull_faces(P):
    h = ConvexHull(P)
    return [P[s] for s in h.simplices]


def draw(ax, hand, title, elev, azim):
    c = v3.palm_centre_mm(hand)
    O = v3.palm_outline_mm(hand) - c
    t = v3.PALM_THICKNESS_MM / 2
    palm = np.concatenate([np.column_stack([np.full(len(O), -t), O]), np.column_stack([np.full(len(O), t), O])])
    ax.add_collection3d(Poly3DCollection(hull_faces(palm), facecolor="#bdbdc2", edgecolor="none", alpha=0.9))
    allp = [palm]
    for f in hand.fingers:
        for jt, s in zip(f.joints, v3.finger_solids_mm(f, c)):
            if s is None:
                continue
            P, r = s
            if r > 0:
                P = np.concatenate([p + r * SPH for p in P])
            allp.append(P)
            ax.add_collection3d(Poly3DCollection(hull_faces(P), facecolor=COL.get(v3.kind_of(f, jt), "#888"),
                                                 edgecolor="none", alpha=0.95))
    A = np.concatenate(allp); lo, hi = A.min(0), A.max(0); m = (lo + hi) / 2; s = (hi - lo).max() / 2
    ax.set_xlim(m[0] - s, m[0] + s); ax.set_ylim(m[1] - s, m[1] + s); ax.set_zlim(m[2] - s, m[2] + s)
    ax.view_init(elev=elev, azim=azim); ax.set_axis_off(); ax.set_title(title, fontsize=7)


ap = argparse.ArgumentParser()
ap.add_argument("--specs", nargs="*", default=[]); ap.add_argument("--manifest"); ap.add_argument("--sample", type=int, default=24)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--cols", type=int, default=6); ap.add_argument("--out", required=True)
ap.add_argument("--grammar", default="v10")
a = ap.parse_args()
v3.configure(a.grammar)
items = [(Path(p).parent.name, p) for p in a.specs]
if a.manifest:
    hs = json.loads((R / a.manifest).read_text())["hands"]
    idx = np.random.default_rng(a.seed).permutation(len(hs))[: a.sample]
    items += [(hs[i]["id"], hs[i]["spec"]) for i in sorted(idx)]
n = len(items); cols = min(a.cols, n) * 2 if n > 1 else 2; rows = math.ceil(n * 2 / cols)
fig = plt.figure(figsize=(cols * 1.9, rows * 2.1), facecolor="white")
for k, (name, sp) in enumerate(items):
    d = json.loads((R / sp).read_text())["design"]
    hand = v3.hand_from_dict(d if isinstance(d, dict) else json.loads(d))
    kinds = "".join("".join(v3.kind_of(f, j)[0] for j in f.joints) + " " for f in hand.fingers)
    draw(fig.add_subplot(rows, cols, 2 * k + 1, projection="3d"), hand, f"{name[:34]}\n{kinds}", elev=0, azim=0)
    draw(fig.add_subplot(rows, cols, 2 * k + 2, projection="3d"), hand, "oblique", elev=35, azim=-50)
fig.suptitle("flexion blue · abduction red · twist green · skew purple   (left of each pair: palm face-on)", fontsize=9)
fig.tight_layout(); Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=110, facecolor="white")
print("->", a.out)
