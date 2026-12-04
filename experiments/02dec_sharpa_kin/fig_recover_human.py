"""Evolution also recovers human-like designs (2 Dec 2026): each human-like commercial hand (top row) and the two most
similar designs in v15's gen-16 population (same finger count; similarity from human_similarity.py), rotated about the
palm normal into the commercial hand's frame. Same renderer and one scale for every panel (fig_human_vs_evolved.py).
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/fig_human_vs_evolved.py  (helpers)
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/fig_recover_human.py"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; sys.path.insert(0, str(HERE))
import fig_human_vs_evolved as F  # noqa: E402
ps = F.ps
NEAR = int(__import__("os").environ.get("NEAR", "2"))
SRC = sys.argv[1] if len(sys.argv) > 1 else "human_similarity.json"
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "recover_human_designs"


def rot(tris, deg):
    t = np.deg2rad(deg); M = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return tris @ M.T


def main():
    S = json.load(open(HERE / SRC))
    ps.configure(scale=1.0)
    names = [n for n, _ in F.HUMAN]
    fig, axes = plt.subplots(1 + NEAR, len(names), figsize=(ps.COLUMN_WIDTH * 2, 1.6 * (1 + NEAR)), gridspec_kw=dict(wspace=0.02, hspace=0.25))
    T = {}
    for n, ref in F.HUMAN:
        T[n] = F.hand_triangles(ref)
        for k, r in enumerate(S["nearest"][n][:NEAR]):
            T[(n, k)] = rot(F.hand_triangles(str(R / r["spec"])), r["rot_deg"])
    allp = np.concatenate([t.reshape(-1, 3) for t in T.values()])
    m = np.abs(allp[:, 1:]).max(0) * 1.03
    F.LIM = ((-m[0], m[0]), (-m[1], m[1]))
    for j, n in enumerate(names):
        F.draw(axes[0, j], T[n], n, ps.COLORS["foil"])
        for k, r in enumerate(S["nearest"][n][:NEAR]):
            F.draw(axes[1 + k, j], T[(n, k)], f"distance {r['dist']:.2f} | gen {int(r['id'][1:5]) if r['id'][0] == 'g' else 0}", ps.COLORS["hero"])
    for i, lab in enumerate(["Commercial", "Closest\nevolved", "2nd closest\nevolved"][: 1 + NEAR]):
        axes[i, 0].text(-0.08, 0.5, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=7.5, weight="bold")
    fig.text(0.5, 0.01, "Distance: finger-by-finger base + tip layout, scale-free, same finger count; LEAP-Allegro 0.21, Wuji-SHARPA 0.42.",
             ha="center", fontsize=6, color=ps.COLORS["muted_ink"])
    ps.save_figure(fig, R / "debug_outputs/coevolve/reports" / OUTNAME, formats=("png",))


if __name__ == "__main__":
    main()
