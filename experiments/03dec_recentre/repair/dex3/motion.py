"""In-motion view (3 Dec 2026): each hand's q = 0 silhouette (face-on w-l, side l-n) with every digit's fingertip path when
its joints sweep the REACHABLE command range (the policy's -30..90 deg window around the joint zero, clamped to the
limits), one joint at a time, the others at 0. Dots = the tip at the window ends; the pen is drawn 135 mm along +n.
    .venv_isaacsim/bin/python motion.py out.png spec.json ..."""
import sys, math
from pathlib import Path
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
COLS = ["#E66101", "#2C7BB6", "#1A9641", "#7B3294", "#008080", "#B8860B"]
out, files = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(2, len(files), figsize=(3.0 * len(files), 6.4), squeeze=False)
for j, f in enumerate(files):
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    T = F.hand_triangles(f); V.poly(axes[0, j], T, 1, 2, "#BBBBBB"); V.poly(axes[1, j], T, 2, 0, "#BBBBBB")
    zero = {k: 0.0 for k in r.actuated_joint_names}; parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names)
    for fi, (b, off) in enumerate(zip(s.fingertip_body_names, s.fingertip_offsets)):
        link, chain = b, []
        while link in parent:
            if parent[link].name in act: chain.insert(0, parent[link].name)
            link = parent[link].parent
        for k, jn in enumerate(chain):
            J = r.joint_map[jn]; lo, hi = max(J.limit.lower, math.radians(-30)), min(J.limit.upper, math.radians(90))
            pts = []
            for q in np.linspace(lo, hi, 40):
                r.update_cfg({**zero, jn: q}); pts.append((((r.get_transform(b, r.base_link) @ np.r_[off, 1])[:3]) - c) @ B.T * 1000)
            P = np.array(pts); ls = ["-", "--", ":", "-."][k % 4]
            axes[0, j].plot(P[:, 1], P[:, 2], ls, color=COLS[fi % 6], lw=1.3); axes[1, j].plot(P[:, 2], P[:, 0], ls, color=COLS[fi % 6], lw=1.3)
            axes[0, j].plot(P[[0, -1], 1], P[[0, -1], 2], "o", color=COLS[fi % 6], ms=2.5); axes[1, j].plot(P[[0, -1], 2], P[[0, -1], 0], "o", color=COLS[fi % 6], ms=2.5)
        r.update_cfg(zero)
    axes[1, j].add_patch(plt.Circle((0, 135), 6, color="#D7191C", alpha=0.6))
    axes[0, j].set_title(Path(f).name.replace(".spec.json", ""), fontsize=8)
    axes[0, j].set_xlim(-170, 120); axes[0, j].set_ylim(-150, 190); axes[1, j].set_xlim(-150, 190); axes[1, j].set_ylim(-60, 160); axes[1, j].invert_yaxis()
    for ax in axes[:, j]: ax.set_aspect("equal"); ax.tick_params(labelsize=5); ax.plot(0, 0, "k+", ms=6)
axes[0, 0].set_ylabel("palm face-on (w, l) mm", fontsize=7); axes[1, 0].set_ylabel("side (l, n; pen = red dot, n = 135) mm", fontsize=7)
fig.suptitle("Reachable tip paths: each joint swept over (-30..90 deg window) ∩ limits, others at 0; thumb orange; line style = joint order", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=140); print("->", out)
