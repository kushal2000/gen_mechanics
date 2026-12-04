"""Tesollo fbf vs the best variant (tip41_n16) at q = 0, face-on and side-on, with the spec's fingertip points (red x)
and the mount / palm centre (+); Wuji for reference.  .venv_isaacsim/bin/python fig_tips.py out.png spec.json ..."""
import sys, numpy as np, yourdfpy
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/02dec_sharpa_kin"), str(R)]
import viz_recentre as V  # noqa: E402
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
out, files = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(2, len(files), figsize=(3.2 * len(files), 6.0), squeeze=False)
for j, f in enumerate(files):
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    r.update_cfg({q: 0.0 for q in r.actuated_joint_names})
    tips = np.array([(((r.get_transform(b, r.base_link) @ np.r_[o, 1])[:3]) - c) @ B.T * 1000 for b, o in zip(s.fingertip_body_names, s.fingertip_offsets)])
    T = F.hand_triangles(f); V.poly(axes[0, j], T, 1, 2, "#2C7BB6"); V.poly(axes[1, j], T, 2, 0, "#2C7BB6")
    axes[0, j].plot(tips[:, 1], tips[:, 2], "rx", ms=7, mew=2); axes[1, j].plot(tips[:, 2], tips[:, 0], "rx", ms=7, mew=2)
    axes[1, j].axhline(0, color="k", lw=.5); axes[1, j].plot(0, 135, "o", color="#E66101", ms=8)
    axes[0, j].set_xlim(-170, 120); axes[0, j].set_ylim(-110, 190); axes[0, j].set_title(Path(f).name.replace(".spec.json", ""), fontsize=9)
    axes[1, j].set_xlim(-80, 190); axes[1, j].set_ylim(-50, 145); axes[1, j].invert_yaxis()
    for ax in axes[:, j]: ax.set_aspect("equal"); ax.tick_params(labelsize=6); ax.plot(0, 0, "k+", ms=9, mew=1.5)
axes[0, 0].set_ylabel("face-on (w, l) mm", fontsize=8); axes[1, 0].set_ylabel("side (l, n) mm; pen (orange) at n = 135", fontsize=8)
fig.suptitle("q = 0: red x = fingertip point the policy is told (distal link-vector token), + = mount / palm centre", fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=140); print("->", out)
