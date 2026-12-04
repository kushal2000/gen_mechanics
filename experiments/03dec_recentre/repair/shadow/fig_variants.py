"""Shadow variants at q = 0 (4 Dec 2026): end-on (w, n; + n = pen side) and front (w, l) views of the collision geometry
in the palm frame, thumb links red; Wuji for reference.   .venv_isaacsim/bin/python fig_variants.py out.png name [name ...]"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R / "experiments/03dec_recentre/repair/leap"))
import fig_thumb_flex as FT  # noqa: E402  (palm-frame collision triangles, mm; correct column frame)
import yourdfpy  # noqa: E402


def tris(sp, q):
    s = FT.get_robot_spec(str(sp)); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    r.update_cfg({j: q.get(j, 0.0) for j in r.actuated_joint_names})
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2; out = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = FT.FH.mesh_of(col.geometry, s.urdf_path); T = col.origin if col.origin is not None else np.eye(4)
            V = ((M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T - c) @ B.T * 1000
            out.append((V[m.faces], "thumb" in link or link.startswith("th")))
    return out
O = R / "debug_outputs/recentre_03dec/repair/shadow"
V = [(n, O / f"shadow_{n}.spec.json") for n in sys.argv[2:]] + [("Wuji", R / "debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json")]
fig, ax = plt.subplots(2, len(V), figsize=(3.6 * len(V), 7))
for c, (name, sp) in enumerate(V):
    T = tris(sp, {})
    for r, (i, j, lab) in enumerate(((1, 0, "n (+ = pen)"), (1, 2, "l"))):
        for t, th in T: ax[r, c].add_collection(PolyCollection(t[:, :, [i, j]], facecolors="#D7191C" if th else "0.55", edgecolors="none", alpha=0.3))
        ax[r, c].set_aspect("equal"); ax[r, c].autoscale(); ax[r, c].set_xlabel("w (mm)"); ax[r, c].set_ylabel(f"{lab} (mm)")
        ax[r, c].axhline(0, color="k", lw=0.4); ax[r, c].axvline(0, color="k", lw=0.4); ax[r, c].set_title(f"{name} ({'end-on' if r == 0 else 'front'})", fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110); print("->", sys.argv[1])
