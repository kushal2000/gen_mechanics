"""LEAP thumb flexion direction (4 Dec 2026): the thumb's collision geometry at q = 0 and with j14 = j15 = 45 deg, for
ctl (flexion curls the thumb IN the palm plane, toward the fingers) and ctr_t13 (thumb roll j13 re-zeroed +90: the same
flexion command curls it toward the pen, +n). Views: front (w, l) and end-on (w, n).
    .venv_isaacsim/bin/python fig_thumb_flex.py out.png"""
import sys
from pathlib import Path
import numpy as np, yourdfpy
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R), str(R / "experiments/02dec_sharpa_kin")]
import fig_human_vs_evolved as FH  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/leap"
def tris(sp, q):
    s = get_robot_spec(str(sp)); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True); r.update_cfg({j: q.get(j, 0.0) for j in r.actuated_joint_names})
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2; out = []
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link)
        for col in L.collisions:
            m = FH.mesh_of(col.geometry, s.urdf_path); T = col.origin if col.origin is not None else np.eye(4)
            V = ((M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T - c) @ B.T * 1000
            out.append((V[m.faces], "thumb" in link))
    return out
if __name__ == "__main__":
  fig, ax = plt.subplots(2, 2, figsize=(10, 8))
  for r, (name, sp) in enumerate((("ctl", O / "leap_ctl.spec.json"), ("ctr_t13", O / "leap_ctr_t13.spec.json"))):
      for k, (q, col) in enumerate((({}, "0.6"), ({"j14": np.radians(45), "j15": np.radians(45)}, "#D7191C"))):
          for c, (i, j, lab) in enumerate(((1, 2, "l"), (1, 0, "n (+ = pen)"))):
              for t, th in tris(sp, q):
                  if k == 1 and not th: continue
                  ax[r, c].add_collection(PolyCollection(t[:, :, [i, j]], facecolors=col, edgecolors="none", alpha=0.25 if k == 0 else 0.5))
              ax[r, c].set_aspect("equal"); ax[r, c].autoscale(); ax[r, c].set_xlabel("w (mm)"); ax[r, c].set_ylabel(f"{lab} (mm)")
              ax[r, c].set_title(f"{name}: grey q = 0, red thumb j14 = j15 = +45 deg ({'front' if c == 0 else 'end-on'})", fontsize=9)
  fig.tight_layout(); fig.savefig(sys.argv[1], dpi=120); print("->", sys.argv[1])
