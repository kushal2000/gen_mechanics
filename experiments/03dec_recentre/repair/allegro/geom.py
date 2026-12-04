"""Per-link collision extents (palm frame n, w, l mm from the palm centre, at q = 0) for Allegro vs Wuji: palm thickness,
finger widths, thumb placement.   .venv_isaacsim/bin/python geom.py [spec ...]"""
import sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
specs = sys.argv[1:] or [str(R / f"debug_outputs/recentre_03dec/cal2/{h}_gkc2.spec.json") for h in ("allegro", "wuji2")]
for sp in specs:
    s = get_robot_spec(sp); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    print(f"== {Path(sp).name}")
    for link, L in r.link_map.items():
        M = r.get_transform(link, r.base_link); V = []
        for col in L.collisions:
            m = F.mesh_of(col.geometry, s.urdf_path)
            if m is None: continue
            T = col.origin if col.origin is not None else np.eye(4)
            V.append(((M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T - c) @ B.T * 1000)
        if V:
            V = np.concatenate(V); lo, hi = V.min(0), V.max(0)
            print(f"  {link:26s} n [{lo[0]:6.1f},{hi[0]:6.1f}]  w [{lo[1]:6.1f},{hi[1]:6.1f}]  l [{lo[2]:6.1f},{hi[2]:6.1f}]  size {np.round(hi-lo).astype(int)}")
