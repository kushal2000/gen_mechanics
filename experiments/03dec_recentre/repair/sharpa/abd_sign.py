"""Sign of each SHARPA MCP_AA joint: fingertip w-angle (deg, about the finger base, in the palm plane) at q = +10 deg."""
import sys, json, math, numpy as np, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R))
from isaacsimenvs.common.robots import get_robot_spec
f = sys.argv[1]; s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]
def ang(fi, cfg, b, j):
    r.update_cfg(cfg); base = (r.get_transform(r.joint_map[j].child, r.base_link)[:3, 3]) @ B.T
    tip = (r.get_transform(b, r.base_link) @ np.r_[s.fingertip_offsets[fi], 1])[:3] @ B.T; d = tip - base
    return math.degrees(math.atan2(d[1], d[2]))
z = {j: 0.0 for j in r.actuated_joint_names}
for fi, b in enumerate(s.fingertip_body_names):
    f_ = b.split("_")[1]
    if f_ == "thumb": continue
    j = f"left_{f_}_MCP_AA"; print(f_, "w-angle q=0 %.1f  q=+10 %.1f" % (ang(fi, z, b, j), ang(fi, {**z, j: math.radians(10)}, b, j)))
