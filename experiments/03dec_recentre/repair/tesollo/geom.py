"""Dex3 / Wuji geometry in the palm frame (n, w, l) mm: tip positions at q = 0 and with each joint moved +30 deg,
plus the signed rest tilt of each digit (+ = toward +n, the pen) and its in-plane direction.
    .venv_isaacsim/bin/python geom.py spec.json ..."""
import sys, math, numpy as np, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R)]
from isaacsimenvs.common.robots import get_robot_spec
for f in sys.argv[1:]:
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    print("==", Path(f).name, "B=", np.round(B, 3).tolist(), flush=True)
    P = lambda M, off=(0, 0, 0): (((M @ np.r_[off, 1])[:3]) - c) @ B.T * 1000
    zero = {j: 0.0 for j in r.actuated_joint_names}
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names)
    for b, off in zip(s.fingertip_body_names, s.fingertip_offsets):
        link, chain = b, []
        while link in parent:
            if parent[link].name in act: chain.insert(0, parent[link].name)
            link = parent[link].parent
        r.update_cfg(zero); base = P(r.get_transform(r.joint_map[chain[0]].child, r.base_link)); tip = P(r.get_transform(b, r.base_link), off)
        d = tip - base; tilt = math.degrees(math.asin(d[0] / np.linalg.norm(d))); az = math.degrees(math.atan2(d[1], d[2]))
        print(f" {b:24s} base {np.round(base)} tip {np.round(tip)} tilt {tilt:+.0f} in-plane dir atan2(w,l) {az:+.0f} deg")
        for j in chain:
            J = r.joint_map[j]; r.update_cfg({**zero, j: math.radians(30)}); t2 = P(r.get_transform(b, r.base_link), off)
            ax = (r.get_transform(J.child, r.base_link)[:3, :3] @ J.axis) @ B.T
            print(f"   {j:28s} lim [{math.degrees(J.limit.lower):+.0f},{math.degrees(J.limit.upper):+.0f}] axis(nwl) {np.round(ax, 2)}  +30deg: tip moves {np.round(t2 - tip)}")
        r.update_cfg(zero)
