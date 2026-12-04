"""SHARPA vs Wuji geometry at q = 0 in the palm frame (n, w, l) mm: palm-body extents, finger bases, tip positions, finger lengths."""
import sys, numpy as np, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/02dec_sharpa_kin"), str(R)]
import fig_human_vs_evolved as F
from isaacsimenvs.common.robots import get_robot_spec
for f in sys.argv[1:]:
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    import json; PB = json.load(open(f))["palm_body"]; print("==", Path(f).name, json.load(open(f))["palm_extents_ours"])
    pl = r.link_map[PB]; V = []
    for col in pl.collisions:
        m = F.mesh_of(col.geometry, s.urdf_path)
        if m is None: continue
        T = col.origin if col.origin is not None else np.eye(4); M = r.get_transform(PB, r.base_link)
        V.append(((M[:3, :3] @ (T[:3, :3] @ m.vertices.T + T[:3, 3:4]) + M[:3, 3:4]).T - c) @ B.T * 1000)
    V = np.concatenate(V); print(" palm body n %.0f..%.0f  w %.0f..%.0f  l %.0f..%.0f" % (V[:,0].min(), V[:,0].max(), V[:,1].min(), V[:,1].max(), V[:,2].min(), V[:,2].max()))
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names)
    for b, off in zip(s.fingertip_body_names, s.fingertip_offsets):
        link, first = b, None
        while link in parent:
            if parent[link].name in act: first = parent[link].child
            link = parent[link].parent
        base = (r.get_transform(first, r.base_link)[:3, 3] - c) @ B.T * 1000
        tip = ((r.get_transform(b, r.base_link) @ np.r_[off, 1])[:3] - c) @ B.T * 1000
        print(f"  {b:18s} base {np.round(base,0)} tip {np.round(tip,0)} len {np.linalg.norm(tip-base):.0f}")
