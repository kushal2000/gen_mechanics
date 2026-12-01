"""Collision geometry in the canonical palm frame (n grasp normal, w, l; mm from the palm centre) at rest, per link of a
hand: the palm collider's extent, each finger link's hull extent and its thickness across the finger (1 Dec 2026)."""
import sys, numpy as np, trimesh, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from coevolution.evolution.descriptors_v3 import _frames
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.finger_layout import finger_layout
from tip_check import tip_points
for ref in sys.argv[1:]:
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = np.asarray(s.palm_center_offset)
    r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=False)
    def pts(link):
        P = tip_points(s.urdf_path, link, r)
        if P is None: return None
        M = pose(link) if link != s.palm_body_name else np.eye(4)
        return ((M[:3, :3] @ P.T).T + M[:3, 3] - c) @ B.T * 1000
    P = pts(s.palm_body_name)
    print(f"== {ref}  palm collider n [{P[:,0].min():.0f},{P[:,0].max():.0f}] w [{P[:,1].min():.0f},{P[:,1].max():.0f}] l [{P[:,2].min():.0f},{P[:,2].max():.0f}]  (n>0 = grasp side)")
    for fi, js in enumerate(finger_layout(s).fingers):
        row = []
        for j in js:
            L = pts(child_of[s.hand_joint_names[j]])
            if L is None: row.append("-"); continue
            row.append(f"n[{L[:,0].min():.0f},{L[:,0].max():.0f}] w[{L[:,1].min():.0f},{L[:,1].max():.0f}] l[{L[:,2].min():.0f},{L[:,2].max():.0f}]")
        print(f"   f{fi}: " + " | ".join(row))
