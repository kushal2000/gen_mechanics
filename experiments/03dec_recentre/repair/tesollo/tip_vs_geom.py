"""Fingertip point vs the distal geometry: for each digit, where along the distal link (from the distal joint, along the
fingertip offset's direction) does the collision geometry of the tip body + its fixed children end, and where does the
spec's fingertip point sit? Grammar convention: the point sits at the end of the link segment (the capsule cap's centre).
    .venv_isaacsim/bin/python tip_vs_geom.py spec.json ..."""
import sys, numpy as np, yourdfpy, trimesh
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R)]
from isaacsimenvs.common.robots import get_robot_spec
for f in sys.argv[1:]:
    s = get_robot_spec(f); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    print("==", Path(f).name)
    for b, off in zip(s.fingertip_body_names, s.fingertip_offsets):
        off = np.asarray(off, float); d = off / np.linalg.norm(off); ext = []
        bodies = [b] + [J.child for J in r.joint_map.values() if J.parent == b and J.type == "fixed"]
        for bb in bodies:
            T = np.eye(4) if bb == b else [J for J in r.joint_map.values() if J.child == bb][0].origin
            for c in r.link_map[bb].collisions:
                g = c.geometry
                if g.mesh is None: continue
                m = trimesh.load(g.mesh.filename, force="mesh")
                if g.mesh.scale is not None: m.apply_scale(g.mesh.scale)
                M = T @ (c.origin if c.origin is not None else np.eye(4)); v = m.vertices @ M[:3, :3].T + M[:3, 3]
                ext.append((v @ d).max())
        width = None
        print(f"  {b:26s} tip point {np.linalg.norm(off)*1000:5.1f} mm   geometry ends {max(ext)*1000:5.1f} mm along it")
