"""Fingertip pads vs the tip link's collision geometry (1 Dec 2026): for each finger at rest, in the canonical palm frame
(n grasp normal, w, l), the spec's fingertip point, the tip mesh's most distal point along the finger, and where the
point sits across the tip (lateral w / n offsets from the mesh's distal centroid)."""
import sys, json, numpy as np, trimesh, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R)]
from coevolution.evolution.descriptors_v3 import _frames
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.finger_layout import finger_layout

def tip_points(urdf_path, link, r):
    pts = []
    for c in r.link_map[link].collisions:
        g = c.geometry; T = c.origin if c.origin is not None else np.eye(4)
        if g.mesh is not None:
            p = Path(g.mesh.filename); p = p if p.is_absolute() else Path(urdf_path).parent / p
            V = trimesh.load(str(p), force="mesh").vertices * (np.array(g.mesh.scale) if g.mesh.scale is not None else 1)
        elif g.box is not None:
            e = np.array(g.box.size) / 2; V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * e
        elif g.sphere is not None:
            V = trimesh.creation.icosphere(radius=g.sphere.radius).vertices
        elif g.cylinder is not None:
            V = trimesh.creation.cylinder(radius=g.cylinder.radius, height=g.cylinder.length).vertices
        else: continue
        pts.append((T[:3, :3] @ V.T).T + T[:3, 3])
    return np.concatenate(pts) if pts else None

for ref in sys.argv[1:]:
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; n_ax, w_ax, l_ax = (e / np.linalg.norm(e, axis=1)[:, None])
    c = np.asarray(s.palm_center_offset); B = np.stack([n_ax, w_ax, l_ax])
    r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=False)
    print(f"== {ref}")
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); off = np.asarray(s.fingertip_offsets[fi])
        pad = Mt[:3, :3] @ off + Mt[:3, 3]
        lastj = pose(child_of[s.hand_joint_names[joints[-1]]])[:3, 3]
        P = tip_points(s.urdf_path, tip, r)
        if P is None: print(f"  f{fi}: no collision geometry"); continue
        W = (Mt[:3, :3] @ P.T).T + Mt[:3, 3]
        d = pad - lastj; d /= np.linalg.norm(d)
        # finger direction: from last joint to the mesh's farthest point
        far = W[np.argmax((W - lastj) @ ((W - lastj).mean(0) / np.linalg.norm((W - lastj).mean(0))))]
        u = (far - lastj) / np.linalg.norm(far - lastj)
        s_along = (W - lastj) @ u; distal = W[s_along > s_along.max() - 0.008]          # the last 8 mm of the tip
        dc = distal.mean(0)
        to_pc = lambda v: B @ v * 1000
        print(f"  f{fi} {tip:22s} pad-rel-lastjoint {np.round(to_pc(pad - lastj)).astype(int)!s:16s} distal-tip-centre {np.round(to_pc(dc - lastj)).astype(int)!s:16s} "
              f"pad - tipcentre {np.round(to_pc(pad - dc)).astype(int)!s:14s} pad beyond mesh along finger {((pad - lastj) @ u - s_along.max()) * 1000:+.0f} mm")
