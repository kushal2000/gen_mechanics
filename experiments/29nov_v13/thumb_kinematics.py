"""Vendor thumb vs its grammar replica's (29 Nov 2026): per consecutive joint pair of the thumb (finger 0 of the finger
layout), the gap between the joint origins and the angle between the axes at q = 0, plus each distal joint's axis angle
to the first joint's and the thumb's length (first joint -> fingertip pad). Frame-free quantities, from the URDFs.

    .venv_isaacsim/bin/python experiments/29nov_v13/thumb_kinematics.py [--replicas debug_outputs/coevolve/v12/commercial_snapped]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import yourdfpy
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.finger_layout import finger_layout

def thumb_index(spec_name):
    """The vendor's thumb among its fingers (by fingertip name); replicas keep the vendor's finger order (joints pair by
    order), so the same index is the replica's thumb -- NOT always finger 0 (LEAP and Allegro list the index first)."""
    s = get_robot_spec(spec_name)
    named = {"allegro": "link_15_0", "tesollo": "ll_dg_1_4"}       # tips without "thumb" in the name
    h = spec_name.split("_left")[0]
    if h in named:
        return list(s.fingertip_body_names).index(named[h])
    return next(i for i, t in enumerate(s.fingertip_body_names) if "thumb" in t.lower() or t.lower().startswith("th"))


def thumb(spec_name_or_path, fi):
    s = get_robot_spec(spec_name_or_path)
    lay = finger_layout(s)
    js = [s.hand_joint_names[j] for j in lay.fingers[fi]]
    u = Path(s.urdf_path)
    if not u.is_absolute():
        u = next((c for c in (R / u, R / "assets" / u, (R / u).resolve()) if c.exists()), R / u)
    r = yourdfpy.URDF.load(str(u), load_meshes=False)
    P, A = [], []
    for jn in js:
        j = r.joint_map[jn]; T = r.get_transform(j.child)
        P.append(T[:3, 3]); A.append(T[:3, :3] @ np.asarray(j.axis, float))
    Tt = r.get_transform(s.fingertip_body_names[fi]); pad = Tt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Tt[:3, 3]
    ang = lambda a, b: float(np.degrees(np.arccos(abs(np.clip(a @ b, -1, 1)))))
    pairs = [(np.linalg.norm(P[k + 1] - P[k]) * 1000, ang(A[k], A[k + 1])) for k in range(len(js) - 1)]
    to_first = [ang(A[0], A[k]) for k in range(1, len(js))]
    return js, pairs, to_first, float(np.linalg.norm(pad - P[0]) * 1000)

ap = argparse.ArgumentParser(); ap.add_argument("--replicas", default="debug_outputs/coevolve/v12/commercial_snapped")
ap.add_argument("--shadow", action="store_true", help="also Shadow's vendor thumb (no replica)")
a = ap.parse_args()
for src in sorted(p for p in (R / a.replicas).iterdir() if p.is_dir()):
    h = src.name.split("_v")[0]
    fi = thumb_index(f"{h}_left_uniform_handonly")
    for tag, ref in (("vendor ", f"{h}_left_uniform_handonly"), ("replica", "multi:finger:" + str(next(src.glob("*.spec.json")).relative_to(R)))):
        try:
            ref2 = ref if not ref.startswith("multi:") else ref.split(":", 2)[2]
            js, pairs, tf, L = thumb(ref2, fi)
        except Exception as e:
            print(f"{h:8s} {tag} failed: {e}"); continue
        print(f"{h:8s} {tag} f{fi} {len(js)} joints, length {L:5.1f} mm | gap mm / axes deg: "
              + "  ".join(f"{g:4.1f}/{d:4.1f}" for g, d in pairs) + " | axis vs first: " + " ".join(f"{d:.0f}" for d in tf))

if a.shadow:
    try:
        fi = thumb_index("shadow_left_uniform_handonly"); js, pairs, tf, L = thumb("shadow_left_uniform_handonly", fi)
        print(f"shadow   vendor  f{fi} {len(js)} joints, length {L:5.1f} mm | gap mm / axes deg: "
              + "  ".join(f"{g:4.1f}/{d:4.1f}" for g, d in pairs) + " | axis vs first: " + " ".join(f"{d:.0f}" for d in tf))
    except Exception as e:
        print("shadow failed:", e)
