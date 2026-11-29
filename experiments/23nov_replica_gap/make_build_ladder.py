"""Vendor hand -> exact replica, physical build added piece by piece (24 Nov 2026). All: grammar joint signs, palm body
origin at the palm centre (make_mount.py), nothing clipped. <hand>_left_<L?><piece>:
  box    20 mm box links          plate  20 mm plate palm        bp     both
  bpm    + link masses / inertias scaled to the exact replica's
  bpme   + the replica's observed palm extents
  L...   additionally the exact replica's joint limits, joint by joint (Lnone = limits only)
"""
import json, re, sys
from pathlib import Path
import numpy as np, xml.etree.ElementTree as ET
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R)); sys.path.insert(0, str(Path(__file__).parent))
from make_physical import swap_collisions, scale_inertial
import yourdfpy
from isaacsimenvs.common.robots import get_robot_spec
D = R / "assets/urdf/unified_dynamics_commercial_hands"; E = R / "debug_outputs/coevolve/v9/commercial_exact_axes_canon"
def mounted(txt, palm, c):
    r = ET.fromstring(txt.encode())
    def sh(el):
        o = el.find("origin")
        o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0") if o is None else o
        o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
    link = r.find(f"link[@name='{palm}']")
    for k in ("visual", "collision", "inertial"):
        for el in link.findall(k): sh(el)
    for j in r.findall("joint"):
        if j.find("parent").get("link") == palm: sh(j)
    return ET.tostring(r, encoding="unicode")
for h in ("leap", "allegro", "tesollo"):
    base = json.loads((D / h / f"{h}_left_canon.spec.json").read_text()); palm = base["palm_body"]
    c = np.asarray(base["palm_centre_in_palm_body"], float)
    rp = E / f"{h}_v7/{h}_v7.spec.json"; rs = json.loads(rp.read_text()); rep = get_robot_spec(str(rp.relative_to(R)))
    ven = get_robot_spec(f"{h}_left_uniform_handonly_canon")
    inert = lambda s: {l.name: l.inertial.mass for l in yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_collision_scene_graph=False).robot.links if l.inertial is not None}
    mr, mv = inert(rep), inert(ven)
    ratio = {palm: mr[rep.palm_body_name] / mv[palm], **{b: mr[a] / mv[b] for a, b in zip(rep.joint_link_bodies, ven.joint_link_bodies)}}
    kp = np.asarray(rep.palm_keypoints); ext = [float(x) for x in np.linalg.norm(kp[1:] - kp[:1], axis=1)]
    canon = (R / base["urdf"]).read_text(); has = (D / h / f"{h}_left_boxlinks_canon.urdf").exists()
    for lim in ("", "L"):
        for piece in (("none", "box", "plate", "bp", "bpm", "bpme") if has else ("none",)):
            if piece == "none" and not lim: continue
            txt = (D / h / f"{h}_left_boxlinks_canon.urdf").read_text() if piece in ("box", "bp", "bpm", "bpme") else canon
            if piece in ("plate", "bp", "bpm", "bpme"):
                txt = swap_collisions(txt, (D / h / f"{h}_left_plate_canon.urdf").read_text(), palm)
            if piece in ("bpm", "bpme"):
                for l, k in ratio.items(): txt = scale_inertial(txt, l, k)
            s = dict(base, joint_limits=dict(base["joint_limits"]))
            if lim:
                for a, b in zip(rs["hand_joint_names"], s["hand_joint_names"]):
                    lo, hi = rs["joint_limits"][a]; s["joint_limits"][b] = [lo, hi]
                    m = re.search(r'<joint[^>]*name="%s".*?</joint>' % re.escape(b), txt, re.S).group(0)
                    txt = txt.replace(m, re.sub(r'upper="[^"]+"', f'upper="{hi:.9g}"', re.sub(r'lower="[^"]+"', f'lower="{lo:.9g}"', m)))
            txt = mounted(txt, palm, c); u = D / h / f"{h}_left_{lim}{piece}.urdf"; u.write_text(txt)
            s.update(urdf=str(u.relative_to(R)), palm_centre_in_palm_body=[0.0] * 3, palm_centre_ours=[0.0] * 3)
            if piece == "bpme": s["palm_extents_ours"] = ext
            (D / h / f"{h}_left_{lim}{piece}.spec.json").write_text(json.dumps(s, indent=1)); print(h, lim + piece)
