"""SHARPA with its 5th thumb joint (CMC_AA) unlocked, otherwise the fully converted asset (3 Dec 2026): from
sharpa_left_canonmount_lockpinky (pinky CMC locked, all 5 thumb joints actuated) -> finger-base palm centre (same rule /
code as make_fb.py) -> every actuated joint -30..90 deg (grammar limits) -> SimToolReal's collision filters (as
sharpa_glf, pinky_MC merged into the palm). -> debug_outputs/recentre_03dec/glf/sharpa5_glf.{urdf,spec.json}"""
import json, math, re, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R)]
import make_fb  # noqa: E402
O = R / "debug_outputs/recentre_03dec"
src = R / "assets/urdf/unified_dynamics_commercial_hands/sharpa/sharpa_left_canonmount_lockpinky.spec.json"
ref = "sharpa_left_uniform_handonly_canonmount_lockpinky"
cen, ext, B = make_fb.finger_base_frame(ref)
s = json.loads(src.read_text()); c = (cen @ B) / 1000.0
t = ET.parse(R / s["urdf"]); root = t.getroot(); palm = s["palm_body"]
def shift(el):
    o = el.find("origin")
    if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
    o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
link = root.find(f"link[@name='{palm}']")
for k in ("visual", "collision", "inertial"):
    for el in link.findall(k): shift(el)
for j in root.findall("joint"):
    if j.find("parent").get("link") == palm: shift(j)
for m in root.iter("mesh"):
    fn = m.get("filename")
    if fn and not fn.startswith(("/", "package:")): m.set("filename", str(((R / s["urdf"]).parent / fn).resolve()))
for j in root.findall("joint"):
    if j.get("name") in s["hand_joint_names"] and j.find("limit") is not None:
        j.find("limit").set("lower", f"{math.radians(-30):.6f}"); j.find("limit").set("upper", f"{math.radians(90):.6f}")
u = O / "glf/sharpa5_glf.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
g = json.loads((O / "glf/sharpa_glf.spec.json").read_text())
s.update(urdf=str(u.relative_to(R)), palm_extents_ours=[0.020, float(ext[0]) / 1000, float(ext[1]) / 1000],
         adjacent_links=g["adjacent_links"], notes_5thumb="3 Dec: lockpinky (5 thumb joints) + finger-base centre + grammar limits + SimToolReal filters")
if "joint_limits" in s: s["joint_limits"] = {j: [math.radians(-30), math.radians(90)] for j in s["hand_joint_names"]}
(O / "glf/sharpa5_glf.spec.json").write_text(json.dumps(s, indent=1))
print("sharpa5_glf:", len(s["hand_joint_names"]), "joints; centre shift (n,w,l) mm", np.round(cen, 1))
