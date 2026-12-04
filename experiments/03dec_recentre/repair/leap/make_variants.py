"""LEAP representation variants (4 Dec 2026, repair brief). Base: calibration-v2 asset cal2/leap_gkc2 (limits = real UNION
grammar kind, tips at geometry end - 1 mm, mount at median joint n). Ops (all leave the kinematics unchanged):
  ("ctr", joints)      SLIDE each joint's origin along its OWN axis to the point of the axis nearest the centre of its
                       child link's collision bounding box (child frame). The joint line, and so every pose at every q,
                       is unchanged: the child link's geometry, inertial, child joints and fingertip offset are moved back
                       by the same amount (a translation along the axis commutes with the rotation about it). Only the
                       token origin (= child frame position) and the link vectors change. The translational twin of a
                       re-zero (rotation about the own axis).
  ("rz", joint, deg)   re-zero (origin rotated by deg about the joint's own axis); limits = (REAL - deg) UNION the joint's
                       grammar-kind window, as gkc2 does
  ("lim", joint, lo, hi) range in degrees
  ("shift", n, w, l)   mount / palm centre moved (mm, palm frame; palm_frame COLUMNS are the palm axes, body = F @ ours)
  ("real",)            real vendor limits (fbfc2) everywhere
LEAP facts (tok.py, correct frame): every finger's flexion origins (j1/j2/j3, axis w) sit 15 mm to the +w side of the
finger's centreline (the link boxes are centred 15 mm away along the axis), and the abduction j0 (axis n) sits 13 mm
below the palm plane, so the link vectors zig-zag: j1 [-12, -14, 38], j0 [13, 14, 15], j3 [0, -16, 50] mm.
The thumb (j12 tilt about l, j13 roll about its long axis w, j14/j15 flexion about -n) points sideways (-w) in the palm
plane 17 mm above it and flexes IN the palm plane (toward +l), like Allegro's; j13 +90 deg turns its flexion to +n.
-> debug_outputs/recentre_03dec/repair/leap/leap_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python make_variants.py [name ...]"""
import json, math, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]
O = R / "debug_outputs/recentre_03dec/repair/leap"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/cal2/leap_gkc2.spec.json"
REAL = json.loads((R / "debug_outputs/recentre_03dec/cal2/leap_fbfc2.spec.json").read_text())["joint_limits"]
GK = json.loads(SRC.read_text())["joint_limits"]
D = math.radians
KIND = {j: ((-30, 90) if math.degrees(GK[j][1]) > 80 and j not in ("j0", "j4", "j8", "j13") else (-30, 30)) for j in GK}
FING = ["j1", "j0", "j2", "j3", "j5", "j4", "j6", "j7", "j9", "j8", "j10", "j11"]; THUMB = ["j12", "j13", "j14", "j15"]
ALL = FING + THUMB


def _v(el, k, d="0 0 0"): return np.array([float(x) for x in (el.get(k) if el is not None and el.get(k) else d).split()])
def _fmt(v): return " ".join(f"{x:.9g}" for x in v)
def _joint(root, j): return [x for x in root.findall("joint") if x.get("name") == j][0]


def _origin(el):
    o = el.find("origin")
    if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
    return o


def _move_link_contents(root, link, delta):
    """Translate everything expressed in ``link``'s frame by -delta: visuals, collisions, inertial, child joints."""
    L = root.find(f"link[@name='{link}']")
    for k in ("visual", "collision", "inertial"):
        for el in L.findall(k): o = _origin(el); o.set("xyz", _fmt(_v(o, "xyz") - delta))
    for jj in root.findall("joint"):
        if jj.find("parent").get("link") == link: o = _origin(jj); o.set("xyz", _fmt(_v(o, "xyz") - delta))


def _bbox_centre(root, link, urdf_dir):
    L = root.find(f"link[@name='{link}']"); V = []
    for c in L.findall("collision"):
        o = c.find("origin"); T = np.eye(4)
        if o is not None: T[:3, :3] = Rot.from_euler("xyz", _v(o, "rpy")).as_matrix(); T[:3, 3] = _v(o, "xyz")
        g = c.find("geometry"); b, m = g.find("box"), g.find("mesh")
        if b is not None: v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * _v(b, "size") / 2
        elif m is not None:
            p = Path(m.get("filename")); v = trimesh.load(str(p if p.is_absolute() else urdf_dir / p), force="mesh").vertices
        else: continue
        V.append(v @ T[:3, :3].T + T[:3, 3])
    V = np.concatenate(V); return (V.min(0) + V.max(0)) / 2


def slide(root, s, j, d=None, urdf_dir=None):
    """Joint origin moved by d (m) along its own axis; child contents moved back. d=None: to the child bbox centre."""
    J = _joint(root, j); a = _v(J.find("axis"), "xyz", "1 0 0"); a = a / np.linalg.norm(a); child = J.find("child").get("link")
    if d is None: d = float(_bbox_centre(root, child, urdf_dir) @ a)
    o = _origin(J); Rj = Rot.from_euler("xyz", _v(o, "rpy")).as_matrix()
    o.set("xyz", _fmt(_v(o, "xyz") + Rj @ a * d)); _move_link_contents(root, child, a * d)
    if child in s["fingertip_body_names"]:
        k = s["fingertip_body_names"].index(child); s["fingertip_offsets"][k] = list(np.asarray(s["fingertip_offsets"][k]) - a * d)
    return d


def rezero(root, s, j, deg):
    J = _joint(root, j); a = _v(J.find("axis"), "xyz", "1 0 0"); o = _origin(J)
    o.set("rpy", _fmt((Rot.from_euler("xyz", _v(o, "rpy")) * Rot.from_rotvec(D(deg) * a / np.linalg.norm(a))).as_euler("xyz")))
    lo, hi = REAL[j]; kl, kh = KIND[j]; set_limits(root, s, j, min(lo - D(deg), D(kl)), max(hi - D(deg), D(kh)))


def set_limits(root, s, j, lo, hi):
    lim = _joint(root, j).find("limit"); lim.set("lower", f"{lo:.6f}"); lim.set("upper", f"{hi:.6f}"); s["joint_limits"][j] = [lo, hi]


def shift(root, s, n, w, l):
    F = np.asarray(s["palm_frame"], float); c = F @ np.array([n, w, l]) / 1000.0      # columns = palm axes (body coords)
    _move_link_contents(root, s["palm_body"], c)


VARIANTS = {
    "ctl": [],
    # screen 1 (100 envs, v16): token origins on the digit centrelines, thumb flexion toward the pen
    "ctr": [("ctr", ALL)], "ctrF": [("ctr", FING)], "ctrT": [("ctr", THUMB)],
    "t13": [("rz", "j13", 90)], "t13_60": [("rz", "j13", 60)],
    "ctr_t13": [("ctr", ALL), ("rz", "j13", 90)], "ctr_t13_60": [("ctr", ALL), ("rz", "j13", 60)],
    # screen 2 candidates on ctr_t13: thumb tilt toward the pen (policy pins j12's action at +90 52% of the time), finger
    # abduction opened like Wuji (+-40; ring abduction pinned at +30 45% of the time), thumb pointed forward in-plane,
    # real vendor limits
    "ctr_t13_t12p30": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", 30)],
    "ctr_t13_abd40": [("ctr", ALL), ("rz", "j13", 90)] + [("lim", j, -40, 40) for j in ("j0", "j4", "j8")],
    "ctr_t13_real": [("real",), ("ctr", ALL), ("rz", "j13", 90)],
    # (r1, 100 envs v16: ctl 1.03, ctr 1.17, ctrF 1.02, ctrT 1.03, t13 1.31, t13_60 1.13, ctr_t13 1.42, ctr_t13_60 1.17)
    "ctr_t13_t12p60": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", 60)],
    "ctr_t13_l20": [("ctr", ALL), ("rz", "j13", 90), ("shift", 0, 0, 20)],
    # (r2, 100 envs v16: ctl 1.19, t13 1.21, ctr_t13 1.25, t12p30 0.88, t12p60 0.36, abd40 1.35, real 1.18, l20 1.32):
    # thumb tilted toward the pen hurts with a clear dose; try tilting it away (-n, behind the palm plane)
    "ctr_t13_t12m15": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", -15)],
    "ctr_t13_t12m30": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", -30)],
    # (c1, 300 envs v16 / v15: ctl 1.01 / 0.86, ctr 1.09 / 0.88, t13 1.27 / 1.01, ctr_t13 1.27 / 1.09, l20 1.21 / 0.86,
    #  abd40 1.24 / 0.98, t12m15 1.37 / 1.24, t12m30 1.36 / 1.28): more outward tilt; is it the cap on j12 or the zero?
    "ctr_t13_t12m45": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", -45)],
    "ctr_t13_t12m60": [("ctr", ALL), ("rz", "j13", 90), ("rz", "j12", -60)],
    "ctr_t13_cap12": [("ctr", ALL), ("rz", "j13", 90), ("lim", "j12", -30, 60)],      # same top as t12m30, old zero
    "t13_t12m30": [("rz", "j13", 90), ("rz", "j12", -30)],
    "t12m30": [("rz", "j12", -30)],
}


def build(name, ops):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; root = ET.parse(u).getroot()
    s["joint_limits"] = {k: list(v) for k, v in s["joint_limits"].items()}; s["fingertip_offsets"] = [list(x) for x in s["fingertip_offsets"]]
    for m in root.iter("mesh"):
        f = m.get("filename")
        if f and not f.startswith(("/", "package:")): m.set("filename", str((u.parent / f).resolve()))
    log = []
    for k, *a in ops:
        if k == "ctr": log += [f"{j} {slide(root, s, j, urdf_dir=u.parent) * 1000:+.1f}" for j in a[0]]
        elif k == "slide": slide(root, s, a[0], a[1] / 1000)
        elif k == "rz": rezero(root, s, a[0], a[1])
        elif k == "lim": set_limits(root, s, a[0], D(a[1]), D(a[2]))
        elif k == "shift": shift(root, s, *a)
        elif k == "real":
            for j, (lo, hi) in REAL.items(): set_limits(root, s, j, lo, hi)
    out = O / f"leap_{name}.urdf"; out.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode"))
    s["urdf"] = str(out.relative_to(R)); s["notes_repair"] = f"4 Dec LEAP repair variant {name}: {ops}; slides (mm) {log}"
    (O / f"leap_{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(name, ops, "slides mm:", " ".join(log), {j: [round(math.degrees(v)) for v in s["joint_limits"][j]] for j in {o[1] for o in ops if o[0] in ("rz", "lim")}})


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
