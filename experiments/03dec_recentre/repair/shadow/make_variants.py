"""Shadow representation variants (4 Dec 2026, repair brief). Base: calibration-v2 asset cal2/shadow_gkc2 (_lockcmcfe:
LFJ5 + THJ5 fixed; limits = real UNION grammar kind, tips at geometry end - 1 mm, mount at median joint n -- applied with
the old row-frame shift, so ~3.4 mm off along n). Ops copied from repair/leap/make_variants.py (kinematics unchanged):
  ("rz", joint, deg)    re-zero (origin rotated by deg about the joint's own axis); limits = (REAL - deg) UNION kind window
  ("lim", joint, lo, hi) range in degrees
  ("shift", n, w, l)    mount moved (mm, palm frame; palm_frame COLUMNS are the palm axes)
  ("real",)             real vendor limits (fbfc2) everywhere
Shadow facts (geom.py / leap tok.py, correct frame): abduction +q moves every fingertip toward -w (thumb side), as on
Wuji; fingertips at q = 0 span w -23..43 mm (Wuji -38..62). Thumb (THJ5 locked): THJ4 and THJ3 share the in-plane axis
(0, .71, .71) and swing the thumb toward the pen (+n); THJ2 / THJ1 (axis -n at q = 0) curl it IN the palm plane toward
the fingers.
-> debug_outputs/recentre_03dec/repair/shadow/shadow_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python make_variants.py [name ...]"""
import json, math, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'leap'))
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]
from tok import tokens as TOK  # noqa: E402  (palm-frame joint tokens, correct column frame)
O = R / "debug_outputs/recentre_03dec/repair/shadow"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/cal2/shadow_gkc2.spec.json"
REAL = json.loads((R / "debug_outputs/recentre_03dec/cal2/shadow_fbfc2.spec.json").read_text())["joint_limits"]
GK = json.loads(SRC.read_text())["joint_limits"]
D = math.radians
KIND = {j: ((-30, 30) if j.endswith("J4") or j == "THJ3" else (-30, 90)) for j in GK}   # = descriptors_v3 kinds in gkc2
FING = [f"{f}J{i}" for f in ("FF", "MF", "RF", "LF") for i in (4, 3, 2, 1)]; THUMB = ["THJ4", "THJ3", "THJ2", "THJ1"]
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
    RZ[j] = RZ.get(j, 0.0) + deg


RZ = {}   # re-zero applied per joint in the current build (deg)


def set_limits(root, s, j, lo, hi):
    lim = _joint(root, j).find("limit"); lim.set("lower", f"{lo:.6f}"); lim.set("upper", f"{hi:.6f}"); s["joint_limits"][j] = [lo, hi]


def shift(root, s, n, w, l):
    F = np.asarray(s["palm_frame"], float); c = F @ np.array([n, w, l]) / 1000.0      # columns = palm axes (body coords)
    _move_link_contents(root, s["palm_body"], c)


VARIANTS = {
    "ctl": [],
    # screen 1 (100 envs, v16 + v15). m = cal2 mount n fixed (cal2 moved it the wrong way; joints at n = 0 like the grammar)
    "m": [("shift", -3.4, 0, 0)],
    # fan = abduction re-zeroed so the fingers rest fanned (index +, ring -, pinky -2x; Wuji's rest fan is 8/-8/-16): the
    # v16 policy pins LFJ4 at the window floor -30 (78% of steps) and RFJ4 (57%); a re-zero moves that floor outward
    "fan8": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 8), ("rz", "RFJ4", -8), ("rz", "LFJ4", -16)], "fan16": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 16), ("rz", "RFJ4", -16), ("rz", "LFJ4", -32)],
    # t4w = thumb swing-toward-the-pen THJ4 opened to the flexion window -30..90 (policy pins it at the 70 cap, 54%)
    "t4w": [("shift", -3.4, 0, 0), ("lim", "THJ4", -30, 90)],
    "t4p30w": [("shift", -3.4, 0, 0), ("rz", "THJ4", 30), ("lim", "THJ4", -30, 60)],
    "fan8_t4w": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 8), ("rz", "RFJ4", -8), ("rz", "LFJ4", -16), ("lim", "THJ4", -30, 90)], "fan16_t4w": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 16), ("rz", "RFJ4", -16), ("rz", "LFJ4", -32), ("lim", "THJ4", -30, 90)],
    # (r1, 100 envs v16 / v15: ctl 3.12 / 1.95, m 2.85 / 1.84, fan8 2.41 / 1.80, fan16 2.94 / 2.14, t4w 3.23 / 2.37,
    #  t4p30w 3.47 / 2.48, fan8_t4w 3.42 / 2.36, fan16_t4w 3.90 / 2.69). v15 rollout (obs_v15_ctl.npz): LFJ4 pinned at -30
    #  94%, RFJ4 64%, FFJ4 at +30 66% -> v15 wants the fingers fanned too. Grammar training hands fan their fingers
    #  ~0.5 deg per mm of lateral offset (pool_v15/v16 link vectors, corr -0.7) -> ("fan", k): slope k deg/mm
    "fan16_t4p30w": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 16), ("rz", "RFJ4", -16), ("rz", "LFJ4", -32), ("rz", "THJ4", 30), ("lim", "THJ4", -30, 60)],
    "g05_t4w": [("shift", -3.4, 0, 0), ("fan", 0.5), ("lim", "THJ4", -30, 90)], "g10_t4w": [("shift", -3.4, 0, 0), ("fan", 1.0), ("lim", "THJ4", -30, 90)],
    "fan16_t4w_nom": [("rz", "FFJ4", 16), ("rz", "RFJ4", -16), ("rz", "LFJ4", -32), ("lim", "THJ4", -30, 90)],
    # (r2, 100 envs v16 / v15: ctl 3.07 / 1.95, t4w 3.73 / 2.54, t4p30w 3.84 / 2.10, fan16_t4w 3.21 / 2.24,
    #  fan16_t4p30w 3.99 / 2.67, g05_t4w 3.14 / 2.39, g10_t4w 3.89 / 3.22, fan16_t4w_nom 3.48 / 2.39). Rollouts on
    #  fan16_t4w: the policy still pins LFJ4 at the window floor (92% v15, 75% v16) -> dose the fan rule further
    "g07_t4w": [("shift", -3.4, 0, 0), ("fan", 0.75), ("lim", "THJ4", -30, 90)], "g13_t4w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("lim", "THJ4", -30, 90)], "g16_t4w": [("shift", -3.4, 0, 0), ("fan", 1.6), ("lim", "THJ4", -30, 90)],
    "g10": [("shift", -3.4, 0, 0), ("fan", 1.0)], "g10_t4p30w": [("shift", -3.4, 0, 0), ("fan", 1.0), ("rz", "THJ4", 30), ("lim", "THJ4", -30, 60)],
    # (r3, 100 envs v16 / v15: ctl 2.91 / 1.72, t4w 3.38 / 2.31, g07_t4w 3.71 / 2.57, g10_t4w 3.49 / 2.30,
    #  g13_t4w 5.50 / 3.04, g16_t4w 5.35 / 2.75, g10 3.83 / 1.90, g10_t4p30w 4.86 / 2.72) -> confirm k = 1.3 at 300 envs
    "g13": [("shift", -3.4, 0, 0), ("fan", 1.3)], "g13_t4p30w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("rz", "THJ4", 30), ("lim", "THJ4", -30, 60)],
    # mechanism: which fingers' fan matters (k = 1.3 angles: FF +29.8, RF -27.4, LF -56.0)
    "g13LF_t4w": [("shift", -3.4, 0, 0), ("rz", "LFJ4", -56), ("lim", "THJ4", -30, 90)], "g13RFLF_t4w": [("shift", -3.4, 0, 0), ("rz", "RFJ4", -27.4), ("rz", "LFJ4", -56), ("lim", "THJ4", -30, 90)],
    "g13FF_t4w": [("shift", -3.4, 0, 0), ("rz", "FFJ4", 29.8), ("lim", "THJ4", -30, 90)],
    # ablation: the k = 1.3 fan rest (tokens, obs/action window) but the gk ABSOLUTE abduction reach (-30..30 old zero);
    # the v15 rollout on g13_t4w parks LFJ4 at -81 deg and RFJ4 at -54 deg absolute (real Shadow: +-20)
    "g13abs_t4w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("absabd", -30, 30), ("lim", "THJ4", -30, 90)],
    "g13abs45_t4w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("absabd", -45, 45), ("lim", "THJ4", -30, 90)],
    # (r4 crashed: Isaac rejects a q = 0 outside the limits, and the multi-hand scene ignores hand_default_joint_pos, so
    #  absabd is unusable.) Valid ablation instead: capout = no splay beyond the fanned rest
    "g13cap_t4w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("capout",), ("lim", "THJ4", -30, 90)],
    # thumb dose on g13 (c1, 300 envs v16 / v15: g13_t4w 5.28 / 2.59, g13_t4p30w 7.34 / 2.96, Wuji 2.61 / 2.93)
    "g13_t4p15w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("rz", "THJ4", 15), ("lim", "THJ4", -30, 75)],
    "g13_t4p45w": [("shift", -3.4, 0, 0), ("fan", 1.3), ("rz", "THJ4", 45), ("lim", "THJ4", -45, 45)],
    "g13_t4p30f": [("shift", -3.4, 0, 0), ("fan", 1.3), ("rz", "THJ4", 30), ("lim", "THJ4", -30, 90)],
    # (r5, 100 envs v16 / v15: g13_t4w 4.95 / 2.89, g13LF_t4w 4.81 / 3.06, g13RFLF_t4w 4.13 / 3.09, g13FF_t4w 2.91 / 2.61,
    #  g13cap_t4w 2.55 / 2.14, g13_t4p15w 6.43 / 2.72, g13_t4p45w 7.97 / 3.41, g13_t4p30f 5.58 / 2.64): the pinky's fan
    #  (and its splay beyond the rest) carries the gain; THJ4 rest +45 best; thumb past the palm normal (abs > 90) hurts
    "t4p45w": [("shift", -3.4, 0, 0), ("rz", "THJ4", 45), ("lim", "THJ4", -45, 45)],
    "g13LF_t4p45w": [("shift", -3.4, 0, 0), ("rz", "LFJ4", -56), ("rz", "THJ4", 45), ("lim", "THJ4", -45, 45)],
    # (c2, 300 envs v16 / v15: ctl 3.15 / 2.00, t4p45w 3.77 / 2.51, g13_t4p30w 6.32 / 2.64, g13_t4p45w 7.00 / 3.53,
    #  g13LF_t4p45w 7.08 / 3.70, g13_t4w 4.87 / 2.68, Wuji 2.42 / 3.13). Pinky dose: rest -30 instead of -56 (reach -60 deg)
    "LF30_t4p45w": [("shift", -3.4, 0, 0), ("rz", "LFJ4", -30), ("rz", "THJ4", 45), ("lim", "THJ4", -45, 45)],
}


def build(name, ops):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; root = ET.parse(u).getroot()
    s["joint_limits"] = {k: list(v) for k, v in s["joint_limits"].items()}; s["fingertip_offsets"] = [list(x) for x in s["fingertip_offsets"]]
    for m in root.iter("mesh"):
        f = m.get("filename")
        if f and not f.startswith(("/", "package:")): m.set("filename", str((u.parent / f).resolve()))
    log = []; RZ.clear()
    for k, *a in ops:
        if k == "ctr": log += [f"{j} {slide(root, s, j, urdf_dir=u.parent) * 1000:+.1f}" for j in a[0]]
        elif k == "slide": slide(root, s, a[0], a[1] / 1000)
        elif k == "rz": rezero(root, s, a[0], a[1])
        elif k == "fan":                     # GENERAL fan rule: abduction re-zeroed by -k deg/mm x the joint's w (palm frame)
            X, _ = TOK(SRC)
            for jn in ("FFJ4", "MFJ4", "RFJ4", "LFJ4"):
                th = -a[0] * X[s["hand_joint_names"].index(jn)][1] * 1000; rezero(root, s, jn, th); log.append(f"{jn} {th:+.1f}deg")
        elif k == "lim": set_limits(root, s, a[0], D(a[1]), D(a[2]))
        elif k == "capout":                  # no splay beyond the fanned rest: outward limit at q = 0, inward at old-zero gk
            for jn in ("FFJ4", "RFJ4", "LFJ4"):
                th = RZ.get(jn, 0)
                set_limits(root, s, jn, *((D(-30 - th), 0.0) if th > 0 else (0.0, D(30 - th))))
        elif k == "absabd":                  # abduction limits held at ABSOLUTE (old-zero) lo..hi deg after any re-zero
            for jn in ("FFJ4", "MFJ4", "RFJ4", "LFJ4"):
                lo, hi = D(a[0] - RZ.get(jn, 0)), D(a[1] - RZ.get(jn, 0)); set_limits(root, s, jn, lo, hi)
                s["hand_default_joint_pos"][jn] = min(max(0.0, lo), hi)   # Isaac refuses a default outside the limits
        elif k == "shift": shift(root, s, *a)
        elif k == "real":
            for j, (lo, hi) in REAL.items(): set_limits(root, s, j, lo, hi)
    out = O / f"shadow_{name}.urdf"; out.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode"))
    s["urdf"] = str(out.relative_to(R)); s["notes_repair"] = f"4 Dec Shadow repair variant {name}: {ops}; slides (mm) {log}"
    (O / f"shadow_{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(name, ops, "slides mm:", " ".join(log), {j: [round(math.degrees(v)) for v in s["joint_limits"][j]] for j in {o[1] for o in ops if o[0] in ("rz", "lim")}})


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
