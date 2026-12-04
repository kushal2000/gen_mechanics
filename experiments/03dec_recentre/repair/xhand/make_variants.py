"""XHand representation variants (4 Dec 2026, repair brief). Base: calibration-v2 asset cal2/xhand_gkc2 (limits = real
UNION grammar kind; tips at geometry end - 1 mm; mount at median joint n). Kinematics unchanged; ops (helpers as in
repair/shadow/make_variants.py, palm_frame COLUMNS = palm axes):
  ("rz", joint, deg)     re-zero: origin rotated by deg about the joint's own axis; limits = (REAL - deg) UNION kind window
  ("lim", joint, lo, hi) range in degrees (in the joint's CURRENT zero)
  ("real",)              real vendor limits (fbfc2) everywhere (applied before any rz/lim that follows)
  ("shift", n, w, l)     mount moved (mm, palm frame)
XHand facts (repair/leap/tok.py frame): thumb_bend axis +l, +q swings the thumb from -w (flat, sideways in the plate)
toward the pen (+n), real 0..105; thumb_rota_joint1/2 axis ~-n: +q curls the thumb IN the palm plane toward the fingers
(+l), real -60..90 / -10..105; index_bend = abduction (+q toward the thumb side), real +-10; every other joint is a
flexion (+q toward +n), real 0..110. Mid / ring / pinky have no abduction (2 joints each).
-> debug_outputs/recentre_03dec/repair/xhand/xhand_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python make_variants.py [name ...]"""
import json, math, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]
O = R / "debug_outputs/recentre_03dec/repair/xhand"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/cal2/xhand_gkc2.spec.json"
REAL = json.loads((R / "debug_outputs/recentre_03dec/cal2/xhand_fbfc2.spec.json").read_text())["joint_limits"]
D = math.radians
TB, R1, R2, IA = "left_hand_thumb_bend_joint", "left_hand_thumb_rota_joint1", "left_hand_thumb_rota_joint2", "left_hand_index_bend_joint"
P1 = [f"left_hand_{f}_joint1" for f in ("index", "mid", "ring", "pinky")]; P2 = [f"left_hand_{f}_joint2" for f in ("index", "mid", "ring", "pinky")]
KIND = {j: ((-30, 30) if j == IA else (-30, 90)) for j in REAL}


def _v(el, k, d="0 0 0"): return np.array([float(x) for x in (el.get(k) if el is not None and el.get(k) else d).split()])
def _fmt(v): return " ".join(f"{x:.9g}" for x in v)
def _joint(root, j): return [x for x in root.findall("joint") if x.get("name") == j][0]


def _origin(el):
    o = el.find("origin")
    if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
    return o


def set_limits(root, s, j, lo, hi):
    lim = _joint(root, j).find("limit"); lim.set("lower", f"{lo:.6f}"); lim.set("upper", f"{hi:.6f}"); s["joint_limits"][j] = [lo, hi]


def rezero(root, s, j, deg, real_cap=False):
    J = _joint(root, j); a = _v(J.find("axis"), "xyz", "1 0 0"); o = _origin(J)
    o.set("rpy", _fmt((Rot.from_euler("xyz", _v(o, "rpy")) * Rot.from_rotvec(D(deg) * a / np.linalg.norm(a))).as_euler("xyz")))
    lo, hi = REAL[j]; kl, kh = KIND[j]
    if real_cap: set_limits(root, s, j, lo - D(deg), hi - D(deg))         # hardware-honest: real range only
    else: set_limits(root, s, j, min(lo - D(deg), D(kl)), max(hi - D(deg), D(kh)))


def shift(root, s, n, w, l):
    F = np.asarray(s["palm_frame"], float); c = F @ np.array([n, w, l]) / 1000.0
    L = root.find(f"link[@name='{s['palm_body']}']")
    for k in ("visual", "collision", "inertial"):
        for el in L.findall(k): o = _origin(el); o.set("xyz", _fmt(_v(o, "xyz") - c))
    for jj in root.findall("joint"):
        if jj.find("parent").get("link") == s["palm_body"]: o = _origin(jj); o.set("xyz", _fmt(_v(o, "xyz") - c))


VARIANTS = {
    "ctl": [],
    # screen 1. v16 rollout (obs_ood, gk): thumb_bend pinned at the window cap +90 (77% of actions), rota2 at +90 (56%);
    # thumb_bend dose both ways (rest thumb tilted toward the pen by deg), rota2 window shifted to reach its real 105
    "tb15": [("rz", TB, 15)], "tb30": [("rz", TB, 30)], "tb45": [("rz", TB, 45)], "tb60": [("rz", TB, 60)],
    "tbm20": [("rz", TB, -20)],
    "r2p15": [("rz", R2, 15)],
    "r1p45": [("rz", R1, 45)],            # thumb points 45 deg in-plane toward the fingers at q = 0, as Wuji's does
    # v15 rollout (obs_v15_ctl.npz, cal2 gk): index abduction pinned at its +30 limit (q p50 27, action p50 +90), toward
    # the thumb; thumb_bend at the +90 cap 66%; pinky_joint2 at +90 82%
    "ia20": [("rz", IA, 20)],             # index rests abducted 20 deg toward the thumb (abs reach -10..50; real +-10)
    # screen 2 (r1, 100 envs v16 / v15: ctl 1.56 / 0.28, tb15 1.92 / 0.37, tb30 1.71 / 0.47, tb45 2.18 / 0.48,
    #  tbm20 1.18 / 0.03, ia20 1.69 / 0.33, r2p15 1.55 / 0.35, r1p45 1.30 / 0.28): thumb_bend dose further + combos
    "tb60": [("rz", TB, 60)], "tb75": [("rz", TB, 75)], "tb90": [("rz", TB, 90)],
    "tb45h": [("real",), ("rz", TB, 45)],                     # hardware-honest: real limits everywhere, TB abs 0..105
    "tb45_r2p15": [("rz", TB, 45), ("rz", R2, 15)], "tb45_ia20": [("rz", TB, 45), ("rz", IA, 20)],
    # screen 3 (r2, 100 envs v16 / v15: ctl 1.57 / 0.32, tb45 2.04 / 0.51, tb60 2.14 / 0.45, tb75 2.11 / 0.45,
    #  tb90 1.94 / 0.43, tb45h 2.16 / 0.51, tb45_r2p15 2.21 / 0.57, tb45_ia20 2.13 / 0.42). Rollouts on tb45h: thumb_bend
    #  no longer pinned (abs ~76-81 deg); v15 still pins pinky_joint2 at +90 (79%) and the index abduction at its real +10.
    # All on real limits (hardware-honest). f = proximal flexions (finger tilt out of the plate, grammar 0-60 deg);
    # fa = every finger flexion re-zeroed +20 so the -30..90 window spans -10..110 (covers the real 0..110)
    "tb45h_f20": [("real",), ("rz", TB, 45)] + [("rz", j, 20) for j in P1],
    "tb45h_f30": [("real",), ("rz", TB, 45)] + [("rz", j, 30) for j in P1],
    "tb45h_fa20": [("real",), ("rz", TB, 45)] + [("rz", j, 20) for j in P1 + P2],
    "tb45h_d20": [("real",), ("rz", TB, 45)] + [("rz", j, 20) for j in P2],
    "tb45h_r2p15": [("real",), ("rz", TB, 45), ("rz", R2, 15)],
    "tb60h": [("real",), ("rz", TB, 60)],
    # screen 4 (r3, 100 envs v16 / v15: ctl 1.55 / 0.36, tb45h 1.96 / 0.59, tb45h_f20 1.92 / 0.39, tb45h_f30 1.70 / 0.50,
    #  tb45h_fa20 1.72 / 0.53, tb45h_d20 1.89 / 0.51, tb45h_r2p15 2.15 / 0.67, tb60h 1.84 / 0.45): finger re-zeros do
    #  nothing; thumb refinements around tb45h_r2p15 (all real limits). v15 holds rota1 near 0 with 16-20% of actions at
    #  the -30 floor; the index abduction at its real +10 cap
    "tb45h_r2p30": [("real",), ("rz", TB, 45), ("rz", R2, 30)],
    "tb30h_r2p15": [("real",), ("rz", TB, 30), ("rz", R2, 15)],
    "tb45h_r2p15_r1m20": [("real",), ("rz", TB, 45), ("rz", R2, 15), ("rz", R1, -20)],
    "tb45h_r2p15_r1p20": [("real",), ("rz", TB, 45), ("rz", R2, 15), ("rz", R1, 20)],
    "tb45h_r2p15_ia10": [("real",), ("rz", TB, 45), ("rz", R2, 15), ("rz", IA, 10)],
}


def build(name, ops):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; root = ET.parse(u).getroot()
    s["joint_limits"] = {k: list(v) for k, v in s["joint_limits"].items()}
    for m in root.iter("mesh"):
        f = m.get("filename")
        if f and not f.startswith(("/", "package:")): m.set("filename", str((u.parent / f).resolve()))
    real = False
    for k, *a in ops:
        if k == "rz": rezero(root, s, a[0], a[1], real_cap=real)
        elif k == "lim": set_limits(root, s, a[0], D(a[1]), D(a[2]))
        elif k == "shift": shift(root, s, *a)
        elif k == "real":
            real = True
            for j, (lo, hi) in REAL.items(): set_limits(root, s, j, lo, hi)
    out = O / f"xhand_{name}.urdf"; out.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode"))
    s["urdf"] = str(out.relative_to(R)); s["notes_repair"] = f"4 Dec XHand repair variant {name}: {ops}"
    (O / f"xhand_{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(name, ops, {j: [round(math.degrees(v)) for v in s["joint_limits"][j]] for j in {o[1] for o in ops if o[0] in ("rz", "lim")}})


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
