"""Dex3 representation variants (3 Dec 2026, repair brief; helpers from repair/sharpa/make_variants.py). Every variant starts
from the calibrated fbf asset (debug_outputs/recentre_03dec/fbf/dex3_fbf.spec.json) and applies only brief-legal operations:
  rezero(joint, deg)      joint origin rotated by deg about its own axis, limits shifted by -deg (same kinematics, new q = 0)
  limits(joint, lo, hi)   joint range in degrees (URDF <limit> and spec joint_limits)
  lo_cover(joint)         if q = 0 fell outside the range after a re-zero, lower limit := 0 (rest = extended stop)
  shift(n, w, l)          palm body origin moved by (n, w, l) mm in the palm frame
Dex3 geometry (geom.py): thumb_1 +q swings the thumb toward +l (over the palm, toward the fingers); at q = 0 the thumb
points 88 deg out of the plate, tip 117 mm along +n (pen at 135 mm). thumb_0 is a roll about the palm normal -n.
-> debug_outputs/recentre_03dec/repair/dex3/dex3_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python experiments/03dec_recentre/repair/dex3/make_variants.py [name ...]"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/dex3"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/fbf/dex3_fbf.spec.json"


def _blk(txt, j):
    m = re.search(r'<joint\s[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(j), txt, re.S); assert m, j; return m.group(0)


def _lim(blk):
    lim = re.search(r'<limit([^>]*)/>', blk).group(1)
    return lim, float(re.search(r'lower="([^"]+)"', lim).group(1)), float(re.search(r'upper="([^"]+)"', lim).group(1))


def set_limits(txt, s, j, lo, hi):
    blk = _blk(txt, j); lim, _, _ = _lim(blk)
    lim2 = re.sub(r'lower="[^"]+"', f'lower="{lo:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{hi:.6f}"', lim))
    s["joint_limits"][j] = [lo, hi]; return txt.replace(blk, blk.replace(f"<limit{lim}/>", f"<limit{lim2}/>"))


def rezero(txt, s, j, deg):
    blk = _blk(txt, j); th = math.radians(deg)
    o = re.search(r'<origin([^>]*)/>', blk).group(1)
    rpy = [float(v) for v in re.search(r'rpy="([^"]+)"', o).group(1).split()] if 'rpy="' in o else [0, 0, 0]
    axis = np.array([float(v) for v in re.search(r'<axis[^>]*xyz="([^"]+)"', blk).group(1).split()])
    new = " ".join(f"{v:.9g}" for v in (Rot.from_euler("xyz", rpy) * Rot.from_rotvec(th * axis / np.linalg.norm(axis))).as_euler("xyz"))
    o2 = re.sub(r'rpy="[^"]+"', f'rpy="{new}"', o) if 'rpy="' in o else o + f' rpy="{new}"'
    txt = txt.replace(blk, blk.replace(f"<origin{o}/>", f"<origin{o2}/>"))
    _, lo, hi = _lim(_blk(txt, j)); return set_limits(txt, s, j, lo - th, hi - th)


def shift(txt, s, n, w, l):
    """Move the palm body origin by c = (n, w, l) mm (palm_frame columns = n, w, l in palm-body coordinates)."""
    import xml.etree.ElementTree as ET
    F = np.asarray(s["palm_frame"], float); c = (F @ np.array([n, w, l])) / 1000.0   # 4 Dec fix: palm_frame COLUMNS are n, w, l (wrist.py); rows were wrong on LEAP/Dex3/Shadow
    root = ET.fromstring(txt); palm = s["palm_body"]
    def mv(el):
        o = el.find("origin")
        if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
        o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
    link = root.find(f"link[@name='{palm}']")
    for k in ("visual", "collision", "inertial"):
        for el in link.findall(k): mv(el)
    for jj in root.findall("joint"):
        if jj.find("parent").get("link") == palm: mv(jj)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")


D = math.radians
T0, T1, T2 = (f"left_hand_thumb_{i}_joint" for i in range(3))
FIN = [f"left_hand_{f}_{i}_joint" for f in ("index", "middle") for i in (0, 1)]


def out(T):
    """thumb tilted T deg out of the plate along its OWN facing (-l, away from the fingers): thumb_1 re-zeroed by -(88 - T)."""
    return [("rezero", T1, -(88 - T)), ("lo_cover", T1)]


VARIANTS = {
    "ctl": [],
    # batch 1: thumb rest tilt, outward (fbz went the other way, +38 deg over the palm: 0.28 / 0.09)
    "out60": out(60), "out45": out(45), "out30": out(30), "out0": out(0),
    "out60u": out(60) + [("limits", T1, -30, 88)],                      # + thumb_1 lower limit to the grammar window
    # batch 2 (out30 0.69 / out0 0.64 / ctl 0.46 at 100 envs): around out30
    "out15": out(15),
    "out30_fu": out(30) + [("limits", j, -30, 90 if j.endswith("0_joint") else 100) for j in FIN],   # fingers cover the window
    "out30_t0p30": out(30) + [("rezero", T0, 30)],                      # thumb plane swung 30 deg toward the index (-w)
    "out30_t0m30": out(30) + [("rezero", T0, -30)],                     # ... toward the middle (+w); range [-30, 90] = window
    "out30_t0w": out(30) + [("limits", T0, -60, 90)],                   # thumb_0 range widened to cover the window
    "out30_pc20": out(30) + [("rezero", j, 20) for j in FIN if j.endswith("0_joint")],   # fingers tilted 20 deg toward the pen
    # batch 3 (300 envs: out45 the only one that also helps v15; thumb_0 window coverage helps v16): combinations
    "out45_t0m30": out(45) + [("rezero", T0, -30)],
    "out45_t0w": out(45) + [("limits", T0, -60, 90)],
    "out60_t0w": out(60) + [("limits", T0, -60, 90)],
    "out45_t2u": out(45) + [("limits", T2, -30, 100)],                  # thumb IP may hyper-extend to the window's -30
    "out45_t0w_t2u": out(45) + [("limits", T0, -60, 90), ("limits", T2, -30, 100)],
    # batch 4 (t0m30: v16 up, v15 down; t0w: both up at 100 envs): smaller thumb-plane shift, wider thumb_0, fingers
    "out45_t0m15": out(45) + [("rezero", T0, -15)],                     # range [-45, 75]
    "out45_t0m15w": out(45) + [("rezero", T0, -15), ("limits", T0, -45, 90)],
    "out45_t0ww": out(45) + [("limits", T0, -90, 90)],
    "out45_fu": out(45) + [("limits", j, -30, 90 if j.endswith("0_joint") else 100) for j in FIN],
    "out45_t0w_fu": out(45) + [("limits", T0, -60, 90)] + [("limits", j, -30, 90 if j.endswith("0_joint") else 100) for j in FIN],
}


def build(name, ops):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; txt = u.read_text()
    s["joint_limits"] = {k: list(v) for k, v in s["joint_limits"].items()}
    for op in ops:
        k, *a = op
        if k == "rezero": txt = rezero(txt, s, a[0], a[1])
        elif k == "limits": txt = set_limits(txt, s, a[0], D(a[1]), D(a[2]))
        elif k == "shift": txt = shift(txt, s, *a)
        elif k == "spec": s.update(a[0])
        elif k == "lo_cover":
            _, lo, hi = _lim(_blk(txt, a[0]))
            if lo > 0: txt = set_limits(txt, s, a[0], 0.0, hi)
        elif k == "union":                                   # every range := current range UNION grammar kind range
            for j in s["hand_joint_names"]:
                w = (-30, 30) if j == T0 else (-30, 90); _, lo, hi = _lim(_blk(txt, j))
                txt = set_limits(txt, s, j, min(lo, D(w[0])), max(hi, D(w[1])))
    for mm in set(re.findall(r'filename="([^"]+)"', txt)):
        if not mm.startswith(("/", "package:")): txt = txt.replace(f'filename="{mm}"', f'filename="{(u.parent / mm).resolve()}"')
    out = O / f"dex3_{name}.urdf"; out.write_text(txt); s["urdf"] = str(out.relative_to(R))
    s["notes_repair"] = f"3 Dec repair variant {name}: {ops}"
    (O / f"dex3_{name}.spec.json").write_text(json.dumps(s, indent=1)); print(name, ops)


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
