"""Tesollo DG-5F representation variants (3 Dec 2026, repair brief; helpers copied from repair/dex3/make_variants.py).
Every variant starts from the calibrated fbf asset (debug_outputs/recentre_03dec/fbf/tesollo_fbf.spec.json) and applies
only brief-legal operations:
  rezero(joint, deg)   joint origin rotated by deg about its own axis, limits shifted by -deg (same kinematics, new q = 0)
  limits(joint, lo, hi) joint range in degrees (URDF <limit> and spec joint_limits)
  shift(n, w, l)       palm body origin (= mount / palm centre) moved by (n, w, l) mm in the palm frame
  tip(f_mm, t_mm)      fingertip point on the distal axis at f_mm (fingers 2-4) / t_mm (thumb 1, pinky 5) from the distal joint
Tesollo geometry (geom.py): every finger's MCP-flex joint sits 18 mm above (+n) its abduction joint, so 13 of 20 joints lie
at n = +16 mm, where grammar joints are at n = 0. The thumb rises 42 mm on its first link and lies in the palm plane
pointing straight sideways (-w); lj_dg_1_1 (axis n, -22..51) swings it toward +l, lj_dg_1_2 (axis l, 0..180) tilts it
toward the pen. The vendor fingertip points are the tip cap's BASE (25.5 / 36.3 mm), 17.6 mm short of the geometry end.
-> debug_outputs/recentre_03dec/repair/tesollo/tesollo_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python experiments/03dec_recentre/repair/tesollo/make_variants.py [name ...]"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/tesollo"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/fbf/tesollo_fbf.spec.json"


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
J = lambda f, i: f"lj_dg_{f}_{i}"
T1, T2, P1 = J(1, 1), J(1, 2), J(5, 1)
TIPS = {"tip33": (33.0, 44.0), "tip41": (41.0, 52.0), "tip50": (50.0, 61.0)}   # tip50 overshoots the geometry (dose check)   # grammar capsule rule (geometry end - half width) / Wuji-like (end - 2 mm)

VARIANTS = {
    "ctl": [],
    # batch 1 (100 envs, v16:18): one knob each
    "tip33": [("tip", *TIPS["tip33"])],
    "n16": [("shift", 16, 0, 0)], "n8": [("shift", 8, 0, 0)],
    "t1mid": [("rezero", T1, 15)],                      # thumb in-plane swing at the middle of its range: [-37, 36]
    "t1w35": [("rezero", T1, 35)],                      # thumb in-plane direction -55 deg, as Wuji's
    "t2w": [("rezero", T2, 30)],                        # thumb tilt 22 -> 52 deg; range [-30, 150] contains the window
    "p1mid": [("rezero", P1, 30)],                      # pinky roll at the middle of its range: [-31, 30]
    # token-space scan of the mount n (not evaluated unless listed in a results file)
    # batch 2 (r1: ctl 0.54, tip33 1.21, n16 0.98, n8 0.80, thumb/pinky re-zeros 0.53-0.63): tip dose, tip x mount
    "tip41": [("tip", *TIPS["tip41"])], "tip50": [("tip", *TIPS["tip50"])],
    "tip33_n16": [("tip", *TIPS["tip33"]), ("shift", 16, 0, 0)], "tip41_n16": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0)],
    "tip33_n8": [("tip", *TIPS["tip33"]), ("shift", 8, 0, 0)],
    "tip33_n16_t1w35": [("tip", *TIPS["tip33"]), ("shift", 16, 0, 0), ("rezero", T1, 35)],
    # batch 3 (r2: tip41_n16 1.86 / 94%, tip50 1.42 >= tip41 1.40 >= tip33 1.23, ctl 0.56): around tip41_n16
    "tip50_n16": [("tip", *TIPS["tip50"]), ("shift", 16, 0, 0)],
    "tip41_n12": [("tip", *TIPS["tip41"]), ("shift", 12, 0, 0)], "tip41_n20": [("tip", *TIPS["tip41"]), ("shift", 20, 0, 0)],
    "tip41_n16_t1w35": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T1, 35)],
    "tip41_n16_t1mid": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T1, 15)],
    "tip41_n16_fan8": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", J(2, 1), 8), ("rezero", J(4, 1), -8), ("rezero", J(5, 2), -16)],
    "tip41_n16_p1mid": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", P1, 30)],
    # batch 4 (c1 300 envs: tip41_n16 1.77 / 1.30, ctl 0.59 / 0.51; t1mid on top 1.81 / 1.34): limits and thumb on tip41_n16
    "tip41_n16_gk": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("gk",)],          # every range = real UNION grammar kind
    "tip41_n16_t2w": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T2, 30)],
    "tip41_n16_t1mid_t2w": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T1, 15), ("rezero", T2, 30)],
    "tip41_n16_abd35": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0)] + [("limits", j, -35, 35) for j in (J(2, 1), J(3, 1), J(4, 1), J(5, 2))],
    "tip41_n16_t1mid_fan8": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T1, 15), ("rezero", J(2, 1), 8), ("rezero", J(4, 1), -8), ("rezero", J(5, 2), -16)],
    "tip41_n16_t1mid_p1mid": [("tip", *TIPS["tip41"]), ("shift", 16, 0, 0), ("rezero", T1, 15), ("rezero", P1, 30)],
    "n12": [("shift", 12, 0, 0)], "n20": [("shift", 20, 0, 0)], "n24": [("shift", 24, 0, 0)],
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
        elif k == "gk":
            g = json.loads((R / "debug_outputs/recentre_03dec/gk/tesollo_gk.spec.json").read_text())["joint_limits"]
            for j, (lo, hi) in g.items(): txt = set_limits(txt, s, j, lo, hi)
        elif k == "tip":
            f, t = a[0] / 1000, a[1] / 1000
            s["fingertip_offsets"] = [[0.0, -t, 0.0], [0.0, 0.0, f], [0.0, 0.0, f], [0.0, 0.0, f], [0.0, 0.0, t]]
    for mm in set(re.findall(r'filename="([^"]+)"', txt)):
        if not mm.startswith(("/", "package:")): txt = txt.replace(f'filename="{mm}"', f'filename="{(u.parent / mm).resolve()}"')
    out = O / f"tesollo_{name}.urdf"; out.write_text(txt); s["urdf"] = str(out.relative_to(R))
    s["notes_repair"] = f"3 Dec repair variant {name}: {ops}"
    (O / f"tesollo_{name}.spec.json").write_text(json.dumps(s, indent=1)); print(name, ops)


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
