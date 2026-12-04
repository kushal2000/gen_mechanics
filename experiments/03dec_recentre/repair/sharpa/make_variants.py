"""SHARPA representation variants (3 Dec 2026, repair brief). Every variant starts from the calibrated fbf asset
(debug_outputs/recentre_03dec/fbf/sharpa_fbf.spec.json) and applies only brief-legal operations:
  rezero(joint, deg)      joint origin rotated by deg about its own axis, limits shifted by -deg (same kinematics, new q = 0)
  limits(joint, lo, hi)   joint range in degrees (URDF <limit> and spec joint_limits)
  shift(n, w, l)          palm body origin moved by (n, w, l) mm in the palm frame (as make_fb.py: palm visual / collision /
                          inertial and the joints leaving the palm shift by -c)
-> debug_outputs/recentre_03dec/repair/sharpa/<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python experiments/03dec_recentre/repair/sharpa/make_variants.py [name ...]"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/sharpa"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/fbf/sharpa_fbf.spec.json"
FING = ("index", "middle", "ring", "pinky")
MCP = {"index": "left_2_index_MCP_FE", "middle": "left_3_middle_MCP_FE", "ring": "left_4_ring_MCP_FE", "pinky": "left_pinky_MCP_FE"}
TH = "left_1_thumb_CMC_FE"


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
VARIANTS = {
    # thumb CMC flexion re-zeroed at 55 deg (the known +0.05 on spread20)
    "t55": [("rezero", TH, 55)],
    # stop the fist: cap finger PIP / DIP (and thumb IP) closure
    "curl60": [("limits", f"left_{f}_PIP", 0, 60) for f in FING] + [("limits", f"left_{f}_DIP", 0, 45) for f in FING]
              + [("limits", "left_thumb_IP", 0, 60)],
    "curl80": [("limits", f"left_{f}_PIP", 0, 80) for f in FING] + [("limits", f"left_{f}_DIP", 0, 60) for f in FING],
    # mount: palm-centre offsets
    "n12": [("shift", 12, 0, 0)],
    "l20": [("shift", 0, 0, 20)],
    # pre-curl rest pose: MCP flexion re-zeroed at +15 deg (grammar q = 0 tilt 0..60 toward the grasp side)
    "mcp15": [("rezero", MCP[f], 15) for f in FING],
    # Wuji-like rest fan (tips 8 deg apart; +q abduction moves the tip toward the thumb, -w): MCP_AA re-zeroed
    "fan8": [("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16)],
    # batch 2: combinations and mount offsets
    "t55_fan8": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16)],
    "t55_fan8_u": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("union",)],
    "t55_fan8_u_l20": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("union",), ("shift", 0, 0, 20)],
    "t55_u": [("rezero", TH, 55), ("union",)],
    "nm12": [("shift", -12, 0, 0)],
    "l35": [("shift", 0, 0, 35)],
    "t55_fan8_l20": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)],
    "ext78": [("spec", {"palm_extents_ours": [0.02, 0.0814, 0.078]})],
    # batch 3: thenar (thumb_MC) swing -- thumb CMC flexion range caps / re-zero; sideways mount offsets
    "tcap40": [("limits", TH, -10, 40)],
    "tcap60": [("limits", TH, -10, 60)],
    "tcap80": [("limits", TH, -10, 80)],
    "tm20": [("rezero", TH, -20), ("limits", TH, 0, 130)],
    "t55cap80": [("rezero", TH, 55), ("limits", TH, -65, 25)],
    "wp15": [("shift", 0, 15, 0)],
    "wm15": [("shift", 0, -15, 0)],
    # batch 4: distal-abduction twist (MCP_AA sits AFTER MCP_FE on SHARPA: abduction of a flexed finger twists it)
    "aa8": [("limits", f"left_{f}_MCP_AA", -8, 8) for f in FING],
    "fan8_aa8": [("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16)]
                + [("limits", f"left_{f}_MCP_AA", -8, 8) for f in FING],
    "taa5": [("limits", "left_thumb_MCP_AA", -5, 5)],
    "t55_fan8_l20_taa5": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20), ("limits", "left_thumb_MCP_AA", -5, 5)],
    "t55_fan8_l35": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 35)],
    "tmcp30": [("rezero", "left_thumb_MCP_FE", 30)],
    "t55_l20": [("rezero", TH, 55), ("shift", 0, 0, 20)],
    "fan8_l20": [("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)],
    # batch 5: abduction range is the lever (aa8 / taa5 hurt): every abduction joint -> the full grammar window +-30
    "aa30": [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING],
    "aa30_taa30": [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING] + [("limits", "left_thumb_MCP_AA", -30, 30)],
    "aa30_taa30_l20": [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING] + [("limits", "left_thumb_MCP_AA", -30, 30), ("shift", 0, 0, 20)],
    "t55_aa30_taa30": [("rezero", TH, 55)] + [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING] + [("limits", "left_thumb_MCP_AA", -30, 30)],
    "t55_fan8_l20_aa30_taa30": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)]
                               + [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING] + [("limits", "left_thumb_MCP_AA", -30, 30)],
    "fan8_l20_aa30_taa30": [("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)]
                           + [("limits", f"left_{f}_MCP_AA", -30, 30) for f in FING] + [("limits", "left_thumb_MCP_AA", -30, 30)],
    "taa30": [("limits", "left_thumb_MCP_AA", -30, 30)],
    "t55_taa30": [("rezero", TH, 55), ("limits", "left_thumb_MCP_AA", -30, 30)],
    # batch 6 (user request via coordinator): palm_extents_ours only (palm_centre_ours unchanged)
    "pe_old": [("spec", {"palm_extents_ours": [0.050, 0.085, 0.086]})],          # old vendor value = palm-body mesh bbox
    "pe_wuji": [("spec", {"palm_extents_ours": [0.020, 0.080, 0.077]})],         # Wuji's
    "pe_med": [("spec", {"palm_extents_ours": [0.020, 0.095, 0.101]})],          # grammar training median
    "pe_fing": [("spec", {"palm_extents_ours": [0.020, 0.081, 0.032]})],         # finger-base hull without the thumb base
    "best_pe_old": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)] + [("spec", {"palm_extents_ours": [0.050, 0.085, 0.086]})],
    "best_pe_wuji": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)] + [("spec", {"palm_extents_ours": [0.020, 0.080, 0.077]})],
    "best_pe_med": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)] + [("spec", {"palm_extents_ours": [0.020, 0.095, 0.101]})],
    "best_pe_fing": [("rezero", TH, 55), ("rezero", "left_index_MCP_AA", 8), ("rezero", "left_ring_MCP_AA", -8), ("rezero", "left_pinky_MCP_AA", -16), ("shift", 0, 0, 20)] + [("spec", {"palm_extents_ours": [0.020, 0.081, 0.032]})],
    # extension the window asks for: flexion lower limits -> -30 deg (as Wuji's -60 contains the window)
    "ext30": [("limits", MCP[f], -30, 90) for f in FING] + [("limits", f"left_{f}_PIP", -30, 100) for f in FING]
             + [("limits", f"left_{f}_DIP", -30, 80) for f in FING] + [("limits", "left_thumb_IP", -30, 100)],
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
        elif k == "union":                                   # every range := current range UNION grammar kind range
            for j in s["hand_joint_names"]:
                w = (-30, 30) if j.endswith("_AA") else (-30, 90); _, lo, hi = _lim(_blk(txt, j))
                txt = set_limits(txt, s, j, min(lo, D(w[0])), max(hi, D(w[1])))
    for mm in set(re.findall(r'filename="([^"]+)"', txt)):
        if not mm.startswith(("/", "package:")): txt = txt.replace(f'filename="{mm}"', f'filename="{(u.parent / mm).resolve()}"')
    out = O / f"sharpa_{name}.urdf"; out.write_text(txt); s["urdf"] = str(out.relative_to(R))
    s["notes_repair"] = f"3 Dec repair variant {name}: {ops}"
    (O / f"sharpa_{name}.spec.json").write_text(json.dumps(s, indent=1)); print(name, ops)


if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
