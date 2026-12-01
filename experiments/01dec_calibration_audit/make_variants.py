"""Calibration-audit test variants (1 Dec 2026): new URDF + spec files under debug_outputs/calibration_audit/assets (loaded
by path; no registered asset is touched). Mesh paths are made absolute so the URDF can live elsewhere.
  <h>_mass90   every finger's links (mass AND inertia) scaled so the finger weighs <= 90 g, as the grammar's fingers
               (uniform density 1750 kg/m^3 over a vendor's convex hulls makes LEAP / Allegro / Tesollo / XHand fingers
               140-215 g against the grammar's ~90 g, with the same 0.5 N.m torque cap and gains)
  sharpa_aa20  SHARPA's finger MCP_AA limits back to the vendor MJCF's +-0.3491 rad (ours: +-0.03491, from the
               'adjusted_restricted' URDF) and the thumb CMC_AA to the MJCF's +-0.3491 (ours: -0.3491..0.1309)
  sharpa_aa20_mass90  both
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/make_variants.py
"""
import copy, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R)]
OUT = R / "debug_outputs/calibration_audit/assets"; OUT.mkdir(parents=True, exist_ok=True)
D = R / "assets/urdf/unified_dynamics_commercial_hands"
CAL = {h: ("canonmount" if h in ("shadow", "sharpa") else "canoncmount") for h in
       ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa")}


def load(h):
    s = json.loads((D / h / f"{h}_left_{CAL[h]}.spec.json").read_text())
    u = R / s["urdf"]; t = ET.parse(u)
    for m in t.getroot().iter("mesh"):                     # absolute mesh paths
        f = m.get("filename")
        if f and not f.startswith(("/", "package:")):
            m.set("filename", str((u.parent / f).resolve()))
    return s, t


def finger_links(s, root):
    """{finger index: set of link names}: each finger's first joint's child and its whole subtree."""
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    spec = get_robot_spec(f"{s['hand']}_left_uniform_handonly_{CAL[s['hand']]}")
    child = {j.get("name"): j.find("child").get("link") for j in root.iter("joint")}
    kids = {}
    for j in root.iter("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    out = {}
    for fi, js in enumerate(finger_layout(spec).fingers):
        stack, seen = [child[spec.hand_joint_names[js[0]]]], set()
        while stack:
            l = stack.pop(); seen.add(l); stack += kids.get(l, [])
        out[fi] = seen
    return out


def scale_mass(root, links, k):
    for l in root.iter("link"):
        if l.get("name") in links and l.find("inertial") is not None:
            m = l.find("inertial/mass"); m.set("value", f"{float(m.get('value')) * k:.9g}")
            i = l.find("inertial/inertia")
            for a in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"):
                if i is not None and i.get(a) is not None:
                    i.set(a, f"{float(i.get(a)) * k:.9g}")


def mass90(s, t, target=0.09):
    r = t.getroot(); fl = finger_links(s, r)
    mass = {l.get("name"): float(l.find("inertial/mass").get("value")) for l in r.iter("link") if l.find("inertial/mass") is not None}
    ks = {}
    for fi, links in fl.items():
        M = sum(mass.get(l, 0.0) for l in links); k = min(1.0, target / M) if M > 0 else 1.0
        scale_mass(r, links, k); ks[fi] = (round(M * 1000), round(k, 3))
    return ks


def aa20(t):
    r = t.getroot(); changed = []
    for j in r.iter("joint"):
        n = j.get("name") or ""
        if n.endswith("_MCP_AA") and "thumb" not in n or n == "left_thumb_CMC_AA":
            l = j.find("limit"); old = (l.get("lower"), l.get("upper")); l.set("lower", "-0.3491"); l.set("upper", "0.3491")
            changed.append((n, old))
    return changed


def write(name, s, t, note):
    u = OUT / f"{name}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
    s2 = dict(s, urdf=str(u.relative_to(R)), notes_audit=note)
    if "joint_limits" in s2:                                    # keep the spec's recorded limits in step with the URDF
        lim = {j.get("name"): [float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))]
               for j in t.getroot().iter("joint") if j.find("limit") is not None}
        s2["joint_limits"] = {k: lim.get(k, v) for k, v in s2["joint_limits"].items()}
    (OUT / f"{name}.spec.json").write_text(json.dumps(s2, indent=1))
    print(f"  -> {OUT.relative_to(R)}/{name}.spec.json: {note}")


if __name__ == "__main__" and len(sys.argv) == 1:
    for h in ("leap", "allegro", "tesollo", "xhand", "dex3", "shadow", "sharpa", "wuji2"):
        s, t = load(h); ks = mass90(s, t)
        write(f"{h}_mass90", s, t, f"finger link mass+inertia scaled to <= 90 g per finger: {ks}")
    s, t = load("sharpa"); ch = aa20(t)
    write("sharpa_aa20", s, t, f"MJCF abduction ranges: {ch}")
    s, t = load("sharpa"); aa20(t); ks = mass90(s, t)
    write("sharpa_aa20_mass90", s, t, f"MJCF abduction ranges + mass90 {ks}")


# --- added after experiment 2's planning (1 Dec): LEAP abduction travel -------------------------------------------------
# The grammar's abduction joints stop at +-30 deg (the exact replica leap_v7: f*_j1 [-30, 30]); actions span -30..90 deg
# for every joint and are clamped by each joint's real limit, so a command past 30 deg is harmless in training but swings
# a vendor LEAP finger (MCP abduction +-60 deg) twice as far.
def clip_joints(t, names, lo_deg, hi_deg):
    import math
    out = []
    for j in t.getroot().iter("joint"):
        if j.get("name") in names:
            l = j.find("limit"); lo, hi = float(l.get("lower")), float(l.get("upper"))
            nl, nh = max(lo, math.radians(lo_deg)), min(hi, math.radians(hi_deg))
            l.set("lower", f"{nl:.6g}"); l.set("upper", f"{nh:.6g}"); out.append(j.get("name"))
    return out


def leap_abd30():
    s, t = load("leap"); ch = clip_joints(t, {"j0", "j4", "j8"}, -30, 30)
    write("leap_abd30", s, t, f"finger MCP abduction clipped to the grammar's +-30 deg: {ch}")
    s, t = load("leap"); clip_joints(t, {"j0", "j4", "j8"}, -30, 30); ks = mass90(s, t)
    write("leap_abd30_mass90", s, t, f"abd30 + mass90 {ks}")


if __name__ == "__main__" and "--leap-abd" in sys.argv:
    leap_abd30()


# --- LEAP limits, both directions (1 Dec, after experiment 2: exact replica 0.28 vs vendor 0.09 in the same run) ------
LEAP_MAP = {"f0_j0": "j1", "f0_j1": "j0", "f0_j2": "j2", "f0_j3": "j3", "f1_j0": "j5", "f1_j1": "j4", "f1_j2": "j6", "f1_j3": "j7",
            "f2_j0": "j9", "f2_j1": "j8", "f2_j2": "j10", "f2_j3": "j11", "f3_j0": "j12", "f3_j1": "j13", "f3_j2": "j14", "f3_j3": "j15"}


def leap_limit_swaps():
    import glob
    rs = Path(glob.glob(str(R / "debug_outputs/coevolve/v9/commercial_exact_axes_canon/leap_v7/*.spec.json"))[0])
    vs, vt = load("leap")
    vlim = {j.get("name"): (j.find("limit").get("lower"), j.find("limit").get("upper")) for j in vt.getroot().iter("joint") if j.find("limit") is not None}
    for tag, which in (("leap_v7_vlim", set(LEAP_MAP)), ("leap_v7_abd60", {"f0_j1", "f1_j1", "f2_j1"})):
        s = json.loads(rs.read_text()); u = R / s["urdf"]; t = ET.parse(u)
        for m in t.getroot().iter("mesh"):
            f = m.get("filename")
            if f and not f.startswith(("/", "package:")):
                m.set("filename", str((u.parent / f).resolve()))
        for j in t.getroot().iter("joint"):
            if j.get("name") in which:
                lo, hi = vlim[LEAP_MAP[j.get("name")]]; j.find("limit").set("lower", lo); j.find("limit").set("upper", hi)
        write(tag, s, t, f"LEAP exact replica (v9 leap_v7) with the vendor's limits on {sorted(which)}")
    s, t = load("leap")
    rl = {j.get("name"): (j.find("limit").get("lower"), j.find("limit").get("upper"))
          for j in ET.parse(R / json.loads(rs.read_text())["urdf"]).getroot().iter("joint") if j.find("limit") is not None}
    inv = {v: k for k, v in LEAP_MAP.items()}
    for j in t.getroot().iter("joint"):
        if j.get("name") in inv:
            lo, hi = rl[inv[j.get("name")]]; j.find("limit").set("lower", lo); j.find("limit").set("upper", hi)
    write("leap_rlim", s, t, "vendor LEAP with the exact replica's limits on every joint")


if __name__ == "__main__" and "--leap-swaps" in sys.argv:
    leap_limit_swaps()


# --- every hand: abduction-type joints clipped to the grammar's +-30 deg (1 Dec, after experiment 3) ----------------
def abd30_all():
    sys.path.insert(0, str(R / "experiments/30nov_v15_plan/analysis"))
    import niche_axes as na
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    for h in ("wuji2", "leap", "allegro", "dex3", "tesollo", "xhand", "shadow", "sharpa"):
        ref = f"{h}_left_uniform_handonly_{CAL[h]}"
        spec = get_robot_spec(ref); dg = na.measure(ref)
        names = set()
        for d, js in zip(dg, finger_layout(spec).fingers):
            for lab, j in zip(d["lab"], js):
                if lab == "A":                                   # abduction relative to the digit's own flexion plane
                    names.add(spec.hand_joint_names[j])
        thumb = json.loads((D / h / f"{h}_left_{CAL[h]}.spec.json").read_text()).get("thumb_tip")
        tf = [i for i, tb in enumerate(spec.fingertip_body_names) if tb == thumb]
        fnames = {spec.hand_joint_names[j] for i, (d, js) in enumerate(zip(dg, finger_layout(spec).fingers)) if i not in tf
                  for lab, j in zip(d["lab"], js) if lab == "A"}
        s, t = load(h); ch = clip_joints(t, names, -30, 30)
        write(f"{h}_abdall30", s, t, f"abduction-type joints incl. the thumb's (URDF-measured 'A') clipped to +-30 deg: {sorted(ch)}")
        s, t = load(h); ch = clip_joints(t, fnames, -30, 30)
        write(f"{h}_abdf30", s, t, f"finger (non-thumb) abduction joints clipped to +-30 deg: {sorted(ch)}")


if __name__ == "__main__" and "--abd30-all" in sys.argv:
    abd30_all()


# --- diagnostic (1 Dec, after experiment 5): hyper-extension stops ------------------------------------------------------
# Wuji (the hand that transfers) lets every finger joint reach -60 deg; the zero-transfer hands stop flexion at 0 deg, and
# the policy commands the grammar's -30 deg there on 36-74% of steps. Flexion-type ('F') joints' lower limits widened to
# -30 deg: a diagnostic of whether those stops explain the failure, not a calibration fix (the real hands cannot).
def hyper30():
    sys.path.insert(0, str(R / "experiments/30nov_v15_plan/analysis"))
    import niche_axes as na
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    import math
    for h in ("xhand", "shadow", "tesollo", "dex3", "sharpa", "allegro"):
        ref = f"{h}_left_uniform_handonly_{CAL[h]}"; spec = get_robot_spec(ref); dg = na.measure(ref)
        names = {spec.hand_joint_names[j] for d, js in zip(dg, finger_layout(spec).fingers) for lab, j in zip(d["lab"], js) if lab == "F"}
        s, t = load(h); ch = []
        for j in t.getroot().iter("joint"):
            if j.get("name") in names:
                l = j.find("limit")
                if float(l.get("lower")) > math.radians(-30):
                    l.set("lower", f"{math.radians(-30):.6g}"); ch.append(j.get("name"))
        write(f"{h}_hyper30", s, t, f"DIAGNOSTIC: flexion lower limits widened to -30 deg on {sorted(ch)}")


if __name__ == "__main__" and "--hyper30" in sys.argv:
    hyper30()
