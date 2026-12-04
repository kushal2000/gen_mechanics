"""Vendor hands scaled uniformly to Wuji's reach (2 Dec 2026): is Wuji's zero-shot lead its SIZE? (Capsule fingers and 90 g
fingers did not close the gap; Wuji's reach is 133 mm, LEAP 182, Allegro 188, Tesollo 161, XHand 162, Shadow 153,
SHARPA 160, Dex3 123.) <h>_s133: every length scaled by k = 133 / reach about the palm body origin (= the palm centre
on the calibrated hands): joint / visual / collision / inertial origins, mesh scales, primitive colliders; inertial
mass x k^3 and inertia x k^5 (the importer derives masses from collider volume x density anyway); the spec's fingertip
offsets, palm centre / extents and home tip positions x k. Joints, limits, gains, axes unchanged; the pen is not scaled.
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/make_scale_variants.py"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
import make_variants as mv
mv.CAL["leap"] = "canoncmount_abd30"
REACH = json.load(open(R / "experiments/30nov_v15_plan/analysis/niche_space_v15.json"))["commercial"]
TARGET = REACH["wuji2"]["reach_mm"]


def vec(s):
    return [float(x) for x in s.split()]


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def scale(h):
    k = TARGET / REACH[h]["reach_mm"]
    s, t = mv.load(h); root = t.getroot()
    for o in root.iter("origin"):
        if o.get("xyz"):
            o.set("xyz", fmt([x * k for x in vec(o.get("xyz"))]))
    for m in root.iter("mesh"):
        m.set("scale", fmt([x * k for x in (vec(m.get("scale")) if m.get("scale") else [1, 1, 1])]))
    for b in root.iter("box"):
        b.set("size", fmt([x * k for x in vec(b.get("size"))]))
    for c in root.iter("cylinder"):
        c.set("radius", f"{float(c.get('radius')) * k:.9g}"); c.set("length", f"{float(c.get('length')) * k:.9g}")
    for sp in root.iter("sphere"):
        sp.set("radius", f"{float(sp.get('radius')) * k:.9g}")
    for ine in root.iter("inertial"):
        m = ine.find("mass")
        if m is not None:
            m.set("value", f"{float(m.get('value')) * k ** 3:.9g}")
        I = ine.find("inertia")
        if I is not None:
            for a in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                if I.get(a) is not None:
                    I.set(a, f"{float(I.get(a)) * k ** 5:.9g}")
    s = json.loads(json.dumps(s))
    s["fingertip_offsets"] = [[x * k for x in v] for v in s["fingertip_offsets"]]
    for key in ("palm_centre_in_palm_body", "palm_extents_ours", "palm_centre_ours"):
        if key in s:
            s[key] = [x * k for x in s[key]]
    if "fingertip_pos_home_ours" in s:
        s["fingertip_pos_home_ours"] = {a: [x * k for x in v] for a, v in s["fingertip_pos_home_ours"].items()}
    mv.write(f"{h}_s133", s, t, f"uniformly scaled x{k:.3f} to Wuji's reach ({REACH[h]['reach_mm']} -> {TARGET} mm; make_scale_variants.py)")


if __name__ == "__main__":
    for h in ("allegro", "leap", "tesollo", "xhand", "shadow", "sharpa", "dex3"):
        scale(h)
