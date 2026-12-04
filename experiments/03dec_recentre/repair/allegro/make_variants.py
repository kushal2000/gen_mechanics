"""Allegro representation variants (3 Dec 2026, repair brief). Base: calibration-v2 gkc2 asset (limits = real UNION grammar
kind; merged locks; tips at geometry end - 1 mm; mount at median joint n). Brief-legal ops only (helpers from
repair/tesollo/make_variants.py):
  ("rz", joint, deg)        re-zero: origin rotated by deg about the joint's own axis; limits = (REAL range - deg) UNION
                            the joint's grammar-kind window (abd/roll +-30, flex -30..90), as in gkc2
  ("lim", joint, lo, hi)    joint range in degrees
  ("shift", n, w, l)        mount / palm centre moved (mm, palm frame)
Allegro facts (tok.py / thumb_geom.py): finger joint_0/4/8 roll about the finger axis (axis l); thumb joint_12 = opposition
(axis l, tilts the thumb toward the pen, real 0..65), joint_13 = thumb roll about its own long axis (real -6..67; moves
no tip), joint_14/15 = thumb flexion whose axis at q = 0 lies along -n, so +q curls the thumb IN the palm plane (+l),
not toward the grasp side as in the grammar.
-> debug_outputs/recentre_03dec/repair/allegro/allegro_<name>.{urdf,spec.json}
    .venv_isaacsim/bin/python make_variants.py [name ...]"""
import json, math, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(R / "experiments/03dec_recentre/repair/tesollo"), str(R)]
from make_variants import set_limits, rezero, shift  # noqa: E402  (repair/tesollo helpers)
O = R / "debug_outputs/recentre_03dec/repair/allegro"; O.mkdir(parents=True, exist_ok=True)
SRC = R / "debug_outputs/recentre_03dec/cal2/allegro_gkc2.spec.json"
REAL = json.loads((R / "debug_outputs/recentre_03dec/cal2/allegro_fbfc2.spec.json").read_text())["joint_limits"]
GK = json.loads(SRC.read_text())["joint_limits"]
D = math.radians
KIND = {j: ((-30, 90) if math.degrees(GK[j][1]) > 80 else (-30, 30)) for j in GK}     # flex vs abd/roll, from gkc2
ROLLS = ["joint_0_0", "joint_4_0", "joint_8_0"]
VARIANTS = {
    "ctl": [],
    # screen 1: thumb rest pose + ranges the policy saturates
    "m12": [("rz", "joint_12_0", 32.5)],                       # opposition at the middle of its real range (tilt 15 -> 47 deg)
    "m13": [("rz", "joint_13_0", 30.5)],                       # thumb roll at the middle of its real range
    "m12m13": [("rz", "joint_12_0", 32.5), ("rz", "joint_13_0", 30.5)],
    "f13": [("rz", "joint_13_0", 60)],                         # thumb flexion toward the grasp side at q = 0
    "m12f13": [("rz", "joint_12_0", 32.5), ("rz", "joint_13_0", 60)],
    "w12": [("lim", "joint_12_0", -30, 90)],                   # opposition range opened to the window (policy saturates at 65)
    "r45": [("lim", j, -45, 45) for j in ROLLS],               # finger rolls (policy pins index roll at -30)
    # screen 2 (r1, 100 envs v16: ctl 1.09, w12 1.44, f13 1.37, m13 1.12, m12m13 1.08, m12f13 1.19, r45 0.92, m12 0.84)
    "f13w12": [("rz", "joint_13_0", 60), ("lim", "joint_12_0", -30, 90)],
    "f45w12": [("rz", "joint_13_0", 45), ("lim", "joint_12_0", -30, 90)],
    "f67w12": [("rz", "joint_13_0", 67), ("lim", "joint_12_0", -30, 90)],
    "t14w12": [("rz", "joint_14_0", 30), ("lim", "joint_12_0", -30, 90)],      # thumb points forward (+l) like Wuji's
    "f13w12t14": [("rz", "joint_13_0", 60), ("rz", "joint_14_0", 30), ("lim", "joint_12_0", -30, 90)],
    # screen 3 (r2: ctl 1.05, w12 1.31, f13 1.31, f67w12 1.36, f45w12 1.22, t14w12 1.25, f13w12 1.16, f13w12t14 1.23)
    "r10": [("lim", j, -10, 10) for j in ROLLS],               # finger rolls narrowed (policy pins the index roll)
    "w12r10": [("lim", "joint_12_0", -30, 90)] + [("lim", j, -10, 10) for j in ROLLS],
    "w12l20": [("lim", "joint_12_0", -30, 90), ("shift", 0, 0, 20)],      # mount 20 mm toward the fingers
    "w12lm20": [("lim", "joint_12_0", -30, 90), ("shift", 0, 0, -20)],    # mount 20 mm toward the thumb / wrist
    "w12fbf": [("real",), ("lim", "joint_12_0", -30, 90)],                # real vendor limits elsewhere (fbfc2)
    # confirm 2 (c1 300 envs v16 / v15: ctl 1.00 / 1.52, w12 1.38 / 1.41, w12fbf 1.34 / 1.27, f13 1.26 / 2.25, f67w12 1.21 / 2.04)
    "f45": [("rz", "joint_13_0", 45)], "f67": [("rz", "joint_13_0", 67)],
    "f13fbf": [("real",), ("rz", "joint_13_0", 60), ("lim", "joint_13_0", -66, 7)],   # real limits everywhere
    # figure-only poses (not evaluated): the thumb opposition where the v16 policy pins it, old cap vs opened range
    "viz_opp65": [("rz", "joint_12_0", 65)], "viz_opp90": [("rz", "joint_12_0", 90)],
}

def build(name, ops):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; txt = u.read_text()
    s["joint_limits"] = {k: list(v) for k, v in s["joint_limits"].items()}
    for k, *a in ops:
        if k == "rz":
            j, deg = a; txt = rezero(txt, s, j, deg); lo, hi = REAL[j]; kl, kh = KIND[j]
            txt = set_limits(txt, s, j, min(lo - D(deg), D(kl)), max(hi - D(deg), D(kh)))
        elif k == "lim": txt = set_limits(txt, s, a[0], D(a[1]), D(a[2]))
        elif k == "shift": txt = shift(txt, s, *a)
        elif k == "spec": s.update(a[0])
        elif k == "real":
            for j, (lo, hi) in REAL.items(): txt = set_limits(txt, s, j, lo, hi)
    for mm in set(re.findall(r'filename="([^"]+)"', txt)):
        if not mm.startswith(("/", "package:")): txt = txt.replace(f'filename="{mm}"', f'filename="{(u.parent / mm).resolve()}"')
    out = O / f"allegro_{name}.urdf"; out.write_text(txt); s["urdf"] = str(out.relative_to(R))
    s["notes_repair"] = f"3 Dec repair variant {name}: {ops}"
    (O / f"allegro_{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(name, ops, {j: [round(math.degrees(v)) for v in s["joint_limits"][j]] for j in {o[1] for o in ops if o[0] in ("rz", "lim")}})

if __name__ == "__main__":
    for n in (sys.argv[1:] or VARIANTS): build(n, VARIANTS[n])
