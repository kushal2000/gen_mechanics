"""Grammar joint limits on every vendor hand (3 Dec 2026, the user: "joint limits in all hands are fake btw. we are free
to change it as long as we dont change the joint axis and kinematics itself"). Every actuated hand joint of the
finger-base convention assets gets the grammar's range, -30..90 deg (v3 grammar: every joint, abduction too), so the
policy's -30..90 deg command window maps one-to-one onto every joint: no unreachable range, no clamped commands. Joint
axes, origins, zeros, locks, geometry and dynamics untouched (URDF <limit> lower / upper and spec joint_limits only).
-> debug_outputs/recentre_03dec/gl/<hand>_gl.{urdf,spec.json}
    python3 experiments/03dec_recentre/make_grammar_limits.py"""
import glob, json, math, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = R / "debug_outputs/recentre_03dec"; G = O / "gl"; G.mkdir(exist_ok=True)
LO, HI = math.radians(-30.0), math.radians(90.0)
for f in sorted(glob.glob(str(O / "fb/*_fb.spec.json"))):
    s = json.loads(Path(f).read_text()); txt = (R / s["urdf"]).read_text(); n = 0
    for j in s["hand_joint_names"]:
        m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(j), txt, re.S); assert m, (f, j)
        blk = m.group(0)
        blk2 = re.sub(r'lower="[^"]+"', f'lower="{LO:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{HI:.6f}"', blk))
        txt = txt.replace(blk, blk2); n += 1
        if "joint_limits" in s: s["joint_limits"][j] = [LO, HI]
    h = Path(f).name.replace("_fb.spec.json", "")
    u = G / f"{h}_gl.urdf"; u.write_text(txt); s["urdf"] = str(u.relative_to(R))
    s["notes_gl"] = "3 Dec: every actuated joint -30..90 deg (the grammar's range); axes / origins / zeros unchanged"
    (G / f"{h}_gl.spec.json").write_text(json.dumps(s, indent=1)); print(f"{h:8s} {n} joints -> -30..90 deg")
