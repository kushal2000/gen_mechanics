"""SHARPA with the thumb CMC flexion joint RE-ZEROED at an opposed angle (2 Dec 2026, the user: "I would try changing
default sharpa pose"). q = 0 of left_1_thumb_CMC_FE becomes the old q = THETA (the joint origin is rotated by THETA about
the joint axis; limits shift by -THETA), so the policy's absolute joint observations and -30..90 deg action range are
centred on an opposed thumb, as the grammar's thumbs are. 3 Dec: built on the finger-base convention SHARPA (debug_outputs/recentre_03dec/fb/sharpa_fb; _lockcmcaa: pinky CMC and thumb
CMC abduction locked). Registered by spec path under debug_outputs/calibration_audit/assets/sharpa_rezero<THETA>.
    .venv_isaacsim/bin/python experiments/02dec_sharpa_kin/make_rezero.py 45 70 90"""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[2]; A = R / "debug_outputs/recentre_03dec/rezero"
SRC = R / "debug_outputs/recentre_03dec/fb/sharpa_fb.spec.json"
J = "left_1_thumb_CMC_FE"
for th in map(float, sys.argv[1:]):
    s = json.loads(SRC.read_text()); u = R / s["urdf"]; txt = u.read_text()
    m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(J), txt, re.S); blk = m.group(0)
    o = re.search(r'<origin([^>]*)/>', blk).group(1)
    rpy = [float(v) for v in re.search(r'rpy="([^"]+)"', o).group(1).split()] if 'rpy="' in o else [0, 0, 0]
    axis = np.array([float(v) for v in re.search(r'<axis[^>]*xyz="([^"]+)"', blk).group(1).split()])
    Rn = Rot.from_euler("xyz", rpy) * Rot.from_rotvec(np.radians(th) * axis / np.linalg.norm(axis))
    new_rpy = " ".join(f"{v:.9g}" for v in Rn.as_euler("xyz"))
    o2 = re.sub(r'rpy="[^"]+"', f'rpy="{new_rpy}"', o) if 'rpy="' in o else o + f' rpy="{new_rpy}"'
    lim = re.search(r'<limit([^>]*)/>', blk).group(1)
    lo, hi = float(re.search(r'lower="([^"]+)"', lim).group(1)), float(re.search(r'upper="([^"]+)"', lim).group(1))
    lo2, hi2 = lo - np.radians(th), hi - np.radians(th)
    lim2 = re.sub(r'lower="[^"]+"', f'lower="{lo2:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{hi2:.6f}"', lim))
    blk2 = blk.replace(f"<origin{o}/>", f"<origin{o2}/>").replace(f"<limit{lim}/>", f"<limit{lim2}/>")
    txt = txt.replace(blk, blk2)
    for mm in re.finditer(r'filename="([^"]+)"', txt):                       # absolute mesh paths (new folder)
        f = mm.group(1)
        if not f.startswith(("/", "package:")):
            txt = txt.replace(f'filename="{f}"', f'filename="{(u.parent / f).resolve()}"')
    name = f"sharpa_fb_rezero{int(th)}"; out = A / f"{name}.urdf"; out.write_text(txt)
    s["urdf"] = str(out.relative_to(R)); s["joint_limits"][J] = [lo2, hi2]
    s["notes_rezero"] = f"{J} re-zeroed at +{th:g} deg (origin rotated about its axis, limits shifted); on the finger-base convention asset (3 Dec)"
    (A / f"{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(name, f"limits {np.degrees(lo):.0f}..{np.degrees(hi):.0f} -> {np.degrees(lo2):.0f}..{np.degrees(hi2):.0f} deg")
