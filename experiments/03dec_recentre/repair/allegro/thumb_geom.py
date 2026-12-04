"""Allegro thumb at different joint_12 / joint_13 poses: tip position (palm frame n, w, l mm), distal direction tilt out
of the palm plane (+ = toward the pen), and where +q on joint_14 moves the tip (flexion direction).
    .venv_isaacsim/bin/python thumb_geom.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
SP = R / "debug_outputs/recentre_03dec/cal2/allegro_gkc2.spec.json"
X0, s = tokens(SP); J = s["hand_joint_names"]; i14, i15 = J.index("joint_14_0"), J.index("joint_15_0")
for q12 in (0, 15, 30, 45, 60):
    for q13 in (0, 30, 45, 60):
        q = {"joint_12_0": np.radians(q12), "joint_13_0": np.radians(q13)}
        X, _ = tokens(SP, q); o15, a15, l15 = X[i15, :3], X[i15, 3:6], X[i15, 6:]
        tip = (o15 + l15) * 1000; d = l15 / np.linalg.norm(l15); fl = np.cross(a15, d)
        print(f"q12 {q12:3d} q13 {q13:3d}  tip n/w/l {np.round(tip).astype(int)}  distal tilt {np.degrees(np.arcsin(d[0])):5.1f}  dir {np.round(d,2)}  flex-dir {np.round(fl, 2)}")
