"""LEAP for the headline vendor set (1 Dec 2026, the user: "yes clip to +-30"): the calibrated LEAP
(leap_left_canoncmount) with its three finger MCP abduction joints (j0, j4, j8; vendor +-60 deg) clipped to the grammar's
+-30 deg. The calibration audit (NOTES.md here) found this the one repeatable vendor fix: 0.08 -> 0.17 and 0.09 -> 0.15
(v14 gen 12, same-run, 200 episodes). Registered as leap_left_uniform_handonly_canoncmount_abd30; the unclipped hand stays
registered for reference. Spec staged outside the registry glob and moved in with os.replace (as 30nov_sharpa)."""
import json, math, os, re
from pathlib import Path

R = Path(__file__).resolve().parents[2]
H = R / "assets/urdf/unified_dynamics_commercial_hands/leap"
JOINTS, LIM = ("j0", "j4", "j8"), math.radians(30.0)

s = json.loads((H / "leap_left_canoncmount.spec.json").read_text())
t = (H / "leap_left_canoncmount.urdf").read_text()
for j in JOINTS:
    m = re.search(r'<joint[^>]*name="%s".*?</joint>' % j, t, re.S).group(0)
    lo, hi = (float(x) for x in re.search(r'lower="([^"]+)"[^>]*upper="([^"]+)"', m).groups())
    new = re.sub(r'upper="[^"]+"', f'upper="{min(hi, LIM):.9g}"', re.sub(r'lower="[^"]+"', f'lower="{max(lo, -LIM):.9g}"', m))
    t = t.replace(m, new)
    s["joint_limits"][j] = [max(s["joint_limits"][j][0], -LIM), min(s["joint_limits"][j][1], LIM)]
    print(f"{j}: [{math.degrees(lo):.0f}, {math.degrees(hi):.0f}] -> [{math.degrees(max(lo, -LIM)):.0f}, {math.degrees(min(hi, LIM)):.0f}] deg")
u = H / "leap_left_canoncmount_abd30.urdf"
u.write_text(t)
s["urdf"] = str(u.relative_to(R))
s["notes_abd30"] = "finger MCP abduction (j0, j4, j8) clipped from +-60 to the grammar's +-30 deg (1 Dec calibration audit)"
st = H / ".staging"; st.mkdir(exist_ok=True)
(st / "leap_left_canoncmount_abd30.spec.json").write_text(json.dumps(s, indent=1))
os.replace(st / "leap_left_canoncmount_abd30.spec.json", H / "leap_left_canoncmount_abd30.spec.json")
st.rmdir()
print("->", H / "leap_left_canoncmount_abd30.spec.json")
