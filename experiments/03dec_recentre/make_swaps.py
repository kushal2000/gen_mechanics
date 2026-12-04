"""Property swaps between Wuji and SHARPA (3 Dec 2026, the user: "the problem is so similar between wuji and sharpa").
Only joint LIMITS change (URDF <limit> and spec joint_limits); everything else is the finger-base convention asset.
  wuji_spread2         Wuji with SHARPA's restricted spread: index..pinky MCP abduction clamped to +-2 deg
  sharpa_spread20      SHARPA with its real (unrestricted vendor URDF) spread: index..pinky MCP_AA +-20 deg
  sharpa55_spread20    + thumb CMC_FE re-zeroed at 55 deg
-> debug_outputs/recentre_03dec/swaps/"""
import json, math, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = R / "debug_outputs/recentre_03dec"; S = O / "swaps"; S.mkdir(exist_ok=True)
JOBS = [("wuji_spread2", O / "fb/wuji2_fb.spec.json", [f"l_{f}_mcp_abd" for f in ("index_finger", "middle_finger", "ring_finger", "pinky")], 2.0),
        ("sharpa_spread20", O / "fb/sharpa_fb.spec.json", [f"left_{f}_MCP_AA" for f in ("index", "middle", "ring", "pinky")], 20.0),
        ("sharpa55_spread20", O / "rezero/sharpa_fb_rezero55.spec.json", [f"left_{f}_MCP_AA" for f in ("index", "middle", "ring", "pinky")], 20.0)]
for name, src, joints, deg in JOBS:
    s = json.loads(src.read_text()); txt = (R / s["urdf"]).read_text(); lim = math.radians(deg)
    for j in joints:
        m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(j), txt, re.S)
        assert m, (name, j)
        blk = m.group(0)
        blk2 = re.sub(r'lower="[^"]+"', f'lower="{-lim:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{lim:.6f}"', blk))
        txt = txt.replace(blk, blk2)
        if "joint_limits" in s and j in s["joint_limits"]: s["joint_limits"][j] = [-lim, lim]
    for mm in re.finditer(r'filename="([^"]+)"', txt):
        f = mm.group(1)
        if not f.startswith(("/", "package:")): txt = txt.replace(f'filename="{f}"', f'filename="{((R / s["urdf"]).parent / f).resolve()}"')
    u = S / f"{name}.urdf"; u.write_text(txt); s["urdf"] = str(u.relative_to(R))
    s["notes_swap"] = f"3 Dec: {', '.join(joints)} limits set to +-{deg:g} deg"
    (S / f"{name}.spec.json").write_text(json.dumps(s, indent=1)); print(name, "->", joints, f"+-{deg:g} deg")
