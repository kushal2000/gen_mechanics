"""SHARPA with its near-useless DOFs HIDDEN from the policy (1 Dec 2026; the user: "cmc abduction is not imp in sharpa. i would
almost hide it from policy"). Same mechanism as experiments/30nov_sharpa/make_locked.py: revolute -> fixed at 0 in the
calibrated URDF and the joint dropped from the spec, so the env has no token, observation or action for it.
  lockabd        thumb CMC abduction + the four finger MCP abductions (±2 deg on this URDF)
  lockabdpinky   lockabd + the pinky CMC
Registered as sharpa_left_uniform_handonly_canonmount_<tag>."""
import json, os, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R / "assets/urdf/unified_dynamics_commercial_hands/sharpa"
ABD = ["left_thumb_CMC_AA", "left_index_MCP_AA", "left_middle_MCP_AA", "left_ring_MCP_AA", "left_pinky_MCP_AA"]
VARIANTS = {"lockabd": ABD, "lockabdpinky": ABD + ["left_5_pinky_CMC"]}
base = json.loads((D / "sharpa_left_canonmount.spec.json").read_text())
for tag, joints in VARIANTS.items():
    s = json.loads(json.dumps(base)); txt = (R / s["urdf"]).read_text()
    for jn in joints:
        m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S); assert m, jn
        blk = m.group(0)
        new = re.sub(r'type="revolute"', 'type="fixed"', blk, count=1)
        new = re.sub(r'\s*<axis[^>]*/>', "", new); new = re.sub(r'\s*<limit[^>]*/>', "", new); new = re.sub(r'\s*<dynamics[^>]*/>', "", new)
        txt = txt.replace(blk, new)
        child = re.search(r'<child\s+link="([^"]+)"', blk).group(1); parent = re.search(r'<parent\s+link="([^"]+)"', blk).group(1)
        s["hand_joint_names"].remove(jn); s["joint_limits"].pop(jn, None); s["hand_default_joint_pos"].pop(jn, None)
        adj = {}
        for a, nb in s["adjacent_links"].items():
            a2 = parent if a == child else a
            adj.setdefault(a2, set()).update(parent if b == child else b for b in nb)
        s["adjacent_links"] = {a: sorted(b - {a}) for a, b in adj.items()}
    u = D / f"sharpa_left_canonmount_{tag}.urdf"; u.write_text(txt)
    s["urdf"] = str(u.relative_to(R)); s["notes_lock"] = f"fixed at 0 (hidden from the policy): {joints} (01dec_calibration_audit/make_sharpa_hidden.py)"
    t = D / f".sharpa_left_canonmount_{tag}.spec.json.tmp"; t.write_text(json.dumps(s, indent=1))
    os.replace(t, D / f"sharpa_left_canonmount_{tag}.spec.json")
    print(tag, len(s["hand_joint_names"]), "joints left")
