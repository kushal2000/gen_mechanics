"""SHARPA thumb lock alternatives on the current calibration (3 Dec 2026, the user: "locked spread joint can be
unlocked no"). The headline SHARPA (_lockcmcaa) locks the thumb CMC abduction to fit the grammar's 4-joints-per-finger
cap. Variants, each through the full calibration (finger-base palm centre as make_fb.py, limits = real UNION grammar kind
range as make_grammar_kind_limits.py, SimToolReal collision filters as glf/sharpa):
  mcpaa : lock the thumb MCP abduction instead -> thumb = CMC_FE, CMC_AA, MCP_FE, IP (Wuji's thumb layout; 4 joints)
  all5  : no thumb lock (5 thumb joints; pinky CMC still locked) -- beyond the grammar's cap
-> debug_outputs/recentre_03dec/thumblock/sharpa_{mcpaa,all5}.{urdf,spec.json}"""
import json, math, re, sys
from pathlib import Path
import numpy as np, xml.etree.ElementTree as ET
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R)]
import make_fb  # noqa: E402
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402
from coevolution.evolution.descriptors_v3 import _frames, joint_kinds  # noqa: E402
A = R / "assets/urdf/unified_dynamics_commercial_hands/sharpa"; O = R / "debug_outputs/recentre_03dec/thumblock"; O.mkdir(exist_ok=True)
RANGE = {"F": (-30.0, 90.0), "A": (-30.0, 30.0), "R": (-30.0, 30.0)}
filters = json.loads((R / "debug_outputs/recentre_03dec/glf/sharpa_glf.spec.json").read_text())["adjacent_links"]
for tag, suf in (("mcpaa", "lockmcpaa"), ("all5", "lockpinky")):
    src = A / f"sharpa_left_canonmount_{suf}.spec.json"; s = json.loads(src.read_text())
    cen, ext, B = make_fb.finger_base_frame(f"sharpa_left_uniform_handonly_canonmount_{suf}"); c = (cen @ B) / 1000.0
    t = ET.parse(R / s["urdf"]); root = t.getroot(); palm = s["palm_body"]
    def shift(el):
        o = el.find("origin")
        if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
        o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
    for k in ("visual", "collision", "inertial"):
        for el in root.find(f"link[@name='{palm}']").findall(k): shift(el)
    for j in root.findall("joint"):
        if j.find("parent").get("link") == palm: shift(j)
    for m in root.iter("mesh"):
        fn = m.get("filename")
        if fn and not fn.startswith(("/", "package:")): m.set("filename", str(((R / s["urdf"]).parent / fn).resolve()))
    u = O / f"sharpa_{tag}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
    s.update(urdf=str(u.relative_to(R)), palm_extents_ours=[0.020, float(ext[0]) / 1000, float(ext[1]) / 1000], adjacent_links=filters)
    sp = O / f"sharpa_{tag}.spec.json"; sp.write_text(json.dumps(s, indent=1))
    # limits = real UNION grammar kind range
    rs = get_robot_spec(str(sp)); pose, child_of = _frames(rs)
    ax, _ = joint_axes_and_link_vectors(rs.urdf_path, rs.hand_joint_names, rs.fingertip_body_names, rs.fingertip_offsets)
    txt = u.read_text(); log = []
    for fi, (joints, tip) in enumerate(zip(finger_layout(rs).fingers, rs.fingertip_body_names)):
        base = pose(child_of[rs.hand_joint_names[joints[0]]])[:3, 3]; Mt = pose(tip)
        pad = Mt[:3, :3] @ np.asarray(rs.fingertip_offsets[fi]) + Mt[:3, 3]
        for j, k in zip(joints, joint_kinds(rs, pose, child_of, ax, joints, pad - base)):
            jn = rs.hand_joint_names[j]
            blk = re.search(r'<joint\s[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S).group(0)
            lo0 = float(re.search(r'lower="([^"]+)"', blk).group(1)); hi0 = float(re.search(r'upper="([^"]+)"', blk).group(1))
            lo, hi = min(lo0, math.radians(RANGE[k][0])), max(hi0, math.radians(RANGE[k][1]))
            txt = txt.replace(blk, re.sub(r'lower="[^"]+"', f'lower="{lo:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{hi:.6f}"', blk)))
            if "joint_limits" in s: s["joint_limits"][jn] = [lo, hi]
            if "thumb" in jn: log.append(f"{jn.replace('left_','')}({k}) {math.degrees(lo0):.0f}..{math.degrees(hi0):.0f}->{math.degrees(lo):.0f}..{math.degrees(hi):.0f}")
    u.write_text(txt); s["notes_thumblock"] = f"3 Dec: {suf} + finger-base centre + real-union-grammar limits + SimToolReal filters"
    sp.write_text(json.dumps(s, indent=1)); print(tag, len(s["hand_joint_names"]), "joints; thumb:", "; ".join(log))
