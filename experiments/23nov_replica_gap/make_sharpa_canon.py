"""SHARPA in the grammar's conventions (24 Nov 2026), from the uniform-dynamics vendor hand (sharpa_left.urdf):

  sharpa_left_canon.urdf      the vendor MJCF's (assets/mjcf/left_sharpa_ha4_v2_1.xml) joint ranges restored where the
                              iiwa14 "adjusted_restricted" URDF we built from narrowed them (the four finger MCP_AA
                              +-0.3491 -> +-0.03491, thumb CMC_AA upper 0.3491 -> 0.1309), then make_canon.py's abduction
                              sign flip (the grammar's convention: flexion x abduction = -finger direction)
  sharpa_left_canonclip.urdf  canon with each joint's limits intersected with the v3 grammar's range for its kind
                              (flexion -30..90 deg, abduction / twist -30..30), as make_clip.py on the v5 branch

Registered (isaacsimenvs/common/robots/unified_dynamics_hands.py) as sharpa_left_uniform_handonly_canon / _canonclip.

    .venv_isaacsim/bin/python experiments/23nov_replica_gap/make_sharpa_canon.py
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/23nov_replica_gap")]
D = REPO / "assets/urdf/unified_dynamics_commercial_hands/sharpa"
MJCF = REPO / "assets/mjcf/left_sharpa_ha4_v2_1.xml"
KIND_DEG = {"F": (-30.0, 90.0), "A": (-30.0, 30.0), "R": (-30.0, 30.0)}


def joint_block(txt, jn):
    m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S)
    assert m, jn
    return m.group(0)


def set_limits(blk, lo, hi):
    blk = re.sub(r'lower="[^"]+"', f'lower="{lo:.6g}"', blk, count=1)
    return re.sub(r'upper="[^"]+"', f'upper="{hi:.6g}"', blk, count=1)


def limits(blk):
    return float(re.search(r'lower="([^"]+)"', blk).group(1)), float(re.search(r'upper="([^"]+)"', blk).group(1))


def kinds(name: str = "sharpa_left_uniform_handonly"):
    from hand_sampler.design_space import joint_axes_and_link_vectors
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    from coevolution.evolution.descriptors_v3 import _frames, joint_kinds
    s = get_robot_spec(name)
    pose, child_of = _frames(s)
    ax, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    out = {}
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        base = pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]
        Mt = pose(tip)
        pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        for j, k in zip(joints, joint_kinds(s, pose, child_of, ax, joints, pad - base)):
            out[s.hand_joint_names[j]] = k
    return out


def main():
    import make_canon
    src = (D / "sharpa_left.urdf").read_text()
    mj = {m.group(1): tuple(map(float, m.group(2).split()))
          for m in re.finditer(r'<joint name="([^"]+)"[^>]*range="([^"]+)"', MJCF.read_text())}
    txt, restored = src, []
    for jn in ("left_index_MCP_AA", "left_middle_MCP_AA", "left_ring_MCP_AA", "left_pinky_MCP_AA", "left_thumb_CMC_AA"):
        blk = joint_block(txt, jn)
        old = limits(blk)
        txt = txt.replace(blk, set_limits(blk, *mj[jn]))
        restored.append(f"{jn} {old[0]:+.4f}..{old[1]:+.4f} -> {mj[jn][0]:+.4f}..{mj[jn][1]:+.4f}")
    flip = make_canon.joints_to_flip("sharpa_left_uniform_handonly")
    for jn in flip:
        blk = joint_block(txt, jn)
        lo, hi = limits(blk)
        new = re.sub(r'(<axis[^>]*xyz=")([^"]+)(")',
                     lambda a: a.group(1) + " ".join(f"{-float(x):g}" for x in a.group(2).split()) + a.group(3), blk)
        txt = txt.replace(blk, set_limits(new, -hi, lo * -1))
    head = f"<!-- make_sharpa_canon.py: vendor ranges restored {restored}; abduction signs flipped {flip} -->\n"
    def tag(note, body):                                   # a comment after the XML declaration, not before it
        i = body.index("?>") + 2 if body.lstrip().startswith("<?xml") else 0
        return body[:i] + "\n" + note.strip() + body[i:]
    (D / "sharpa_left_canon.urdf").write_text(tag(head, txt))
    K, clipped = kinds(), []
    ctxt = txt
    for jn, k in K.items():
        blk = joint_block(ctxt, jn)
        lo, hi = limits(blk)
        a, b = (math.radians(v) for v in KIND_DEG[k])
        nlo, nhi = max(lo, a), min(hi, b)
        if abs(nlo - lo) > 1e-3 or abs(nhi - hi) > 1e-3:
            ctxt = ctxt.replace(blk, set_limits(blk, nlo, nhi))
            clipped.append(f"{jn} ({k}) {lo:+.3f}..{hi:+.3f} -> {nlo:+.3f}..{nhi:+.3f}")
    (D / "sharpa_left_canonclip.urdf").write_text(tag(head.replace("-->", f"; clipped to v3 kind ranges {clipped} -->"), ctxt))
    import json                                        # wrist.palm_frame reads <urdf>.spec.json: same palm, new limits
    base = json.loads((D / "sharpa_left.spec.json").read_text())
    for stem, body in (("sharpa_left_canon", txt), ("sharpa_left_canonclip", ctxt)):
        s = dict(base, urdf=str((D / f"{stem}.urdf").relative_to(REPO)))
        s["joint_limits"] = {jn: list(limits(joint_block(body, jn))) for jn in s["joint_limits"]}
        s["notes"] = f"{stem}: make_sharpa_canon.py (restored {len(restored)}, flipped {flip})"
        (D / f"{stem}.spec.json").write_text(json.dumps(s, indent=1))
    print("restored:", *restored, sep="\n  ")
    print("flipped:", flip)
    print("kinds:", K)
    print("clipped:", *clipped, sep="\n  ")


if __name__ == "__main__":
    main()
