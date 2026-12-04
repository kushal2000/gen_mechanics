"""Grammar-KIND limits on every calibrated vendor hand (3 Dec 2026; corrects make_grammar_limits.py, which gave
abduction joints -30..90 although grammar v7+ -- v15 / v16 -- gives them +-30, KIND_RANGE_DEG). Lesson from Wuji
(the best-transferring hand): every Wuji joint's real range CONTAINS its grammar kind range (flexion -60..90+ vs
-30..90, abduction +-40 vs +-30), so every angle the grammar allows is reachable. Rule: each joint's range = the UNION of its
real range and its grammar kind's range (flexion -30..90, abduction / roll -30..30): nothing real is removed, every
grammar-reachable angle becomes reachable, and Wuji is unchanged (its ranges already contain the grammar's). Kinds kinds by the grammar's own vendor classifier
(coevolution.evolution.descriptors_v3.joint_kinds: roll along the finger, flexion parallel to the last joint, else
abduction). Base = the fbf set (finger-base centre + filters); axes / origins / zeros unchanged.
-> debug_outputs/recentre_03dec/gk/<hand>_gk.{urdf,spec.json}"""
import glob, json, math, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402
from coevolution.evolution.descriptors_v3 import _frames, joint_kinds  # noqa: E402
O = R / "debug_outputs/recentre_03dec"; G = O / "gk"; G.mkdir(exist_ok=True)
RANGE = {"F": (-30.0, 90.0), "A": (-30.0, 30.0), "R": (-30.0, 30.0)}
for f in sorted(glob.glob(str(O / "fbf/*_fbf.spec.json"))):
    h = Path(f).name.split("_")[0]; s = get_robot_spec(f); sj = json.loads(Path(f).read_text())
    pose, child_of = _frames(s)
    ax, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    kind = {}
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        base = pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]; Mt = pose(tip)
        pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        for j, k in zip(joints, joint_kinds(s, pose, child_of, ax, joints, pad - base)):
            kind[s.hand_joint_names[j]] = k
    txt = Path(s.urdf_path).read_text(); changed = {}
    for j, k in kind.items():
        m = re.search(r'<joint\s[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(j), txt, re.S); blk = m.group(0)
        L = re.search(r'lower="([^"]+)"', blk); U = re.search(r'upper="([^"]+)"', blk)
        lo = min(float(L.group(1)), math.radians(RANGE[k][0])); hi = max(float(U.group(1)), math.radians(RANGE[k][1]))
        changed[j] = (round(math.degrees(float(L.group(1)))), round(math.degrees(float(U.group(1)))), round(math.degrees(lo)), round(math.degrees(hi)))
        txt = txt.replace(blk, re.sub(r'lower="[^"]+"', f'lower="{lo:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{hi:.6f}"', blk)))
        if "joint_limits" in sj: sj["joint_limits"][j] = [lo, hi]
    u = G / f"{h}_gk.urdf"; u.write_text(txt); sj["urdf"] = str(u.relative_to(R))
    sj["notes_gk"] = "3 Dec: limits = real range UNION grammar kind range (flex -30..90, abd / roll +-30), kinds by descriptors_v3.joint_kinds"
    (G / f"{h}_gk.spec.json").write_text(json.dumps(sj, indent=1))
    d = {j: v for j, v in changed.items() if v[:2] != v[2:]}
    print(f"{h:8s} {len(d)}/{len(changed)} joints widened:", " ".join(f"{j.replace('left_','').replace('l_','')[:14]}({kind[j]}) {v[0]}..{v[1]}->{v[2]}..{v[3]}" for j, v in d.items()))
