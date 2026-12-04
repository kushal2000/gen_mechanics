"""Kinematics check (4 Dec 2026): fingertip points and every link's collision-box centre in the palm body frame, at
random q, must match between a variant and ctl (slides and re-zeros change only the representation). Re-zeroed joints
are offset by their re-zero angle.   .venv_isaacsim/bin/python check_same.py <name> [rezero joint:deg ...]"""
import json, sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/leap"
def load(n):
    s = json.loads((O / f"leap_{n}.spec.json").read_text()); return s, yourdfpy.URDF.load(str(R / s["urdf"]), load_meshes=False, build_scene_graph=True)
s0, r0 = load("ctl"); s1, r1 = load(sys.argv[1]); off = {a.split(":")[0]: np.radians(float(a.split(":")[1])) for a in sys.argv[2:]}
rng = np.random.default_rng(0); err = 0
for _ in range(20):
    q = {j: rng.uniform(-0.5, 1.5) for j in r0.actuated_joint_names}
    r0.update_cfg(q); r1.update_cfg({j: v - off.get(j, 0) for j, v in q.items()})
    for b, o0, o1 in zip(s0["fingertip_body_names"], s0["fingertip_offsets"], s1["fingertip_offsets"]):
        p0 = r0.get_transform(b, s0["palm_body"]) @ np.r_[o0, 1]; p1 = r1.get_transform(b, s1["palm_body"]) @ np.r_[o1, 1]
        err = max(err, np.abs(p0 - p1).max())
    for L in r0.link_map:
        for c0, c1 in zip(r0.link_map[L].collisions, r1.link_map[L].collisions):
            T0 = r0.get_transform(L, s0["palm_body"]) @ (c0.origin if c0.origin is not None else np.eye(4))
            T1 = r1.get_transform(L, s1["palm_body"]) @ (c1.origin if c1.origin is not None else np.eye(4))
            err = max(err, np.abs(T0 - T1).max())
print(sys.argv[1:], "max |diff| over tips + collision frames, 20 random q:", f"{err:.2e}")
