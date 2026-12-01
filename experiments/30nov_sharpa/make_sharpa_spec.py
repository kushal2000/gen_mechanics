"""SHARPA's uniform-dynamics spec JSON (30 Nov 2026), so it gets the same calibration tooling as the other seven vendor
hands (make_canon / make_centred / make_mount, replicas, the transfer monitors' vendor sets). SHARPA was registered from
Python only (unified_dynamics_hands._sharpa_uniform) and so was skipped by every tool that reads <hand>_left.spec.json.

The palm frame, palm box, fingertip pads and home pose are MEASURED by assets/urdf/unified_commercial_hands/onboard.py on
the uniform URDF (as for every other hand); gains, effort / velocity limits, density, friction from the uniform set; the
collision filters (adjacent_links) copied from the registered spec so physics is what SHARPA always had. Written to a
temporary name, loaded back with unified_hands.spec_from_json and checked against the registered spec, then renamed into
assets/urdf/unified_dynamics_commercial_hands/sharpa/sharpa_left.spec.json (no glob registers that bare name).
"""
import importlib.util, json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.unified_hands import spec_from_json

D = R / "assets/urdf/unified_dynamics_commercial_hands"
sp = importlib.util.spec_from_file_location("onboard", R / "assets/urdf/unified_commercial_hands/onboard.py")
ob = importlib.util.module_from_spec(sp); sp.loader.exec_module(ob)
reg = get_robot_spec("sharpa_left_uniform_handonly")
urdf = D / "sharpa/sharpa_left.urdf"
cfg = dict(vendor="sharpa/sharpa.urdf", palm=reg.palm_body_name, tips=list(reg.fingertip_body_names), thumb="thumb")  # names used as is
s = ob.measure("sharpa", cfg, urdf, "left")
ref = json.loads((D / "wuji2/wuji2_left.spec.json").read_text())          # the uniform set's shared fields
for k in ("stiffness", "damping", "armature", "effort_limit", "velocity_limit", "link_density_kg_m3", "friction",
          "palm_filter_depth"):
    s[k] = ref[k]
s["urdf"] = str(urdf.relative_to(R))
s["adjacent_links"] = {k: list(v) for k, v in reg.adjacent_links.items()}
s["notes_sharpa"] = "30 Nov 2026: measured by onboard.py on the uniform URDF (experiments/30nov_sharpa/make_sharpa_spec.py)"
tmp = D / "sharpa/sharpa_left.spec.json.tmp"
tmp.write_text(json.dumps(s, indent=1))
new = spec_from_json(tmp, name="sharpa_check")
checks = {
    "same joints": set(new.hand_joint_names) == set(reg.hand_joint_names),
    "same fingertips": set(new.fingertip_body_names) == set(reg.fingertip_body_names),
    "same palm body": new.palm_body_name == reg.palm_body_name,
    "same gains": all(abs(new.hand_stiffness[j] - reg.hand_stiffness[j]) < 1e-9 for j in reg.hand_joint_names),
    "same filters": {k: sorted(v) for k, v in new.adjacent_links.items()} == {k: sorted(v) for k, v in reg.adjacent_links.items()},
}
print("joint order (new):", new.hand_joint_names[:6], "...")
print("palm centre in palm body (new / registered):", np.round(new.palm_center_offset, 4), np.round(reg.palm_center_offset, 4))
print("palm keypoints max diff (m):", float(np.abs(np.asarray(new.palm_keypoints) - np.asarray(reg.palm_keypoints)).max()))
print("tip offsets max diff (m):", float(np.abs(np.asarray([new.fingertip_offsets[list(new.fingertip_body_names).index(t)] for t in reg.fingertip_body_names]) - np.asarray(reg.fingertip_offsets)).max()))
print(checks)
if all(checks.values()):
    os.replace(tmp, D / "sharpa/sharpa_left.spec.json"); print("-> sharpa_left.spec.json")
else:
    print("NOT installed; left at", tmp)
