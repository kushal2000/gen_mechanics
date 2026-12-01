"""Common descriptors for commercial hands and grammar designs, measured the same way from each URDF at q = 0 (30 Nov 2026):
fingers, joints per finger, spread (360 - largest gap between finger directions in the palm plane), opposition (widest
angle between two finger directions), finger lengths (joint-chain base -> fingertip pad), reach (palm centre -> farthest
pad), palm size (palm box extents in the palm plane), fingertip spread (largest pad-to-pad distance)."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))


def describe(ref: str) -> dict:
    from coevolution.evolution.descriptors_v3 import _frames
    from isaacsimenvs.common.robots import get_robot_spec
    from isaacsimenvs.common.robots.finger_layout import finger_layout
    s = get_robot_spec(ref); pose, child_of = _frames(s)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; n_ax, w_ax, l_ax = (e / np.linalg.norm(e, axis=1)[:, None])
    c = np.asarray(s.palm_center_offset)
    dirs, lens, pads, jpf = [], [], [], []
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        Mt = pose(tip); pad = Mt[:3, :3] @ np.asarray(s.fingertip_offsets[fi]) + Mt[:3, 3]
        base = pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]
        d = pad - base; dirs.append(np.degrees(np.arctan2(d @ w_ax, d @ l_ax))); lens.append(np.linalg.norm(d) * 1000)
        pads.append(pad); jpf.append(len(joints))
    a = np.sort(np.mod(dirs, 360)); gap = np.diff(np.concatenate([a, a[:1] + 360])).max() if len(a) > 1 else 360
    opp = max((min(abs(x - y) % 360, 360 - abs(x - y) % 360) for i, x in enumerate(dirs) for y in dirs[i + 1:]), default=0)
    P = np.asarray(pads); tipspread = max((np.linalg.norm(p - q) for i, p in enumerate(P) for q in P[i + 1:]), default=0) * 1000
    ext = np.asarray(kp[1:] - kp[:1]); palm_w, palm_l = np.linalg.norm(ext[1]) * 1000, np.linalg.norm(ext[2]) * 1000
    return {"fingers": len(jpf), "joints": int(sum(jpf)), "joints_per_finger": jpf, "spread": round(360 - gap),
            "opposition": round(opp), "finger_len_mm": [round(x) for x in lens], "reach_mm": round(max(np.linalg.norm(p - c) for p in P) * 1000),
            "palm_w_mm": round(palm_w), "palm_l_mm": round(palm_l), "tip_spread_mm": round(tipspread)}


if __name__ == "__main__":
    print(json.dumps(describe(sys.argv[1])))
