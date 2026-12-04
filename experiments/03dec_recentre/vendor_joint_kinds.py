"""Geometric joint kind for every vendor hand joint (3 Dec 2026), with the grammar's meaning of each kind: at q = 0,
with d = the link the joint moves (joint -> next actuated joint or fingertip) and a = the joint axis, both palm frame:
roll if |a.d| > cos 45 deg (axis along the link), else flexion if the tip's motion a x d is closer to the palm normal n
than to the palm plane, else abduction. Thumb flexion is measured against its own opposition plane, so for the thumb
(the digit whose base is farthest from the palm's l axis) 'flexion' = the motion closer to n than to its finger direction's
in-plane normal. -> printed table + experiments/03dec_recentre/vendor_joint_kinds.json"""
import glob, json, sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
sys.path.insert(0, str(R / "experiments/03dec_recentre"))
import make_fb  # noqa: E402

def kinds(spec_path):
    s = get_robot_spec(spec_path); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    sj = json.loads(Path(spec_path).read_text()); B = np.asarray(sj.get("palm_frame_axes") or np.eye(3))   # rows n, w, l
    base = r.base_link; act = set(s.hand_joint_names); parent = {J.child: J for J in r.joint_map.values()}
    T = lambda l: r.get_transform(l, base)
    out = {}
    for tip, off in zip(s.fingertip_body_names, s.fingertip_offsets):
        chain, l = [], tip
        while l in parent:
            if parent[l].name in act: chain.append(parent[l])
            l = parent[l].parent
        chain = chain[::-1]
        pts = [T(J.child)[:3, 3] for J in chain] + [(T(tip) @ np.r_[off, 1.0])[:3]]
        for i, J in enumerate(chain):
            a = T(J.child)[:3, :3] @ np.asarray(J.axis, float); a /= np.linalg.norm(a)
            d = pts[-1] - pts[i]
            for k in range(i + 1, len(pts)):
                if np.linalg.norm(pts[k] - pts[i]) > 5e-3: d = pts[k] - pts[i]; break
            d /= np.linalg.norm(d)
            a_p, d_p = B @ a, B @ d                      # palm frame (n, w, l)
            if abs(a_p @ d_p) > np.cos(np.radians(45)): out[J.name] = "roll"; continue
            m = np.cross(a_p, d_p); m /= np.linalg.norm(m)
            out[J.name] = "flex" if abs(m[0]) >= np.hypot(m[1], m[2]) else "abd"
    return out

if __name__ == "__main__":
    allk = {}
    for f in sorted(glob.glob(str(R / "debug_outputs/recentre_03dec/fbf/*_fbf.spec.json"))):
        h = Path(f).name.split("_")[0]; k = kinds(f); allk[h] = k
        print(f"{h:8s}", "  ".join(f"{j}:{v}" for j, v in k.items()))
    (R / "experiments/03dec_recentre/vendor_joint_kinds.json").write_text(json.dumps(allk, indent=1))
