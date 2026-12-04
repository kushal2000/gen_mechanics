"""P2 rest-pose rule (3 Dec 2026, the user: "dex 3 rest pose is also super ood"): the grammar's q = 0 finger is straight
along its facing, tilted 0..60 deg out of the palm plate toward the grasp side (v3.MAX_TILT_DEG, never 90). Any vendor
finger whose q = 0 tilt is outside [0, 60] gets its first flexion joint (descriptors_v3.joint_kinds) RE-ZEROED at the
angle q* (within the joint's limits) that brings the tilt to the nearest legal value: the joint origin is rotated by q*
about its axis, limits shift by -q*. Axes, links, geometry unchanged. Of the 8 hands only Dex3's thumb (+88 deg)
triggers it. -> debug_outputs/recentre_03dec/fbz/<hand>_fbz.{urdf,spec.json} (from the fbf set)"""
import glob, json, math, re, shutil, sys
from pathlib import Path
import numpy as np, yourdfpy
from scipy.spatial.transform import Rotation as Rot
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402
from coevolution.evolution.descriptors_v3 import _frames, joint_kinds  # noqa: E402
O = R / "debug_outputs/recentre_03dec"; Z = O / "fbz"; Z.mkdir(exist_ok=True)
TOL = 7.5
for f in sorted(glob.glob(str(O / "fbf/*_fbf.spec.json"))):
    h = Path(f).name.split("_")[0]; s = get_robot_spec(f); sj = json.loads(Path(f).read_text())
    r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]
    pose, child_of = _frames(s)
    ax, _ = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    txt = Path(s.urdf_path).read_text(); changes = []
    def tilt(fi, joints, tip, cfg):
        r.update_cfg(cfg)
        base = r.get_transform(r.joint_map[s.hand_joint_names[joints[0]]].child, r.base_link)[:3, 3]
        M = r.get_transform(tip, r.base_link); pad = (M @ np.r_[s.fingertip_offsets[fi], 1.0])[:3]
        d = B @ (pad - base); return math.degrees(math.asin(np.clip(d[0] / np.linalg.norm(d), -1, 1)))
    zero = {j: 0.0 for j in r.actuated_joint_names}
    for fi, (joints, tip) in enumerate(zip(finger_layout(s).fingers, s.fingertip_body_names)):
        t0 = tilt(fi, joints, tip, zero)
        if -TOL <= t0 <= 60 + TOL: continue
        target = 60.0 if t0 > 60 else 0.0
        kinds = joint_kinds(s, pose, child_of, ax, joints, None if False else (pose(tip)[:3, 3] - pose(child_of[s.hand_joint_names[joints[0]]])[:3, 3]))
        jn = next(s.hand_joint_names[j] for j, k in zip(joints, kinds) if k == "F")
        J = r.joint_map[jn]; qs = np.linspace(J.limit.lower, J.limit.upper, 721)
        ts = np.array([tilt(fi, joints, tip, {**zero, jn: q}) for q in qs]); q = float(qs[np.argmin(np.abs(ts - target))])
        m = re.search(r'<joint\s[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S); blk = m.group(0)
        o = re.search(r'<origin([^>]*)/>', blk).group(1)
        rpy = [float(v) for v in re.search(r'rpy="([^"]+)"', o).group(1).split()] if 'rpy="' in o else [0, 0, 0]
        axis = np.array([float(v) for v in re.search(r'<axis[^>]*xyz="([^"]+)"', blk).group(1).split()])
        new = " ".join(f"{v:.9g}" for v in (Rot.from_euler("xyz", rpy) * Rot.from_rotvec(q * axis / np.linalg.norm(axis))).as_euler("xyz"))
        o2 = re.sub(r'rpy="[^"]+"', f'rpy="{new}"', o) if 'rpy="' in o else o + f' rpy="{new}"'
        lim = re.search(r'<limit([^>]*)/>', blk).group(1)
        lo, hi = float(re.search(r'lower="([^"]+)"', lim).group(1)) - q, float(re.search(r'upper="([^"]+)"', lim).group(1)) - q
        lim2 = re.sub(r'lower="[^"]+"', f'lower="{lo:.6f}"', re.sub(r'upper="[^"]+"', f'upper="{hi:.6f}"', lim))
        txt = txt.replace(blk, blk.replace(f"<origin{o}/>", f"<origin{o2}/>").replace(f"<limit{lim}/>", f"<limit{lim2}/>"))
        if "joint_limits" in sj: sj["joint_limits"][jn] = [lo, hi]
        changes.append(f"{tip}: tilt {t0:+.0f} -> {ts[np.argmin(np.abs(ts - target))]:+.0f} deg, {jn} re-zeroed at {math.degrees(q):+.1f} deg")
    u = Z / f"{h}_fbz.urdf"
    for mm in set(re.findall(r'filename="([^"]+)"', txt)):
        if not mm.startswith(("/", "package:")): txt = txt.replace(f'filename="{mm}"', f'filename="{(Path(s.urdf_path).parent / mm).resolve()}"')
    u.write_text(txt); sj["urdf"] = str(u.relative_to(R)); sj["notes_fbz"] = "3 Dec rest-tilt rule: " + ("; ".join(changes) or "no change")
    (Z / f"{h}_fbz.spec.json").write_text(json.dumps(sj, indent=1)); print(f"{h:8s}", "; ".join(changes) or "no change")
