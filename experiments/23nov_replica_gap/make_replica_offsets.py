"""'Exact' replica with the vendor's real joint positions (24 Nov 2026). commercial_exact_axes_canon keeps only link LENGTHS:
its joints are collinear, a vendor's step sideways. Every finger joint origin is moved to the vendor's (relative to the
palm centre, after the mean shift of make_centred.py); axes, limits, shapes, masses and everything else unchanged."""
import json, shutil, sys
from pathlib import Path
import numpy as np, yourdfpy, xml.etree.ElementTree as ET
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R)); sys.path.insert(0, str(Path(__file__).parent))
from compare_tokens import tokens
from isaacsimenvs.common.robots import get_robot_spec
V = R / "debug_outputs/coevolve/v9"
for h in ("leap", "allegro", "tesollo", "xhand"):
    src = V / f"commercial_exact_axes_canon/{h}_v7"; dst = V / f"commercial_exact_offsets_canon/{h}_v7"; shutil.copytree(src, dst, dirs_exist_ok=True)
    rp = str((src / f"{h}_v7.spec.json").relative_to(R)); s = get_robot_spec(rp)
    Tv, Tr = tokens(f"{h}_left_uniform_handonly_canon"), tokens(rp)
    d = np.mean([r[1] - v[1] for v, r in zip(Tv, Tr)], axis=0)
    u = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_collision_scene_graph=False)
    Tp = u.get_transform(s.palm_body_name, u.base_link); kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]
    A = (e / np.linalg.norm(e, axis=1)[:, None]).T; c = np.asarray(s.palm_center_offset)
    want = {jn: c + A @ (v[1] + d) for jn, v in zip(s.hand_joint_names, Tv)}                 # palm body frame
    pose = {b: np.linalg.inv(Tp) @ u.get_transform(b, u.base_link) for b in u.link_map}
    body = dict(zip(s.hand_joint_names, s.joint_link_bodies)); newpos = {body[j]: want[j] for j in body}
    t = ET.parse(R / s.urdf_path); root = t.getroot(); mv = []
    for j in root.findall("joint"):
        n = j.get("name")
        if n not in want: continue
        par = j.find("parent").get("link"); pp = newpos.get(par, pose[par][:3, 3])
        o = j.find("origin"); new = pose[par][:3, :3].T @ (want[n] - pp)
        mv.append(np.linalg.norm(want[n] - pose[j.find("child").get("link")][:3, 3])); o.set("xyz", " ".join(f"{x:.9g}" for x in new))
    t.write(dst / f"{h}_v7.urdf"); j = json.loads((src / f"{h}_v7.spec.json").read_text()); j["urdf"] = str((dst / f"{h}_v7.urdf").relative_to(R))
    (dst / f"{h}_v7.spec.json").write_text(json.dumps(j)); print(h, "joints moved mm mean %.0f max %.0f" % (1e3 * np.mean(mv), 1e3 * np.max(mv)))
