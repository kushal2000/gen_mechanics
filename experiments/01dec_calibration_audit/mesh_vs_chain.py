"""Where are each finger link's COLLISION meshes relative to the kinematic segment the joint tokens describe (joint ->
next joint or fingertip pad)? (1 Dec 2026; the user's hypothesis for Dex3 / SHARPA: a URDF-vs-collision-mesh mismatch.)
Per hand joint, in its child link's frame: the segment s = [0, link_vec]; for the link's collision vertices, the
centroid's perpendicular offset from the segment's line, its signed part along the curl direction (axis x link_vec,
where the finger moves for +q), the 90th-percentile radius about the line, and how far the mesh reaches past the
segment's ends. Grammar designs (centred 20 mm boxes + capsule tips) are the reference.
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/mesh_vs_chain.py"""
import sys, json, numpy as np, yourdfpy
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.finger_layout import finger_layout
from hand_sampler.design_space import joint_axes_and_link_vectors
from tip_check import tip_points
HANDS = ["wuji2_left_uniform_handonly_canoncmount", "allegro_left_uniform_handonly_canoncmount",
         "leap_left_uniform_handonly_canoncmount_abd30", "tesollo_left_uniform_handonly_canoncmount",
         "xhand_left_uniform_handonly_canoncmount", "shadow_left_uniform_handonly_canonmount",
         "dex3_left_uniform_handonly_canoncmount", "sharpa_left_uniform_handonly_canonmount",
         str(R / "debug_outputs/coevolve/v14/k5_allf/hands/g0012r05_041318/g0012r05_041318.spec.json"),
         str(R / "debug_outputs/coevolve/v14/k5_allf/hands/g0018r05_001313/g0018r05_001313.spec.json")]
out = {}
for ref in HANDS:
    s = get_robot_spec(ref)
    r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=False)
    child = {j.name: j.child for j in r.robot.joints}
    ax, lv = joint_axes_and_link_vectors(s.urdf_path, s.hand_joint_names, s.fingertip_body_names, s.fingertip_offsets)
    rows = []
    for fi, js in enumerate(finger_layout(s).fingers):
        for k, j in enumerate(js):
            P = tip_points(s.urdf_path, child[s.hand_joint_names[j]], r)
            v = lv[j]; L = np.linalg.norm(v)
            if P is None or L < 1e-6:
                continue
            u = v / L; t = P @ u                                   # along the segment (m)
            perp = P - np.outer(t, u); d = np.linalg.norm(perp, axis=1)
            c = P.mean(0); cperp = c - (c @ u) * u
            curl = np.cross(ax[j], u); curl /= max(np.linalg.norm(curl), 1e-9)
            rows.append({"finger": fi, "k": k, "last": k == len(js) - 1, "len_mm": L * 1000,
                         "centroid_off_mm": np.linalg.norm(cperp) * 1000, "curl_side_off_mm": float(cperp @ curl) * 1000,
                         "radius90_mm": float(np.percentile(d, 90)) * 1000,
                         "past_end_mm": max(0.0, float(t.max()) - L) * 1000, "before_start_mm": max(0.0, -float(t.min())) * 1000})
    name = Path(ref).name.replace(".spec.json", "").split("_left")[0]
    out[name] = rows
    A = lambda key, sel=lambda x: True: np.median([x[key] for x in rows if sel(x)]) if any(sel(x) for x in rows) else float("nan")  # noqa: E731
    M = lambda key: max(x[key] for x in rows)  # noqa: E731
    print(f"{name:18s} links {len(rows):2d} | centroid off med {A('centroid_off_mm'):5.1f} max {M('centroid_off_mm'):5.1f} mm | "
          f"curl-side off med {A('curl_side_off_mm'):6.1f} | radius90 med {A('radius90_mm'):5.1f} | "
          f"tip link: off {A('centroid_off_mm', lambda x: x['last']):5.1f}, past pad {A('past_end_mm', lambda x: x['last']):5.1f} mm", flush=True)
Path(R / "experiments/01dec_calibration_audit/mesh_vs_chain.json").write_text(json.dumps(out, indent=1))
