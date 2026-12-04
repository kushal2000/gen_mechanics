"""Shadow repair (4 Dec 2026): fingertip motion per joint in the palm frame (n, w, l; mm; palm_frame COLUMNS are the axes,
body -> palm = F.T @ v), at q = 0 and after +20 deg on one joint (from a base pose). Kit-free FK.
    .venv_isaacsim/bin/python geom.py <spec.json> [base pose json]"""
import json, math, sys
from pathlib import Path
import numpy as np, yourdfpy
R = Path(__file__).resolve().parents[4]


def tips(sp, q):
    s = json.loads(Path(sp).read_text()); r = yourdfpy.URDF.load(str(R / s["urdf"]), load_meshes=False, build_scene_graph=True)
    r.update_cfg({j: q.get(j, 0.0) for j in r.actuated_joint_names})
    F = np.asarray(s["palm_frame"], float); c = np.asarray(s.get("palm_centre_in_palm_body", [0, 0, 0]), float); out = {}
    for b, off in zip(s["fingertip_body_names"], s["fingertip_offsets"]):
        T = r.get_transform(b, s["palm_body"]); p = T[:3, :3] @ np.asarray(off) + T[:3, 3]; out[b] = F.T @ (p - c) * 1000
    return out, s


if __name__ == "__main__":
    sp = sys.argv[1]; base = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    base = {k: math.radians(v) for k, v in base.items()}
    t0, s = tips(sp, base)
    for b, p in t0.items(): print(f"{b:10s} q0 tip n w l {np.round(p).astype(int)}")
    for j in s["hand_joint_names"]:
        q = dict(base); q[j] = q.get(j, 0) + math.radians(20); t1, _ = tips(sp, q)
        mv = {b: np.round(t1[b] - t0[b]).astype(int) for b in t0 if np.abs(t1[b] - t0[b]).max() > 0.5}
        print(f"  +20 {j:6s} {mv}")
