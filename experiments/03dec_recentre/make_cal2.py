"""Calibration v2 (3 Dec 2026): the GENERAL rules found by the per-hand repair agents, applied to all 8 hands.
  1. merge mid-chain locked joints into the previous link (merge_locked.py; SHARPA thumb metacarpal read 0 mm)
  2. fingertip point = where the fingertip body's collision geometry (+ fixed children) ends along the distal direction,
     minus 1 mm (Wuji / Allegro already sit there; Tesollo's sat 17.6 mm short, Shadow's 6-7.5 mm) -- repair/tesollo
  3. mount n = the median palm-normal height of the hand's joint origins at q = 0, so the joints sit at n = 0 as on every
     grammar hand (Tesollo's MCPs sat 16 mm up) -- repair/tesollo
Base sets: gk (real UNION grammar-kind limits) and fbf (real limits). SHARPA also as thumb-lock swap (mcpaa: CMC_AA free,
MCP_AA locked = Wuji's thumb layout). -> debug_outputs/recentre_03dec/cal2/<hand>_<base>c2.{urdf,spec.json}"""
import json, sys
from pathlib import Path
import numpy as np, trimesh, yourdfpy
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "experiments/03dec_recentre"), str(R / "experiments/03dec_recentre/repair/tesollo"), str(R)]
from merge_locked import merge  # noqa: E402
from make_variants import shift  # noqa: E402  (repair/tesollo: palm body origin moved by (n, w, l) mm in the palm frame)
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
O = R / "debug_outputs/recentre_03dec"; C = O / "cal2"; C.mkdir(exist_ok=True)
HANDS = ["wuji2", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"]

def tip_rule(s, r):
    out, log = [], []
    for b, off in zip(s.fingertip_body_names, s.fingertip_offsets):
        off = np.asarray(off, float); d = off / np.linalg.norm(off); ext = []
        for bb in [b] + [J.child for J in r.joint_map.values() if J.parent == b and J.type == "fixed"]:
            T = np.eye(4) if bb == b else [J for J in r.joint_map.values() if J.child == bb][0].origin
            for c in r.link_map[bb].collisions:
                g = c.geometry
                if g.mesh is not None:
                    m = trimesh.load(g.mesh.filename, force="mesh")
                    if g.mesh.scale is not None: m.apply_scale(g.mesh.scale)
                    v = m.vertices
                elif g.sphere is not None: v = np.vstack([np.eye(3), -np.eye(3)]) * g.sphere.radius
                elif g.cylinder is not None or g.capsule is not None if hasattr(g, "capsule") else g.cylinder is not None:
                    cy = g.cylinder; v = np.array([[x, y, z] for x in (-cy.radius, cy.radius) for y in (-cy.radius, cy.radius) for z in (-cy.length / 2 - cy.radius, cy.length / 2 + cy.radius)])
                elif g.box is not None: v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(g.box.size) / 2
                else: continue
                M = T @ (c.origin if c.origin is not None else np.eye(4)); ext.append(((v @ M[:3, :3].T + M[:3, 3]) @ d).max())
        L = max(ext) - 0.001 if ext else np.linalg.norm(off)
        out.append((d * L).tolist()); log.append(f"{np.linalg.norm(off)*1000:.1f}->{L*1000:.1f}")
    return out, log

def joint_median_n(spec_path):
    s = get_robot_spec(spec_path); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    n = [(r.get_transform(r.joint_map[j].child, r.base_link)[:3, 3] - c) @ B[0] * 1000 for j in s.hand_joint_names]
    return float(np.median(n)), s, r

def build(src, name):
    tmp = C / f"{name}_tmp.spec.json"; merged = merge(src, tmp)
    nmed, s, r = joint_median_n(str(tmp)); sj = json.loads(tmp.read_text())
    tips, tlog = tip_rule(s, r); sj["fingertip_offsets"] = tips
    u = R / sj["urdf"]; txt = shift(u.read_text(), sj, nmed, 0.0, 0.0)
    out = C / f"{name}.urdf"; out.write_text(txt); sj["urdf"] = str(out.relative_to(R))
    sj["notes_cal2"] = f"3 Dec cal2 from {Path(src).name}: merged {merged}; tips {tlog}; mount n {nmed:+.1f} mm"
    (C / f"{name}.spec.json").write_text(json.dumps(sj, indent=1)); tmp.unlink(); (C / f"{name}_tmp.urdf").unlink()
    print(f"{name:18s} merged {list(merged) or '-'}  mount n {nmed:+5.1f} mm  tips {' '.join(tlog)}")

for base in ("gk", "fbf"):
    for h in HANDS: build(str(O / f"{base}/{h}_{base}.spec.json"), f"{h}_{base}c2")
build(str(O / "thumblock/sharpa_mcpaa.spec.json"), "sharpa_mcpaa_gkc2")
