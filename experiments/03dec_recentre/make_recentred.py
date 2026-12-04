"""Re-centre SHARPA / Shadow the way Wuji is (3 Dec 2026). The olympics wrist mounts the palm body ORIGIN over the pen;
_canonmount puts it at the vendor palm-box centre, which for SHARPA / Shadow sits ~30 mm behind the knuckle row
(Wuji's _canoncmount, centred by its exact grammar replica, has the knuckles 7-26 mm ahead of the centre). Only the
palm body origin moves (as make_mount.py: palm visual / collision / inertial and the joints leaving the palm shift by -c),
c along the palm frame's l axis (fingers). Two conventions, both matched to Wuji:
  _kn   knuckle row (mean MCP of the 4 fingers) at Wuji's distance from the centre (18 mm)
  _mid  midpoint of thumb base and knuckle row at Wuji's (-6.5 mm)
  _gc   THE GRAMMAR'S RULE (v3.palm_centre_mm): area centroid of the convex hull of the finger bases (first actuated
        joint, palm plane, each grown by 10 mm); applied to Wuji / Allegro / XHand / Dex3 / LEAP / Tesollo it lands within
        0.2-8 mm of their _canoncmount centres, on SHARPA / Shadow 26-31 mm from _canonmount
Writes debug_outputs/recentre_03dec/<hand>_<tag>.{urdf,spec.json}.
    .venv_isaacsim/bin/python experiments/03dec_recentre/make_recentred.py"""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, yourdfpy
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
OUT = REPO / "debug_outputs/recentre_03dec"; OUT.mkdir(parents=True, exist_ok=True)
D = REPO / "assets/urdf/unified_dynamics_commercial_hands"
WUJI_KN, WUJI_MID = 18.0, -6.5                      # mm along l, measured below for Wuji _canoncmount
HANDS = {"sharpa": ("sharpa_left_uniform_handonly_canonmount_lockcmcaa", D / "sharpa/sharpa_left_canonmount_lockcmcaa.spec.json"),
         "shadow": ("shadow_left_uniform_handonly_canonmount_lockcmcfe", D / "shadow/shadow_left_canonmount_lockcmcfe.spec.json")}


def grammar_centre(ref):
    """(w, l) mm of the grammar palm centre rule, in the palm frame relative to the current centre; and the frame B."""
    import math
    from scipy.spatial import ConvexHull
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); pts = []
    for b in s.fingertip_body_names:
        link, first = b, None
        while link in parent:
            if parent[link].name in act: first = parent[link].child
            link = parent[link].parent
        pts.append(((r.get_transform(first, r.base_link)[:3, 3] - c) @ B.T * 1000)[1:])
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False); ring = np.column_stack([np.cos(a), np.sin(a)]) * 10.0
    P = np.concatenate([np.array(p) + ring for p in pts]); H = P[ConvexHull(P).vertices]
    x, y = H[:, 0], H[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; A = cr.sum() / 2
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * A), B


def rows(ref):
    """(knuckle-row mean l, thumb base l) in mm in the palm frame; thumb = the finger whose tip points most sideways."""
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    pf = lambda x: (np.asarray(x) - c) @ B.T * 1000  # noqa: E731
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); F = []
    for b, o in zip(s.fingertip_body_names, s.fingertip_offsets):
        link, first = b, None
        while link in parent:
            if parent[link].name in act: first = parent[link].child
            link = parent[link].parent
        F.append((pf(r.get_transform(first, r.base_link)[:3, 3]), pf((r.get_transform(b, r.base_link) @ np.r_[o, 1.0])[:3])))
    th = int(np.argmax([abs(t[1] - b[1]) for b, t in F]))
    kn = np.mean([b[2] for i, (b, t) in enumerate(F) if i != th]); return kn, F[th][0][2], B


def main():
    kn_w, th_w, _ = rows("wuji2_left_uniform_handonly_canoncmount"); print(f"Wuji: knuckles {kn_w:.1f} mm, thumb base {th_w:.1f}, mid {(kn_w + th_w) / 2:.1f}")
    for h, (ref, sp) in HANDS.items():
        kn, th, B = rows(ref)
        gwl, _ = grammar_centre(ref)
        for tag, dw, dl in (("kn", 0.0, kn - kn_w), ("mid", 0.0, (kn + th) / 2 - (kn_w + th_w) / 2), ("gc", gwl[0], gwl[1])):
            s = json.loads(sp.read_text()); c = (B[1] * dw + B[2] * dl) / 1000.0   # palm-frame (w, l), in palm-body coordinates
            t = ET.parse(REPO / s["urdf"]); root = t.getroot(); palm = s["palm_body"]
            def shift(el):
                o = el.find("origin")
                if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
                o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
            link = root.find(f"link[@name='{palm}']")
            for k in ("visual", "collision", "inertial"):
                for el in link.findall(k): shift(el)
            for j in root.findall("joint"):
                if j.find("parent").get("link") == palm: shift(j)
            for m in root.iter("mesh"):                                    # keep mesh paths valid from the new folder
                fn = m.get("filename")
                if fn and not fn.startswith(("/", "package:")): m.set("filename", str(((REPO / s["urdf"]).parent / fn).resolve()))
            u = OUT / f"{h}_{tag}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
            s.update(urdf=str(u.relative_to(REPO)), notes_recentre=f"3 Dec: palm origin moved w {dw:.1f}, l {dl:.1f} mm ({tag})")
            (OUT / f"{h}_{tag}.spec.json").write_text(json.dumps(s, indent=1))
            kn2, th2, _ = rows(str(OUT / f"{h}_{tag}.spec.json"))
            print(f"{h:7s} {tag:4s} shift w {dw:5.1f} l {dl:5.1f} mm -> knuckles {kn2:5.1f} (was {kn:5.1f}), thumb base {th2:5.1f} (was {th:5.1f})")


if __name__ == "__main__":
    main()
