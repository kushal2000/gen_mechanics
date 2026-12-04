"""Finger-base palm convention for every vendor hand (3 Dec 2026, the user: "palm center and convention should be
computed from the finger base positions ... this should take care of the thickness question too").
Exactly the grammar's rule (hand_sampler/grammar/v3.py palm_centre_mm / palm_extents_ours), applied to each vendor hand
from its finger bases (each finger's first actuated joint, in the current palm frame):
  * palm centre (w, l) = area centroid of the convex hull of the bases, each grown by 10 mm (half a grammar link width);
    n = the bases' mean n (the plate's mid-plane runs through the bases)
  * palm_extents_ours = [20 mm (the grammar plate), hull extent along w, hull extent along l]
  * palm frame axes unchanged (a plane fit through all bases is tilted 15-22 deg on Wuji / Allegro by the low thumb base)
Only the palm body origin moves (as make_mount.py: palm visual / collision / inertial and the joints leaving the palm
shift by -c); geometry, joints, dynamics untouched. Source = the variants every transfer number used until now.
-> debug_outputs/recentre_03dec/fb/<hand>_fb.{urdf,spec.json}
    .venv_isaacsim/bin/python experiments/03dec_recentre/make_fb.py"""
import json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, yourdfpy
from scipy.spatial import ConvexHull
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
D = REPO / "assets/urdf/unified_dynamics_commercial_hands"; OUT = REPO / "debug_outputs/recentre_03dec/fb"; OUT.mkdir(parents=True, exist_ok=True)
HANDS = {"wuji2": "canoncmount", "allegro": "canoncmount", "leap": "canoncmount_abd30", "xhand": "canoncmount", "tesollo": "canoncmount",
         "dex3": "canoncmount", "shadow": "canonmount_lockcmcfe", "sharpa": "canonmount_lockcmcaa"}


def finger_base_frame(ref):
    s = get_robot_spec(ref); r = yourdfpy.URDF.load(s.urdf_path, load_meshes=False, build_scene_graph=True)
    kp = np.asarray(s.palm_keypoints); e = kp[1:] - kp[:1]; B = e / np.linalg.norm(e, axis=1)[:, None]; c = kp[0] + e.sum(0) / 2
    parent = {J.child: J for J in r.joint_map.values()}; act = set(s.hand_joint_names); P = []
    for b in s.fingertip_body_names:
        link, first = b, None
        while link in parent:
            if parent[link].name in act: first = parent[link].child
            link = parent[link].parent
        P.append((r.get_transform(first, r.base_link)[:3, 3] - c) @ B.T * 1000)
    P = np.array(P); a = np.linspace(0, 2 * math.pi, 16, endpoint=False); ring = np.column_stack([np.cos(a), np.sin(a)]) * 10.0
    H = np.concatenate([p[1:] + ring for p in P]); H = H[ConvexHull(H).vertices]
    x, y = H[:, 0], H[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; A = cr.sum() / 2
    cwl = np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * A)
    return np.r_[P[:, 0].mean(), cwl], np.ptp(H, axis=0), B


def main():
    for h, suf in HANDS.items():
        ref = f"{h}_left_uniform_handonly_{suf}"; sp = D / h / f"{h}_left_{suf}.spec.json"
        cen, ext, B = finger_base_frame(ref)
        s = json.loads(sp.read_text()); c = (cen @ B) / 1000.0                       # (n, w, l) mm -> palm-body coordinates, m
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
        for m in root.iter("mesh"):
            fn = m.get("filename")
            if fn and not fn.startswith(("/", "package:")): m.set("filename", str(((REPO / s["urdf"]).parent / fn).resolve()))
        u = OUT / f"{h}_fb.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
        s.update(urdf=str(u.relative_to(REPO)), palm_extents_ours=[0.020, float(ext[0]) / 1000, float(ext[1]) / 1000],
                 notes_fb=f"3 Dec: finger-base convention; palm origin moved (n, w, l) {np.round(cen, 1).tolist()} mm; "
                          f"palm_extents_ours = [20 mm plate, base hull {np.round(ext, 0).tolist()} mm]")
        (OUT / f"{h}_fb.spec.json").write_text(json.dumps(s, indent=1))
        cen2, _, _ = finger_base_frame(str(OUT / f"{h}_fb.spec.json"))
        print(f"{h:8s} moved (n,w,l) {np.round(cen, 1)} mm -> residual {np.round(cen2, 1)}; extents [20, {ext[0]:.0f}, {ext[1]:.0f}] mm")


if __name__ == "__main__":
    main()
