"""Capsule-collider variants (1 Dec 2026; the user's hypothesis: Dex3 / SHARPA do not transfer because their collision meshes
do not match the kinematic chain the joint tokens describe; mesh_vs_chain.py found Dex3's proximal phalanges 12 mm
palm-side of their segments and SHARPA's pinky-CMC link 36 mm off its 10 mm segment).

<h>_capsule: every finger link (child of a hand joint) gets ONE collider, a capsule spanning exactly its token segment
(joint origin -> link_vec end: the next joint of the chain or the fingertip pad), radius R_MM (the grammar's 10 mm,
lowered per finger pair if two fingers' capsules would touch at rest); fixed-attached descendants of finger links (tip
bodies etc.) lose their colliders; the palm collider, visuals, inertials, joints, limits and fingertip pads are
unchanged. Written as URDF cylinders + replace_cylinders_with_capsules (as grammar tips): cylinder length L - 2r centred
on the segment = a capsule from the joint to the end. Links shorter than 2r get a sphere at the segment's middle;
zero-length links (co-located 2-DOF knuckles) get no collider.
<h>_capsule_tipsonly: only each finger's last link (and its fixed descendants).
Files under debug_outputs/calibration_audit/assets (loaded by spec path; no registered asset touched).
    .venv_isaacsim/bin/python experiments/01dec_calibration_audit/make_capsule_variants.py
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(Path(__file__).parent)]
from make_variants import load, OUT, CAL  # noqa: E402
from hand_sampler.design_space import joint_axes_and_link_vectors  # noqa: E402
from isaacsimenvs.common.robots import get_robot_spec  # noqa: E402
from isaacsimenvs.common.robots.finger_layout import finger_layout  # noqa: E402

R_MM = 10.0


def rpy_z_to(u):
    """URDF rpy (fixed-axis X, Y, Z) of a rotation taking +z to unit vector u."""
    z = np.array([0, 0, 1.0]); v = np.cross(z, u); c = float(z @ u)
    if np.linalg.norm(v) < 1e-9:
        Rm = np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rm = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    sy = -Rm[2, 0]; pitch = np.arcsin(np.clip(sy, -1, 1))
    roll = np.arctan2(Rm[2, 1], Rm[2, 2]); yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
    return roll, pitch, yaw


def fk_frames(root):
    """link -> 4x4 pose in the root frame at q = 0 (URDF joint origins only)."""
    def T(o):
        xyz = [float(x) for x in (o.get("xyz") or "0 0 0").split()] if o is not None else [0, 0, 0]
        r, p, y = [float(x) for x in (o.get("rpy") or "0 0 0").split()] if o is not None else [0, 0, 0]
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        M = np.eye(4)
        M[:3, :3] = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                              [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                              [-sp, cp * sr, cp * cr]])
        M[:3, 3] = xyz
        return M
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), T(j.find("origin"))) for j in root.iter("joint")}
    cache = {}

    def pose(l):
        if l not in cache:
            cache[l] = pose(parent[l][0]) @ parent[l][1] if l in parent else np.eye(4)
        return cache[l]
    return pose


def seg_dist(p0, p1, q0, q1):
    """minimum distance between segments p0p1 and q0q1 (sampled; fine at mm scale)."""
    t = np.linspace(0, 1, 41)
    P = p0[None] + t[:, None] * (p1 - p0)[None]; Q = q0[None] + t[:, None] * (q1 - q0)[None]
    return float(np.min(np.linalg.norm(P[:, None] - Q[None], axis=-1)))


def build(h: str, tips_only: bool = False) -> str:
    s, t = load(h)
    root = t.getroot()
    spec = get_robot_spec(f"{h}_left_uniform_handonly_{CAL[h]}")
    ax, lv = joint_axes_and_link_vectors(spec.urdf_path, spec.hand_joint_names, spec.fingertip_body_names,
                                         spec.fingertip_offsets)
    jchild = {j.get("name"): j.find("child").get("link") for j in root.iter("joint")}
    jtype = {j.get("name"): j.get("type") for j in root.iter("joint")}
    kids = {}
    for j in root.iter("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append((j.get("name"), j.find("child").get("link")))
    links = {l.get("name"): l for l in root.iter("link")}
    pose = fk_frames(root)
    fingers = finger_layout(spec).fingers
    segs = {}                                      # link -> (finger, start, end) in its own frame
    strip = set()                                  # links whose colliders go
    for fi, js in enumerate(fingers):
        sel = js[-1:] if tips_only else js
        for j in sel:
            L = jchild[spec.hand_joint_names[j]]
            segs[L] = (fi, np.zeros(3), np.asarray(lv[j], float))
            strip.add(L)
            stack = [c for n, c in kids.get(L, []) if jtype[n] == "fixed"]      # fixed-attached descendants
            while stack:
                c = stack.pop(); strip.add(c); stack += [cc for n, cc in kids.get(c, []) if jtype[n] == "fixed"]
    # radius: 10 mm unless two different fingers' segments come closer than 2r + 1 mm at rest
    world = {L: (fi, (pose(L) @ np.r_[a, 1])[:3], (pose(L) @ np.r_[b, 1])[:3]) for L, (fi, a, b) in segs.items()}
    r = R_MM / 1000
    items = list(world.items())
    dmin = 1e9
    for i in range(len(items)):
        for k in range(i + 1, len(items)):
            (L1, (f1, a1, b1)), (L2, (f2, a2, b2)) = items[i], items[k]
            if f1 != f2:
                dmin = min(dmin, seg_dist(a1, b1, a2, b2))
    if dmin < 2 * r + 0.001:
        r = max(0.004, (dmin - 0.001) / 2)
    n_caps = n_sph = n_none = 0
    for L in strip:
        el = links[L]
        for c in list(el.findall("collision")):
            el.remove(c)
        if L not in segs:
            continue
        _, a, b = segs[L]; v = b - a; Ln = float(np.linalg.norm(v))
        if Ln < 1e-3:
            n_none += 1; continue
        col = ET.SubElement(el, "collision"); mid = (a + b) / 2
        if Ln <= 2 * r + 1e-4:
            ET.SubElement(col, "origin", xyz=" ".join(f"{x:.6g}" for x in mid), rpy="0 0 0")
            g = ET.SubElement(col, "geometry"); ET.SubElement(g, "sphere", radius=f"{r:.6g}"); n_sph += 1
        else:
            rr, pp, yy = rpy_z_to(v / Ln)
            ET.SubElement(col, "origin", xyz=" ".join(f"{x:.6g}" for x in mid), rpy=f"{rr:.9g} {pp:.9g} {yy:.9g}")
            g = ET.SubElement(col, "geometry"); ET.SubElement(g, "cylinder", radius=f"{r:.6g}", length=f"{Ln - 2 * r:.6g}")
            n_caps += 1
    name = f"{h}_capsule" + ("_tipsonly" if tips_only else "")
    u = OUT / f"{name}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
    s2 = dict(s, urdf=str(u.relative_to(R)), replace_cylinders_with_capsules=True,
              notes_audit=f"finger colliders -> capsules along the token segments, r {r * 1000:.1f} mm "
                          f"({n_caps} capsules, {n_sph} spheres, {n_none} zero-length links without a collider; "
                          f"{len(strip)} links stripped){'; last links only' if tips_only else ''} (make_capsule_variants.py)")
    (OUT / f"{name}.spec.json").write_text(json.dumps(s2, indent=1))
    print(f"{name}: r {r * 1000:.1f} mm (closest inter-finger segments {dmin * 1000:.1f} mm), {n_caps} capsules, "
          f"{n_sph} spheres, {n_none} none, {len(strip)} links stripped -> {(OUT / f'{name}.spec.json').relative_to(R)}")
    return str(OUT / f"{name}.spec.json")


if __name__ == "__main__":
    for h in ("dex3", "sharpa", "wuji2"):
        build(h)
    build("dex3", tips_only=True)
