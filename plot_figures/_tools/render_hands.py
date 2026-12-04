"""Studio renders of robot-hand URDFs (grammar designs or any URDF of boxes / cylinders / spheres / meshes), 4 Dec 2026.

Blender Cycles (pip `bpy` 4.2, GPU OptiX) on a transparent background: soft area lights, a shadow catcher for a gentle
contact shadow, bevelled parts, a fixed 3/4 camera in the palm frame (so every hand is shot the same way), auto-framed
to a circle (insets) or a square. Links are coloured by joint kind (flexion blue, abduction red, roll green; palm grey),
using the same rule as coevolution/evolution/descriptors_v3.joint_kinds: a joint is roll if its axis lies along the
finger (base -> tip, |cos| > 0.7), flexion if parallel to the finger's last joint axis, abduction otherwise. Each
revolute joint also gets a short dark axle along its axis, so stacked zero-length knuckles (FA / AF) stay visible.

Usage (from the repo root; re-executes itself under experiments/04dec_hand_renders/.venv_bpy if bpy is missing):
    python plot_figures/_tools/render_hands.py URDF_OR_FOLDER [...] --out DIR [--res 2000] [--samples 192]
        [--pose rest|curl] [--curl 0.25] [--style kind|porcelain] [--elev 48] [--azim -38] [--fit circle|square]
        [--no-shadow] [--cpu] [--list CSV --list-col urdf]
    python plot_figures/_tools/render_hands.py --sheet SHEET.png --out DIR [--captions CSV] [--cols 6]   (contact sheet)
A folder argument renders every *.urdf in it (or in its subfolders, one per design, as make_frontier.py writes them).
Output: DIR/<urdf stem>.png (RGBA). The venv: uv venv -p 3.11 .venv_bpy && uv pip install "bpy==4.2.*" numpy trimesh
pillow (see experiments/04dec_hand_renders/README.md).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
VENV_PY = R / "experiments/04dec_hand_renders/.venv_bpy/bin/python"

# ---------------------------------------------------------------- palette (sRGB hex)
KIND_HEX = {"flex": "#2F6FD0", "abd": "#E0483A", "roll": "#2E9E5B", None: "#B4B4B9"}
PALM_HEX = "#B9B9BE"
AXLE_HEX = "#2A2C31"
PORCELAIN_HEX = "#EDEBE6"


# ---------------------------------------------------------------- URDF + forward kinematics (numpy only)
def _f(s, n=3, d=0.0):
    return np.array([float(v) for v in s.split()]) if s else np.full(n, d)


def rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def tf(xyz, rpy):
    T = np.eye(4); T[:3, :3] = rpy_mat(rpy); T[:3, 3] = xyz; return T


def axis_angle(a, q):
    a = a / max(np.linalg.norm(a), 1e-12); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4); T[:3, :3] = np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K; return T


class Hand:
    """Links with visuals, joints, the root, fingers (the revolute chains hanging off the root) and joint kinds."""

    def __init__(self, urdf: Path):
        self.path = Path(urdf); root = ET.parse(self.path).getroot(); self.name = self.path.stem
        self.links, self.joints = {}, {}
        for L in root.findall("link"):
            vis = []
            for v in L.findall("visual"):
                o = v.find("origin"); g = v.find("geometry")[0]; col = v.find("material/color")
                vis.append(dict(T=tf(_f(o.get("xyz") if o is not None else None), _f(o.get("rpy") if o is not None else None)),
                                kind=g.tag, attr=dict(g.attrib),
                                rgba=_f(col.get("rgba"), 4) if col is not None else None))
            self.links[L.get("name")] = vis
        for J in root.findall("joint"):
            o = J.find("origin"); ax = J.find("axis"); lim = J.find("limit")
            self.joints[J.get("name")] = dict(
                type=J.get("type"), parent=J.find("parent").get("link"), child=J.find("child").get("link"),
                T=tf(_f(o.get("xyz") if o is not None else None), _f(o.get("rpy") if o is not None else None)),
                axis=_f(ax.get("xyz") if ax is not None else "1 0 0"),
                lim=(float(lim.get("lower", 0)), float(lim.get("upper", 0))) if lim is not None else (0.0, 0.0))
        kids = {j["child"] for j in self.joints.values()}
        self.root = next(n for n in self.links if n not in kids)
        self.children = {}
        for n, j in self.joints.items():
            self.children.setdefault(j["parent"], []).append(n)
        self._fingers(); self._kinds()

    def moving(self):
        return [n for n, j in self.joints.items() if j["type"] in ("revolute", "continuous", "prismatic")]

    def fk(self, q: dict | None = None):
        q = q or {}; W = {self.root: np.eye(4)}; JW = {}; stack = [self.root]
        while stack:
            p = stack.pop()
            for n in self.children.get(p, []):
                j = self.joints[n]; Tj = W[p] @ j["T"]; JW[n] = Tj
                M = axis_angle(j["axis"], q.get(n, 0.0)) if j["type"] in ("revolute", "continuous") else np.eye(4)
                if j["type"] == "prismatic":
                    M = np.eye(4); M[:3, 3] = j["axis"] * q.get(n, 0.0)
                W[j["child"]] = Tj @ M; stack.append(j["child"])
        return W, JW

    def _subtree_links(self, link):
        out, stack = [], [link]
        while stack:
            l = stack.pop(); out.append(l); stack += [self.joints[n]["child"] for n in self.children.get(l, [])]
        return out

    def _fingers(self):
        """Palm group = the root and everything fixed to it; each moving joint leaving the group starts a finger."""
        grp, stack = {self.root}, [self.root]
        while stack:
            l = stack.pop()
            for n in self.children.get(l, []):
                if self.joints[n]["type"] == "fixed":
                    grp.add(self.joints[n]["child"]); stack.append(self.joints[n]["child"])
        self.palm_links = grp; self.fingers = []
        for l in grp:
            for n in self.children.get(l, []):
                if n in self.joints and self.joints[n]["type"] != "fixed":
                    chain, cur = [], n
                    while cur is not None:                       # follow the longest chain (fingers are chains)
                        if self.joints[cur]["type"] != "fixed":
                            chain.append(cur)
                        nxt = self.children.get(self.joints[cur]["child"], [])
                        cur = max(nxt, key=lambda m: len(self._subtree_links(self.joints[m]["child"]))) if nxt else None
                    self.fingers.append(dict(joints=chain, links=self._subtree_links(self.joints[n]["child"])))

    def _vis_points(self, W, links):
        pts = []
        for l in links:
            for v in self.links[l]:
                M = W[l] @ v["T"]
                for c in _corners(v):
                    pts.append(M[:3, :3] @ c + M[:3, 3])
        return np.array(pts) if pts else np.zeros((0, 3))

    def _kinds(self):
        W, JW = self.fk(); self.kind = {}
        for f in self.fingers:
            base = JW[f["joints"][0]][:3, 3]; P = self._vis_points(W, f["links"])
            tip = P[np.argmax(np.linalg.norm(P - base, axis=1))] if len(P) else base + 1e-3
            d = (tip - base) / max(np.linalg.norm(tip - base), 1e-9); f["base"], f["tip"] = base, tip
            A = [JW[n][:3, :3] @ (self.joints[n]["axis"] / np.linalg.norm(self.joints[n]["axis"])) for n in f["joints"]]
            for n, a in zip(f["joints"], A):
                self.kind[n] = "roll" if abs(a @ d) > 0.7 else "flex" if abs(a @ A[-1]) > 0.7 else "abd"
        self.link_kind = {}
        for n, j in self.joints.items():                          # a link takes the kind of the joint that moves it
            if n in self.kind:
                for l in [j["child"]]:
                    self.link_kind[l] = self.kind[n]
        for n, j in self.joints.items():                          # fixed children inherit their parent's kind
            if j["type"] == "fixed" and j["parent"] in self.link_kind and j["child"] not in self.palm_links:
                self.link_kind[j["child"]] = self.link_kind[j["parent"]]

    def pose(self, mode="rest", curl=0.25):
        """rest: every joint at 0 (clipped into its range). curl: flexion joints at `curl` of their positive range."""
        q = {}
        for n in self.moving():
            lo, hi = self.joints[n]["lim"]; v = min(max(0.0, lo), hi)
            if mode == "curl" and self.kind.get(n) == "flex":
                v = curl * hi if hi > 0 else curl * lo
            q[n] = v
        return q

    def palm_frame(self, q):
        """(up, forward) unit vectors in the root frame: up = the side the fingers curl toward (palm normal),
        forward = mean finger direction projected into the palm plane."""
        W0, J0 = self.fk({n: 0.0 for n in self.moving()})
        bases = np.array([f["base"] for f in self.fingers]) if self.fingers else np.zeros((1, 3))
        # palm normal: the smallest principal axis of the palm geometry, else of the finger bases
        P = self._vis_points(W0, self.palm_links)
        C = (P if len(P) >= 4 else bases) - (P if len(P) >= 4 else bases).mean(0)
        n = np.linalg.svd(C, full_matrices=False)[2][-1]
        curl = self.pose("curl", 0.5); W1, _ = self.fk(curl)
        tips0 = np.array([f["tip"] for f in self.fingers]) if self.fingers else np.zeros((1, 3))
        tips1 = []
        for f in self.fingers:                                     # tip point moved rigidly with the last link
            last = self.joints[f["joints"][-1]]["child"]; T = W1[last] @ np.linalg.inv(W0[last])
            tips1.append(T[:3, :3] @ f["tip"] + T[:3, 3])
        s = np.sign(((np.array(tips1) - tips0) @ n).sum()) if self.fingers else 1.0
        up = n * (s if s != 0 else 1.0)
        fw = (tips0 - P.mean(0) if len(P) else tips0).mean(0); fw = fw - (fw @ up) * up
        if np.linalg.norm(fw) < 1e-6:
            fw = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0])
        return up, fw / np.linalg.norm(fw)


def _corners(v):
    a = v["attr"]
    if v["kind"] == "box":
        s = _f(a["size"]) / 2
        return [np.array([sx, sy, sz]) * s for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    if v["kind"] == "cylinder":
        r, h = float(a["radius"]), float(a["length"]) / 2
        return [np.array([r * math.cos(t), r * math.sin(t), z]) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False) for z in (-h, h)]
    if v["kind"] == "sphere":
        r = float(a["radius"]); return [np.array(c) * r for c in np.vstack([np.eye(3), -np.eye(3)])]
    if v["kind"] == "mesh":
        m = _load_mesh(v)
        return list(m.bounding_box.vertices) if m is not None else []
    return []


_MESH_CACHE = {}
_BASE = [Path(".")]


def _load_mesh(v):
    import trimesh
    fn = v["attr"]["filename"].replace("package://", "")
    p = Path(fn) if Path(fn).is_absolute() else _BASE[0] / fn
    if not p.exists():
        cand = list(_BASE[0].glob(f"**/{Path(fn).name}"))
        p = cand[0] if cand else p
    key = (str(p), v["attr"].get("scale"))
    if key not in _MESH_CACHE:
        try:
            m = trimesh.load(p, force="mesh", process=False)
            if v["attr"].get("scale"):
                m.apply_scale(_f(v["attr"]["scale"]))
            _MESH_CACHE[key] = m
        except Exception as e:                                     # noqa: BLE001
            print(f"  ! mesh {p}: {e}"); _MESH_CACHE[key] = None
    return _MESH_CACHE[key]


# ---------------------------------------------------------------- Blender scene
def srgb_lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple([(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c] + [1.0])


def material(bpy, name, hexcol, rough=0.42, coat=0.12, spec=0.45):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb_lin(hexcol); b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.25
    b.inputs["Specular IOR Level"].default_value = spec
    return m


def _bm_obj(bpy, bm, name, M, mat, bevel):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    ob.matrix_world = __import__("mathutils").Matrix([[float(x) for x in r] for r in M]); ob.data.materials.append(mat)
    if bevel > 0:
        md = ob.modifiers.new("bevel", "BEVEL"); md.width = bevel; md.segments = 3; md.limit_method = "ANGLE"
        md.angle_limit = math.radians(35); md.harden_normals = False
    for p in me.polygons:
        p.use_smooth = False
    return ob


def add_geom(bpy, bmesh, v, M, mat, name):
    a = v["attr"]; bm = bmesh.new()
    if v["kind"] == "box":
        s = _f(a["size"]); bmesh.ops.create_cube(bm, size=1.0)
        for vert in bm.verts:
            vert.co = vert.co * __import__("mathutils").Vector(s)
        bev = min(0.0016, 0.18 * s.min())
    elif v["kind"] == "cylinder":
        r, h = float(a["radius"]), float(a["length"])
        bmesh.ops.create_cone(bm, cap_ends=True, segments=72, radius1=r, radius2=r, depth=h); bev = min(0.0016, 0.18 * min(r, h))
    elif v["kind"] == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=float(a["radius"])); bev = 0
    elif v["kind"] == "mesh":
        m = _load_mesh(v)
        if m is None:
            bm.free(); return None
        vs = [bm.verts.new(p) for p in m.vertices]
        for f in m.faces:
            try:
                bm.faces.new([vs[i] for i in f])
            except ValueError:
                pass
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bev = 0.0012 if len(m.faces) < 2000 else 0
    else:
        bm.free(); return None
    ob = _bm_obj(bpy, bm, name, M, mat, bev)
    if v["kind"] in ("cylinder", "sphere") or (v["kind"] == "mesh" and bev == 0):
        for p in ob.data.polygons:
            p.use_smooth = True
        if v["kind"] in ("cylinder", "mesh"):
            sm = ob.modifiers.new("smooth", "NODES") if False else None   # keep flat caps via bevel + autosmooth below
    return ob


def _autosmooth(bpy, ob, deg=40):
    """Smooth shading on curved faces, flat on hard edges (Blender 4.1+: 'Smooth by Angle')."""
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(deg))
    except Exception:                                              # noqa: BLE001
        pass


def build_scene(bpy, bmesh, hand: Hand, args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _BASE[0] = hand.path.parent
    q = hand.pose(args.pose, args.curl); W, JW = hand.fk(q)
    up, fw = hand.palm_frame(q); side = np.cross(up, fw)
    Rw = np.eye(4); Rw[:3, :3] = np.stack([side, fw, up])            # root frame -> world: up -> +Z, forward -> +Y
    if args.style == "porcelain":
        mats = {k: material(bpy, f"m_{k}", PORCELAIN_HEX, rough=0.5, coat=0.05) for k in KIND_HEX}
        palm = material(bpy, "m_palm", "#D9D7D2", rough=0.55, coat=0.0)
        axle = {k: material(bpy, f"ax_{k}", KIND_HEX[k], rough=0.35) for k in KIND_HEX}
    else:
        mats = {k: material(bpy, f"m_{k}", KIND_HEX[k]) for k in KIND_HEX}
        palm = material(bpy, "m_palm", PALM_HEX, rough=0.5, coat=0.05)
        axle = {k: material(bpy, "ax", AXLE_HEX, rough=0.35, coat=0.0) for k in KIND_HEX}
    objs = []
    for l, vis in hand.links.items():
        for i, v in enumerate(vis):
            if args.colour == "urdf" and v["rgba"] is not None:
                hx = "#%02X%02X%02X" % tuple(int(round(255 * c)) for c in v["rgba"][:3]); mat = material(bpy, "u" + hx, hx)
            else:
                mat = palm if l in hand.palm_links else mats[hand.link_kind.get(l)]
            ob = add_geom(bpy, bmesh, v, Rw @ W[l] @ v["T"], mat, f"{l}_{i}")
            if ob is not None:
                objs.append(ob)
    if args.axles:
        import mathutils
        for n in hand.moving():
            if hand.joints[n]["type"] == "prismatic":
                continue
            M = Rw @ JW[n]; a = M[:3, :3] @ (hand.joints[n]["axis"] / np.linalg.norm(hand.joints[n]["axis"]))
            Rz = np.array(mathutils.Vector((0, 0, 1)).rotation_difference(mathutils.Vector(a)).to_matrix())
            T = np.eye(4); T[:3, :3] = Rz; T[:3, 3] = M[:3, 3]
            ob = add_geom(bpy, bmesh, dict(kind="cylinder", attr=dict(radius=str(args.axle_r), length=str(args.axle_len)), T=np.eye(4)),
                          T, axle[hand.kind.get(n)], f"axle_{n}")
            objs.append(ob)
    for ob in objs:
        _autosmooth(bpy, ob)
    pts = np.array([ob.matrix_world @ __import__("mathutils").Vector(c) for ob in objs for c in ob.bound_box])
    return objs, pts


def setup_render(bpy, pts, args):
    import mathutils
    sc = bpy.context.scene; c = sc.cycles; sc.render.engine = "CYCLES"
    if not args.cpu:
        pr = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = t; pr.get_devices()
                if any(d.type == t for d in pr.devices):
                    break
            except Exception:                                      # noqa: BLE001
                continue
        for d in pr.devices:
            d.use = d.type != "CPU"
        c.device = "GPU"
    c.samples = args.samples; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.004; c.use_denoising = True
    c.max_bounces = 8; c.caustics_reflective = c.caustics_refractive = False
    sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = args.res
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"; sc.render.image_settings.compression = 40
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = args.exposure
    world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (1, 1, 1, 1); bg.inputs["Strength"].default_value = 0.35
    lo, hi = pts.min(0), pts.max(0); ctr = (lo + hi) / 2; size = float(np.linalg.norm(hi - lo))
    if args.shadow:                                                 # shadow catcher just under the hand
        bpy.ops.mesh.primitive_plane_add(size=size * 30, location=(ctr[0], ctr[1], lo[2] - 0.0005))
        bpy.context.active_object.is_shadow_catcher = True
    # camera: fixed elevation / azimuth in the palm frame, perspective, fitted to a circle or square
    el, az = math.radians(args.elev), math.radians(args.azim)
    f = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])   # target -> camera
    cam_d = bpy.data.cameras.new("cam"); cam_d.lens = args.lens; cam_d.sensor_width = 36
    cam = bpy.data.objects.new("cam", cam_d); sc.collection.objects.link(cam); sc.camera = cam
    rot = mathutils.Vector(-f).to_track_quat("-Z", "Y"); Rc = np.array(rot.to_matrix())
    t = math.tan(math.atan(18 / args.lens)) * (1 - args.margin); target = ctr.copy()
    for _ in range(4):
        rel = pts - target; u, v, w = rel @ Rc[:, 0], rel @ Rc[:, 1], rel @ f
        rad = np.sqrt(u ** 2 + v ** 2) if args.fit == "circle" else np.maximum(abs(u), abs(v))
        d = float(np.max(w + rad / t))
        pu, pv = u / (d - w), v / (d - w)                          # re-centre the projected extent
        if args.fit == "circle":
            cu, cv = _min_circle_centre(np.stack([pu, pv], 1))
        else:
            cu, cv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
        target = target + (cu * Rc[:, 0] + cv * Rc[:, 1]) * float(np.median(d - w))
    rel = pts - target; u, v, w = rel @ Rc[:, 0], rel @ Rc[:, 1], rel @ f
    rad = np.sqrt(u ** 2 + v ** 2) if args.fit == "circle" else np.maximum(abs(u), abs(v)); d = float(np.max(w + rad / t))
    cam.matrix_world = mathutils.Matrix.Translation(mathutils.Vector(target + f * d)) @ rot.to_matrix().to_4x4()
    cam_d.clip_start, cam_d.clip_end = d / 100, d * 10
    # lights, placed relative to the camera so every render is lit the same way
    def area(name, el_deg, az_off, dist, power, size_m, colour=(1, 1, 1)):
        e, a = math.radians(el_deg), az + math.radians(az_off)
        p = target + dist * np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])
        L = bpy.data.lights.new(name, "AREA"); L.shape = "DISK"; L.size = size_m; L.energy = power; L.color = colour
        o = bpy.data.objects.new(name, L); sc.collection.objects.link(o)
        o.matrix_world = mathutils.Matrix.Translation(mathutils.Vector(p)) @ mathutils.Vector(target - p).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    s = max(size, 0.05) / 0.25                                      # light rig scales with the hand
    area("key", 62, -55, 1.2 * s, 16 * s ** 2, 0.9 * s, (1.0, 0.98, 0.95))
    area("fill", 30, 70, 1.3 * s, 5 * s ** 2, 1.3 * s, (0.95, 0.97, 1.0))
    area("rim", 40, 175, 1.1 * s, 8 * s ** 2, 0.7 * s)
    area("top", 88, 0, 1.0 * s, 4 * s ** 2, 1.5 * s)


def _min_circle_centre(P):
    """Approximate centre of the smallest enclosing circle (a few rounds of Badoiu-Clarkson)."""
    c = P.mean(0)
    for k in range(1, 200):
        far = P[np.argmax(np.linalg.norm(P - c, axis=1))]; c = c + (far - c) / (k + 1)
    return c


def render_all(urdfs, args):
    import bpy, bmesh                                               # noqa: E401
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(urdfs):
        dst = out / f"{Path(u).stem}{args.suffix}.png"
        if dst.exists() and not args.overwrite:
            print(f"[{i + 1}/{len(urdfs)}] skip {dst.name}"); continue
        h = Hand(u); objs, pts = build_scene(bpy, bmesh, h, args); setup_render(bpy, pts, args)
        bpy.context.scene.render.filepath = str(dst)
        kinds = "".join({"flex": "F", "abd": "A", "roll": "R"}[h.kind[n]] for f in h.fingers for n in f["joints"])
        print(f"[{i + 1}/{len(urdfs)}] {h.name}: {len(h.fingers)} fingers, {len(h.kind)} joints ({kinds}) -> {dst}", flush=True)
        _quiet(lambda: bpy.ops.render.render(write_still=True))


def _quiet(fn):
    """Run fn with Blender's C-level stdout silenced."""
    sys.stdout.flush(); fd = os.dup(1); nul = os.open(os.devnull, os.O_WRONLY); os.dup2(nul, 1)
    try:
        fn()
    finally:
        os.dup2(fd, 1); os.close(fd); os.close(nul)


# ---------------------------------------------------------------- contact sheet
def contact_sheet(args):
    from PIL import Image, ImageDraw, ImageFont
    src = Path(args.out); caps = {}
    if args.captions:
        with open(args.captions) as f:
            for r in csv.DictReader(f):
                caps[r["name"]] = r["caption"]
    names = list(caps) if caps else sorted(p.stem for p in src.glob("*.png"))
    ims = [(n, src / f"{n}.png") for n in names if (src / f"{n}.png").exists()]
    cols = args.cols; rows = math.ceil(len(ims) / cols); cell = args.cell; cap_h = int(cell * 0.16) if caps else 0
    sheet = Image.new("RGB", (cols * cell, rows * (cell + cap_h)), "white"); dr = ImageDraw.Draw(sheet)
    font = None
    for fp in ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, max(12, cell // 16)); break
    for k, (n, p) in enumerate(ims):
        im = Image.open(p).convert("RGBA"); im.thumbnail((cell, cell), Image.LANCZOS)
        x, y = (k % cols) * cell, (k // cols) * (cell + cap_h)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2), im)
        if caps:
            for j, line in enumerate(caps[n].split("\\n")):
                dr.text((x + cell // 2, y + cell + j * (cap_h // 2) + 2), line, fill=(40, 40, 40), font=font, anchor="ma")
    sheet.save(args.sheet); print("->", args.sheet)


def gather(paths, list_csv=None, col="urdf"):
    out = []
    if list_csv:
        base = Path(list_csv).resolve().parent
        with open(list_csv) as f:
            for r in csv.DictReader(f):
                p = Path(r[col]); out.append(p if p.is_absolute() else (base / p if (base / p).exists() else base.parent / p))
    for p in map(Path, paths):
        out += sorted(p.glob("*.urdf")) + sorted(p.glob("*/*.urdf")) if p.is_dir() else [p]
    seen = set(); return [p.resolve() for p in out if not (str(p) in seen or seen.add(str(p)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*"); ap.add_argument("--out", required=True)
    ap.add_argument("--list"); ap.add_argument("--list-col", default="urdf")
    ap.add_argument("--res", type=int, default=2000); ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--pose", choices=["rest", "curl"], default="curl"); ap.add_argument("--curl", type=float, default=0.22)
    ap.add_argument("--style", choices=["kind", "porcelain"], default="kind")
    ap.add_argument("--colour", choices=["kind", "urdf"], default="kind")
    ap.add_argument("--elev", type=float, default=50); ap.add_argument("--azim", type=float, default=-35)
    ap.add_argument("--lens", type=float, default=70); ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--fit", choices=["circle", "square"], default="circle")
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--no-axles", dest="axles", action="store_false"); ap.add_argument("--axle-r", type=float, default=0.0058)
    ap.add_argument("--axle-len", type=float, default=0.0255)
    ap.add_argument("--no-shadow", dest="shadow", action="store_false"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--suffix", default=""); ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sheet"); ap.add_argument("--captions"); ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=420)
    args = ap.parse_args()
    if args.sheet:
        return contact_sheet(args)
    urdfs = gather(args.inputs, args.list, args.list_col)
    if not urdfs:
        sys.exit("no URDFs found")
    render_all(urdfs, args)


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        if "--sheet" not in sys.argv and VENV_PY.exists() and Path(sys.prefix).resolve() != VENV_PY.parent.parent.resolve():
            os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])
    main()
