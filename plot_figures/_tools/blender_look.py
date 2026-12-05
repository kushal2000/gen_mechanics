"""blender_look: one photoreal Blender (Cycles) look for every hand render and replay video in the paper, 4 Dec 2026.

Hi -- this module gives you a lit studio scene, robot hands loaded from URDF as PBR objects you can pose, a pen and
a goal marker. Every still and video frame then shares one look: HDRI + soft area light, AO-like contact shadows from
path tracing, bevelled parts, satin plastics and anodised metal, a real-looking table, optional depth of field, AgX
filmic tone mapping. Units are metres, Z up, the same as Isaac Sim, so Isaac world poses can be passed straight in.

Python: experiments/04dec_hand_renders/.venv_bpy/bin/python (bpy 4.2 LTS + numpy, trimesh, pycollada, pillow).
Import it with `sys.path.insert(0, "<repo>/plot_figures/_tools"); import blender_look as bl`.

Quick start (one video frame per Isaac step):
    import blender_look as bl
    bl.setup_scene(preset="fast", resolution=(1920, 1080), table="tslot", table_z=0.0)
    hand = bl.add_urdf("assets/urdf/.../wuji2_left_canoncmount.urdf", colours="vendor")
    pen = bl.add_pen(length=0.14, radius=0.0055)
    goal = bl.add_goal_marker(length=0.14, radius=0.0055, style="ghost")
    bl.orbit_camera(target=(0, 0, 0.12), distance=0.55, elev=22, azim=-35, lens=50, fstop=4.0)
    for t in range(T):
        hand.set_link_poses({link: M_4x4 for link, M_4x4 in isaac_link_poses[t].items()})   # world poses
        bl.set_pose(pen, bl.pose_matrix(pen_pos[t], pen_quat_wxyz[t]))
        bl.set_pose(goal, bl.pose_matrix(goal_pos[t], goal_quat_wxyz[t]))
        bl.render(f"frames/{t:05d}.png")
    # then: ffmpeg -framerate 30 -i frames/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 18 out.mp4

API
  setup_scene(preset="still"|"fast"|"preview", resolution=(W, H), hdri="studio_small_09"|<path>|None,
              hdri_strength=0.7, hdri_rotation=0.0, background="hdri_blur"|"colour"|"transparent", bg_colour="#1d1b19",
              table="tslot"|"matte"|"studio"|"shadow"|"none", table_z=0.0, table_size=(1.4, 0.9), key_light=True,
              key_power=1.0, exposure=0.0, look="AgX - Medium High Contrast", device="GPU", samples=None)
      Clears the file and builds the world, lights, table, camera and render settings. Presets:
        still   = 256 spp, adaptive, OIDN (GPU) denoise, 10 bounces        (paper stills; ~10-40 s at 2k)
        fast    = 24 spp, adaptive 0.03, OptiX denoise, 4 bounces, persistent data   (video; ~1-2 s per 1080p frame)
        preview = 6 spp, OptiX denoise, 2 bounces                               (layout checks)
      table: "tslot" = black anodised aluminium T-slot plate (the reference look), "matte" = warm grey bench top,
      "studio" = seamless curved paper sweep, "shadow" = invisible shadow catcher (use with background="transparent"),
      "none". The table top sits at z = table_z. background "hdri_blur" shows a softened HDRI behind the scene.
  add_urdf(urdf_path, colours="vendor"|"jointkind"|"paper"|"single", name=None, q=None, base_pose=None, axles=None,
           single_colour="#D9D6CF", palette=None) -> Robot
      colours="vendor": URDF <material> rgba first, then the mesh's own .mtl / .dae material colours, else a neutral
      grey. "jointkind": grammar look (flexion blue, abduction red, roll green links on an anodised palm, dark axles
      at the joints; links coloured by the joint that moves them, kinds by descriptors_v3.joint_kinds' rule).
      "paper" (added 4 Dec evening): the palette of the paper's new figures (Vatsal's Fig. 1 insets / Fig. 3),
      same kind rule, matte plastics: flexion links charcoal #3A3A46, abduction vermillion #D55E00, roll bluish
      green #009E73, fingertip links (every non-palm link with no moving joint below it: the grammar's tip caps, a
      vendor hand's distal link) gold #F6C636, palm light grey #9E9EA3, black axle caps. Edit PAPER_HEX to change.
      Poses the robot at joint positions q (dict joint -> rad, default 0) with the root at base_pose (4x4, default I).
  Robot.links            {link name: Blender Empty}; meshes are parented to these
  Robot.objects          {link name: [mesh objects]}
  Robot.set_link_poses({link: 4x4 world pose})   (links not given keep their pose; Isaac body names = URDF link names)
  Robot.set_q(q, base_pose=None)                  pose by joint angles with the module's own FK
  Robot.kinematics       the parsed URDF (class Hand: joints, fingers, joint kinds, fk(q) -> (link poses, joint frames))
  set_link_poses(poses, robot=None)               same as Robot.set_link_poses, on the last robot added by default
  add_pen(length=0.14, radius=0.0055, colour="#EFEBE3", cap_colour="#2B2B2E", pose=None) -> Blender object
      a capsule pen body (the axis is local +X, centred at the origin, like Isaac's capsule) with a dark cap band.
  add_goal_marker(length=0.14, radius=0.0055, style="ghost"|"axes", colour="#4FB37A", pose=None) -> object
      "ghost" = a translucent glassy copy of the pen; "axes" = a small RGB triad.
  set_pose(obj, M)                                 4x4 world pose for any object
  pose_matrix(pos, quat_wxyz) -> 4x4               (Isaac's quaternion order is w, x, y, z)
  orbit_camera(target, distance, elev, azim, lens=50, fstop=None, focus=None)   azim 0 = camera on -Y looking +Y
  look_at(eye, target, lens=50, fstop=None, focus=None)
  frame_points(points, elev, azim, lens=70, margin=0.06, fit="circle"|"square", fstop=None)  auto-frame a cloud
  render(path)                                     writes PNG (RGBA when the background is transparent)
  colour_hex(...)/KIND_HEX/...                     palettes, editable before add_urdf

Notes
  * GPU: OptiX on the local RTX 6000 Ada if present (falls back to CUDA, then CPU). A 1080p fast frame of a hand +
    table uses well under 1 GB of GPU memory.
  * HDRIs are CC0 from Poly Haven (polyhaven.com, licence CC0 1.0), in experiments/04dec_hand_renders/assets/hdri/.
  * Do not import this in the Isaac process; run Blender in its own process on saved poses.
"""
from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
ASSETS = R / "experiments/04dec_hand_renders/assets"
HDRI_DIR = ASSETS / "hdri"

# ------------------------------------------------------------------------------------------------ palettes (sRGB hex)
# Joint kinds, muted for PBR: steel blue flexion, terracotta abduction, sage roll (the repo's blue / red / green).
KIND_HEX = {"flex": "#2E63B8", "abd": "#C8402F", "roll": "#3E9461", None: "#A9A9AE"}
PALM_HEX = "#9C9EA3"          # bead-blasted anodised aluminium
AXLE_HEX = "#1F2124"          # black anodised
# colours="paper": the paper figures' grammar palette (Okabe-Ito vermillion / bluish green + charcoal, gold tips)
PAPER_HEX = {"flex": "#3A3A46", "abd": "#D55E00", "roll": "#009E73", "tip": "#F6C636", "palm": "#9E9EA3",
             None: "#3A3A46"}
VENDOR_FALLBACK_HEX = "#B8B8BC"
_LAST_ROBOT = [None]


# ------------------------------------------------------------------------------------------------ small maths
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


def pose_matrix(pos, quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz); n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = pos; return T


def srgb_lin(h, a=1.0):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple([(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c] + [a])


def colour_hex(rgb):
    return "#%02X%02X%02X" % tuple(int(round(255 * min(max(float(c), 0), 1))) for c in rgb[:3])


# ------------------------------------------------------------------------------------------------ URDF + FK (numpy)
class Hand:
    """Parsed URDF: links (visuals), joints, root, palm group, fingers (moving chains off the palm), joint kinds."""

    def __init__(self, urdf):
        self.path = Path(urdf).resolve(); root = ET.parse(self.path).getroot(); self.name = self.path.stem
        self.materials = {}
        for m in root.findall("material"):                     # top-level named materials
            c = m.find("color")
            if c is not None:
                self.materials[m.get("name")] = _f(c.get("rgba"), 4)
        self.links, self.joints = {}, {}
        for L in root.findall("link"):
            vis = []
            for v in L.findall("visual"):
                o = v.find("origin"); g = v.find("geometry")
                if g is None or len(g) == 0:
                    continue
                g = g[0]; mat = v.find("material"); rgba = None
                if mat is not None:
                    col = mat.find("color")
                    rgba = _f(col.get("rgba"), 4) if col is not None else self.materials.get(mat.get("name"))
                vis.append(dict(T=tf(_f(o.get("xyz") if o is not None else None), _f(o.get("rpy") if o is not None else None)),
                                kind=g.tag, attr=dict(g.attrib), rgba=rgba))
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

    def fk(self, q=None, base=None):
        """(world pose per link, world frame per joint before its motion) at joint positions q."""
        q = q or {}; W = {self.root: np.eye(4) if base is None else np.asarray(base)}; JW = {}; stack = [self.root]
        while stack:
            p = stack.pop()
            for n in self.children.get(p, []):
                j = self.joints[n]; Tj = W[p] @ j["T"]; JW[n] = Tj
                if j["type"] in ("revolute", "continuous"):
                    M = axis_angle(j["axis"], q.get(n, 0.0))
                elif j["type"] == "prismatic":
                    M = np.eye(4); M[:3, 3] = j["axis"] * q.get(n, 0.0)
                else:
                    M = np.eye(4)
                W[j["child"]] = Tj @ M; stack.append(j["child"])
        return W, JW

    def subtree(self, link):
        out, stack = [], [link]
        while stack:
            l = stack.pop(); out.append(l); stack += [self.joints[n]["child"] for n in self.children.get(l, [])]
        return out

    def _fingers(self):
        grp, stack = {self.root}, [self.root]
        while stack:
            l = stack.pop()
            for n in self.children.get(l, []):
                if self.joints[n]["type"] == "fixed":
                    grp.add(self.joints[n]["child"]); stack.append(self.joints[n]["child"])
        self.palm_links = grp; self.fingers = []
        for l in grp:
            for n in self.children.get(l, []):
                if self.joints[n]["type"] == "fixed":
                    continue
                chain, cur = [], n
                while cur is not None:
                    if self.joints[cur]["type"] != "fixed":
                        chain.append(cur)
                    nxt = self.children.get(self.joints[cur]["child"], [])
                    cur = max(nxt, key=lambda m: len(self.subtree(self.joints[m]["child"]))) if nxt else None
                self.fingers.append(dict(joints=chain, links=self.subtree(self.joints[n]["child"])))

    def vis_points(self, W, links):
        pts = []
        for l in links:
            for v in self.links[l]:
                M = W[l] @ v["T"]
                for c in _corners(v, self.path.parent):
                    pts.append(M[:3, :3] @ c + M[:3, 3])
        return np.array(pts) if pts else np.zeros((0, 3))

    def _kinds(self):
        """descriptors_v3.joint_kinds' rule: roll if the axis lies along the finger (|cos| > 0.7 to base -> tip),
        flexion if parallel to the finger's last joint axis, abduction otherwise. Links take their joint's kind."""
        W, JW = self.fk(); self.kind = {}
        for f in self.fingers:
            base = JW[f["joints"][0]][:3, 3]; P = self.vis_points(W, f["links"])
            tip = P[np.argmax(np.linalg.norm(P - base, axis=1))] if len(P) else base + 1e-3
            d = (tip - base) / max(np.linalg.norm(tip - base), 1e-9); f["base"], f["tip"] = base, tip
            A = [JW[n][:3, :3] @ (self.joints[n]["axis"] / np.linalg.norm(self.joints[n]["axis"])) for n in f["joints"]]
            for n, a in zip(f["joints"], A):
                self.kind[n] = "roll" if abs(a @ d) > 0.7 else "flex" if abs(a @ A[-1]) > 0.7 else "abd"
        self.link_kind = {}
        order = [self.root]; i = 0
        while i < len(order):                                     # breadth-first so fixed children inherit
            p = order[i]; i += 1
            for n in self.children.get(p, []):
                c = self.joints[n]["child"]; order.append(c)
                if n in self.kind:
                    self.link_kind[c] = self.kind[n]
                elif p in self.link_kind and c not in self.palm_links:
                    self.link_kind[c] = self.link_kind[p]

    def pose(self, mode="rest", curl=0.25):
        """rest: every joint at 0 (clipped into range). curl: flexion joints at `curl` of their positive range."""
        q = {}
        for n in self.moving():
            lo, hi = self.joints[n]["lim"]; v = min(max(0.0, lo), hi)
            if mode == "curl" and self.kind.get(n) == "flex":
                v = curl * hi if hi > 0 else curl * lo
            q[n] = v
        return q

    def palm_frame(self):
        """(up, forward) unit vectors in the root frame: up = the palm normal on the side the fingers curl toward,
        forward = mean palm -> fingertip direction in the palm plane."""
        W0, J0 = self.fk()
        P = self.vis_points(W0, self.palm_links)
        bases = np.array([f["base"] for f in self.fingers]) if self.fingers else np.zeros((1, 3))
        C0 = P if len(P) >= 4 else bases
        n = np.linalg.svd(C0 - C0.mean(0), full_matrices=False)[2][-1]
        W1, _ = self.fk(self.pose("curl", 0.5)); s = 0.0
        for f in self.fingers:
            last = self.joints[f["joints"][-1]]["child"]; T = W1[last] @ np.linalg.inv(W0[last])
            s += ((T[:3, :3] @ f["tip"] + T[:3, 3]) - f["tip"]) @ n
        up = n * (1.0 if s >= 0 else -1.0)
        tips = np.array([f["tip"] for f in self.fingers]) if self.fingers else C0
        fw = (tips - C0.mean(0)).mean(0); fw = fw - (fw @ up) * up
        if np.linalg.norm(fw) < 1e-6:
            fw = np.cross(up, [1, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1, 0])
        return up, fw / np.linalg.norm(fw)


def _corners(v, base):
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
        parts = load_mesh_parts(v, base)
        if parts:
            V = np.vstack([p[0] for p in parts]); return list(np.array([V.min(0), V.max(0)]))
    return []


_MESH = {}


def resolve_mesh(fn, base):
    fn = fn.replace("package://", "").replace("file://", "")
    p = Path(fn) if Path(fn).is_absolute() else (Path(base) / fn)
    if p.exists():
        return p.resolve()
    for q in [Path(base).parent / fn, R / fn]:
        if q.exists():
            return q.resolve()
    hits = list(Path(base).glob(f"**/{Path(fn).name}"))
    return hits[0] if hits else p


def load_mesh_parts(v, base):
    """[(vertices, faces, rgba or None)] per material of a URDF mesh (scale applied). .obj reads its .mtl, .dae its
    effects (pycollada), .stl has no colour."""
    import trimesh
    p = resolve_mesh(v["attr"]["filename"], base); key = (str(p), v["attr"].get("scale"))
    if key in _MESH:
        return _MESH[key]
    parts = []
    try:
        obj = trimesh.load(p, process=False, maintain_order=True) if p.suffix.lower() != ".stl" else trimesh.load(p, force="mesh", process=False)
        geoms = []
        if isinstance(obj, trimesh.Scene):
            for node in obj.graph.nodes_geometry:
                T, gname = obj.graph[node]; g = obj.geometry[gname].copy(); g.apply_transform(T); geoms.append(g)
        else:
            geoms = [obj]
        for g in geoms:
            if not hasattr(g, "faces") or len(g.faces) == 0:
                continue
            parts.append((np.asarray(g.vertices, float), np.asarray(g.faces, np.int64), _trimesh_rgba(g)))
        if v["attr"].get("scale"):
            s = _f(v["attr"]["scale"]); parts = [(V * s, F, c) for V, F, c in parts]
    except Exception as e:                                         # noqa: BLE001
        print(f"  ! mesh {p}: {e}")
    _MESH[key] = parts
    return parts


def _trimesh_rgba(g):
    try:
        vis = g.visual
        if vis.kind == "texture" and hasattr(vis, "material"):
            m = vis.material
            c = getattr(m, "main_color", None)
            if c is None:
                c = getattr(m, "diffuse", None)
            if c is not None:
                c = np.asarray(c, float); return c / 255.0 if c.max() > 1.0 else c
        if vis.kind == "face":
            fc = np.asarray(vis.face_colors); vals, cnt = np.unique(fc, axis=0, return_counts=True)
            c = vals[np.argmax(cnt)] / 255.0
            return None if np.allclose(c[:3], 102 / 255, atol=0.01) else c   # trimesh's default grey = no colour
        if vis.kind == "vertex":
            return np.asarray(vis.vertex_colors).mean(0) / 255.0
    except Exception:                                              # noqa: BLE001
        pass
    return None


# ------------------------------------------------------------------------------------------------ Blender helpers
def _bpy():
    import bpy
    return bpy


def _M(M):
    import mathutils
    return mathutils.Matrix([[float(x) for x in r] for r in np.asarray(M)])


def _node(nt, kind, loc=(0, 0), **inputs):
    n = nt.nodes.new(kind); n.location = loc
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


_MATS = {}


def pbr(name, hexcol, kind="plastic", rough=None, alpha=1.0):
    """Physically based material. kind: plastic (satin injection-moulded, micro-noise roughness), metal (anodised /
    bead-blasted aluminium), rubber, paper, glass (ghost)."""
    bpy = _bpy(); key = (name, hexcol, kind, rough, alpha)
    if key in _MATS and _MATS[key].name in bpy.data.materials:
        return _MATS[key]
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb_lin(hexcol)
    base_r = {"plastic": 0.42, "metal": 0.36, "rubber": 0.75, "paper": 0.9, "glass": 0.08}[kind] if rough is None else rough
    b.inputs["Roughness"].default_value = base_r
    if kind == "plastic":
        b.inputs["Specular IOR Level"].default_value = 0.5; b.inputs["Coat Weight"].default_value = 0.08
        b.inputs["Coat Roughness"].default_value = 0.3
        b.inputs["Subsurface Weight"].default_value = 0.04; b.inputs["Subsurface Radius"].default_value = (0.002, 0.002, 0.002)
    elif kind == "metal":
        b.inputs["Metallic"].default_value = 1.0; b.inputs["Anisotropic"].default_value = 0.2
    elif kind == "glass":
        b.inputs["Transmission Weight"].default_value = 1.0; b.inputs["IOR"].default_value = 1.45
        b.inputs["Alpha"].default_value = alpha
    if kind in ("plastic", "metal", "rubber"):                     # micro surface variation: roughness + faint bump
        tc = _node(nt, "ShaderNodeTexCoord", (-900, 0))
        nz = _node(nt, "ShaderNodeTexNoise", (-700, 0), Scale=900.0 if kind != "metal" else 450.0, Detail=6.0)
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        mr = _node(nt, "ShaderNodeMapRange", (-500, 100))
        mr.inputs["To Min"].default_value = base_r * 0.85; mr.inputs["To Max"].default_value = base_r * 1.15
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"]); nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
        bump = _node(nt, "ShaderNodeBump", (-300, -200), Strength=0.04 if kind != "metal" else 0.06, Distance=0.0002)
        nt.links.new(nz.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    if alpha < 1.0 and kind != "glass":
        b.inputs["Alpha"].default_value = alpha
    _MATS[key] = m
    return m


def _mesh_obj(name, V, F, mat, parent=None, local=None, bevel=0.0, smooth_deg=32):
    bpy = _bpy(); me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in np.asarray(V, float)], [], [tuple(int(i) for i in f) for f in F])
    me.validate(clean_customdata=False); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); me.materials.append(mat)
    _smooth(me, smooth_deg)
    if bevel > 0:
        md = ob.modifiers.new("bevel", "BEVEL"); md.width = bevel; md.segments = 3; md.limit_method = "ANGLE"
        md.angle_limit = math.radians(30); md.harden_normals = True
    if parent is not None:
        ob.parent = parent
    if local is not None:
        ob.matrix_basis = _M(local)
    return ob


def _smooth(me, deg):
    """Smooth shading with sharp edges above `deg` (Blender 4.1+ auto-smooth replacement)."""
    try:
        me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(deg))
    except Exception:                                              # noqa: BLE001
        for p in me.polygons:
            p.use_smooth = False


def _prim(kind, a):
    """(V, F, bevel) of a URDF primitive, built with bmesh."""
    import bmesh
    import mathutils
    bm = bmesh.new()
    if kind == "box":
        s = _f(a["size"]); bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = mathutils.Vector([v.co[i] * s[i] for i in range(3)])
        bev = min(0.0018, 0.16 * s.min())
    elif kind == "cylinder":
        r, h = float(a["radius"]), float(a["length"])
        bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=r, radius2=r, depth=h); bev = min(0.0018, 0.16 * min(r, h))
    elif kind == "sphere":
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=float(a["radius"])); bev = 0.0
    elif kind == "capsule":
        r, h = float(a["radius"]), float(a["length"])
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r)
        for v in bm.verts:
            v.co.z += h / 2 if v.co.z > 1e-9 else (-h / 2 if v.co.z < -1e-9 else 0)
        bev = 0.0
    else:
        bm.free(); return None
    V = np.array([v.co[:] for v in bm.verts]); F = [[v.index for v in f.verts] for f in bm.faces]; bm.free()
    return V, F, bev


class Robot:
    def __init__(self, kin, links, objects):
        self.kinematics, self.links, self.objects = kin, links, objects

    def set_link_poses(self, poses):
        for l, M in poses.items():
            e = self.links.get(l)
            if e is not None:
                e.matrix_world = _M(M)

    def set_q(self, q, base_pose=None):
        W, _ = self.kinematics.fk(q, base_pose); self.set_link_poses(W)


def add_urdf(urdf_path, colours="vendor", name=None, q=None, base_pose=None, axles=None, single_colour="#D9D6CF",
             palette=None, axle_radius=0.0056, axle_length=0.0255):
    """Load a URDF as posable PBR objects (see the module docstring)."""
    bpy = _bpy(); kin = Hand(urdf_path); pre = (name or kin.name) + ":"
    pal = dict(KIND_HEX, **(palette or {}))
    axles = (colours in ("jointkind", "paper")) if axles is None else axles
    palm_m = pbr("palm", PALM_HEX, "metal", rough=0.42)
    kind_m = {k: pbr(f"kind_{k}", h, "plastic") for k, h in pal.items()}
    if colours == "paper":                                  # matte plastics; tip links override their joint kind
        pp = dict(PAPER_HEX, **(palette or {}))
        palm_m = pbr("paper_palm", pp["palm"], "plastic", rough=0.6)
        kind_m = {k: pbr(f"paper_{k}", pp[k], "plastic", rough=0.55) for k in ("flex", "abd", "roll", None)}
        kind_m["tip"] = pbr("paper_tip", pp["tip"], "plastic", rough=0.5)
        mov = set(kin.moving())
        tips = {l for l in kin.links if l not in kin.palm_links
                and not any(n in mov for t in kin.subtree(l) for n in kin.children.get(t, []))}
        kin.link_kind_paper = {l: ("tip" if l in tips else kin.link_kind.get(l)) for l in kin.links}
    axle_m = pbr("axle", AXLE_HEX, "metal", rough=0.3)
    links, objects = {}, {}
    for l, vis in kin.links.items():
        e = bpy.data.objects.new(pre + l, None); e.empty_display_size = 0.01
        bpy.context.scene.collection.objects.link(e); links[l] = e; objects[l] = []
        for i, v in enumerate(vis):
            if v["kind"] == "mesh":
                parts = load_mesh_parts(v, kin.path.parent)
                S = np.eye(4)
                for k, (V, F, rgba) in enumerate(parts):
                    mat = _choose_mat(colours, l, kin, v["rgba"], rgba, palm_m, kind_m, single_colour)
                    objects[l].append(_mesh_obj(f"{pre}{l}_{i}_{k}", V, F, mat, e, v["T"] @ S,
                                                bevel=0.0, smooth_deg=35))
            else:
                g = _prim(v["kind"], v["attr"])
                if g is None:
                    continue
                mat = _choose_mat(colours, l, kin, v["rgba"], None, palm_m, kind_m, single_colour)
                objects[l].append(_mesh_obj(f"{pre}{l}_{i}", g[0], g[1], mat, e, v["T"], bevel=g[2]))
    if axles:
        import mathutils
        V, F, bev = _prim("cylinder", dict(radius=str(axle_radius), length=str(axle_length)))
        for n in kin.moving():
            if kin.joints[n]["type"] == "prismatic":
                continue
            a = kin.joints[n]["axis"] / np.linalg.norm(kin.joints[n]["axis"])
            Rz = np.array(mathutils.Vector((0, 0, 1)).rotation_difference(mathutils.Vector(a)).to_matrix())
            T = np.eye(4); T[:3, :3] = Rz                       # the joint frame is the child link frame
            c = kin.joints[n]["child"]
            objects[c].append(_mesh_obj(f"{pre}axle_{n}", V, F, axle_m, links[c], T, bevel=bev))
    rob = Robot(kin, links, objects); rob.set_q(q or {}, base_pose); _LAST_ROBOT[0] = rob
    return rob


def _choose_mat(colours, link, kin, urdf_rgba, mesh_rgba, palm_m, kind_m, single):
    if colours == "jointkind":
        return palm_m if link in kin.palm_links else kind_m[kin.link_kind.get(link)]
    if colours == "paper":
        return palm_m if link in kin.palm_links else kind_m[kin.link_kind_paper.get(link)]
    if colours == "single":
        return pbr("single", single, "plastic")
    rgba = urdf_rgba if urdf_rgba is not None else mesh_rgba
    if rgba is None:
        return pbr("vendor_fallback", VENDOR_FALLBACK_HEX, "plastic")
    h = colour_hex(rgba)
    lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    kind = "rubber" if lum < 0.08 else "plastic"                   # near-black vendor parts read as matte rubber/nylon
    return pbr(f"vendor_{h}", h, kind, rough=0.55 if kind == "rubber" else None, alpha=float(rgba[3]) if len(rgba) > 3 else 1.0)


def set_link_poses(poses, robot=None):
    (robot or _LAST_ROBOT[0]).set_link_poses(poses)


def set_pose(obj, M):
    obj.matrix_world = _M(M)


# ------------------------------------------------------------------------------------------------ props
def add_pen(length=0.14, radius=0.0055, colour="#EFEBE3", cap_colour="#2B2B2E", pose=None, name="pen"):
    """Capsule pen along local +X (Isaac capsule convention: `length` = cylinder part, hemispherical ends), ivory
    body with a dark cap band near one end. Returns the root object (an Empty)."""
    bpy = _bpy(); e = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(e)
    Ry = np.eye(4); Ry[:3, :3] = rpy_mat((0, math.pi / 2, 0))   # local Z -> X
    V, F, _ = _prim("capsule", dict(radius=str(radius), length=str(length)))
    _mesh_obj(name + "_body", V, F, pbr("pen_body", colour, "plastic", rough=0.3), e, Ry)
    V, F, b = _prim("cylinder", dict(radius=str(radius * 1.06), length=str(length * 0.16)))
    T = Ry.copy(); T[0, 3] = length * 0.33
    _mesh_obj(name + "_band", V, F, pbr("pen_band", cap_colour, "metal", rough=0.25), e, T, bevel=min(b, radius * 0.2))
    if pose is not None:
        set_pose(e, pose)
    return e


def add_goal_marker(length=0.14, radius=0.0055, style="ghost", colour="#4FB37A", pose=None, name="goal"):
    """style "ghost": a translucent glassy green pen; "axes": an RGB triad of thin rods `length` / 2 long."""
    bpy = _bpy(); e = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(e)
    if style == "ghost":
        Ry = np.eye(4); Ry[:3, :3] = rpy_mat((0, math.pi / 2, 0))
        V, F, _ = _prim("capsule", dict(radius=str(radius), length=str(length)))
        ob = _mesh_obj(name + "_ghost", V, F, pbr("goal_ghost", colour, "plastic", rough=0.25, alpha=0.35), e, Ry)
        ob.visible_shadow = False
    else:
        for k, (hx, rpy) in enumerate([("#D2463A", (0, math.pi / 2, 0)), ("#43A35B", (-math.pi / 2, 0, 0)), ("#3B6FD1", (0, 0, 0))]):
            V, F, b = _prim("cylinder", dict(radius=str(radius * 0.35), length=str(length / 2)))
            T = np.eye(4); T[:3, :3] = rpy_mat(rpy); T[:3, 3] = T[:3, :3] @ np.array([0, 0, length / 4])
            ob = _mesh_obj(f"{name}_ax{k}", V, F, pbr(f"axis{k}", hx, "plastic"), e, T); ob.visible_shadow = False
    if pose is not None:
        set_pose(e, pose)
    return e


# ------------------------------------------------------------------------------------------------ scene
PRESETS = {
    "still": dict(samples=256, adaptive=0.005, denoiser="OPENIMAGEDENOISE", bounces=10, persistent=False),
    "fast": dict(samples=24, adaptive=0.03, denoiser="OPTIX", bounces=4, persistent=True),
    "preview": dict(samples=6, adaptive=0.08, denoiser="OPTIX", bounces=2, persistent=True),
}


def find_hdri(name):
    if name is None:
        return None
    p = Path(name)
    if p.exists():
        return p
    hits = sorted(HDRI_DIR.glob(f"{name}*.hdr")) + sorted(HDRI_DIR.glob(f"{name}*.exr"))
    if not hits:
        raise FileNotFoundError(f"HDRI {name} not in {HDRI_DIR}")
    return hits[0]


def setup_scene(preset="still", resolution=(1920, 1080), hdri="studio_small_09", hdri_strength=0.7,
                hdri_rotation=0.0, background="hdri_blur", bg_colour="#1D1B19", table="tslot", table_z=0.0,
                table_size=(1.4, 0.9), key_light=True, key_power=1.0, key_azim=-50.0, key_elev=55.0,
                light_scale=1.0, light_target=(0, 0, 0), exposure=0.0, look="AgX - Medium High Contrast",
                device="GPU", samples=None, world_diffuse=True, world_shadow=True, top_power=0.0, rim_power=1.0):
    """Reset Blender and build world, lights, table, camera and render settings (see the module docstring)."""
    bpy = _bpy(); bpy.ops.wm.read_factory_settings(use_empty=True); _MATS.clear()
    sc = bpy.context.scene; c = sc.cycles; P = PRESETS[preset]; sc.render.engine = "CYCLES"
    if device == "GPU":
        pr = bpy.context.preferences.addons["cycles"].preferences; ok = False
        for t in ("OPTIX", "CUDA"):
            try:
                pr.compute_device_type = t; pr.get_devices()
                if any(d.type == t for d in pr.devices):
                    ok = True; break
            except Exception:                                      # noqa: BLE001
                continue
        for d in pr.devices:
            d.use = d.type != "CPU"
        c.device = "GPU" if ok else "CPU"
        if not ok and P["denoiser"] == "OPTIX":
            P = dict(P, denoiser="OPENIMAGEDENOISE")
    c.samples = samples or P["samples"]; c.use_adaptive_sampling = True; c.adaptive_threshold = P["adaptive"]
    c.use_denoising = True; c.denoiser = P["denoiser"]; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    try:
        c.denoising_use_gpu = True
    except Exception:                                              # noqa: BLE001
        pass
    b = P["bounces"]; c.max_bounces = b; c.diffuse_bounces = min(b, 4); c.glossy_bounces = min(b, 4)
    c.transmission_bounces = max(b, 4); c.transparent_max_bounces = 8
    c.caustics_reflective = c.caustics_refractive = False; c.blur_glossy = 1.0; c.use_light_tree = True
    sc.render.use_persistent_data = P["persistent"]
    sc.render.resolution_x, sc.render.resolution_y = resolution; sc.render.resolution_percentage = 100
    sc.render.film_transparent = background == "transparent"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA" if background == "transparent" else "RGB"
    sc.render.image_settings.color_depth = "8"; sc.render.image_settings.compression = 30
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = look; sc.view_settings.exposure = exposure
    # world: HDRI for light; what the camera sees is a blurred HDRI or a flat colour
    w = bpy.data.worlds.new("world"); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputWorld", (600, 0)); lp = _node(nt, "ShaderNodeLightPath", (0, 300))
    if hdri:
        tc = _node(nt, "ShaderNodeTexCoord", (-800, 0)); mp = _node(nt, "ShaderNodeMapping", (-600, 0))
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(hdri_rotation))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        env = nt.nodes.new("ShaderNodeTexEnvironment"); env.location = (-400, 0)
        env.image = bpy.data.images.load(str(find_hdri(hdri)), check_existing=True); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        light = _node(nt, "ShaderNodeBackground", (0, 0), Strength=hdri_strength); nt.links.new(env.outputs["Color"], light.inputs["Color"])
    else:
        light = _node(nt, "ShaderNodeBackground", (0, 0), Color=(1, 1, 1, 1), Strength=hdri_strength)
    if background == "hdri_blur" and hdri:
        seen = _node(nt, "ShaderNodeBackground", (0, -200), Strength=hdri_strength * 0.6)
        blur = nt.nodes.new("ShaderNodeTexEnvironment"); blur.location = (-400, -250); blur.image = env.image
        blur.interpolation = "Smart"; nt.links.new(mp.outputs["Vector"], blur.inputs["Vector"])
        # a cheap blur: sample the HDRI through a heavily blurred colour ramp of its own luminance + tint
        mix_bg = _node(nt, "ShaderNodeMix", (-150, -250)); mix_bg.data_type = "RGBA"
        mix_bg.inputs["Factor"].default_value = 0.65; mix_bg.inputs[7].default_value = srgb_lin(bg_colour)
        nt.links.new(blur.outputs["Color"], mix_bg.inputs[6]); nt.links.new(mix_bg.outputs[2], seen.inputs["Color"])
    else:
        seen = _node(nt, "ShaderNodeBackground", (0, -200), Color=srgb_lin(bg_colour), Strength=1.0)
    mix = nt.nodes.new("ShaderNodeMixShader"); mix.location = (300, 0)
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"]); nt.links.new(light.outputs["Background"], mix.inputs[1])
    nt.links.new(seen.outputs["Background"], mix.inputs[2]); nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    # key light: big soft warm disk, plus a cool rim
    ls = light_scale; tgt = np.asarray(light_target, float)
    if key_light:
        _area("key", tgt, key_elev, key_azim, 1.6 * ls, 60 * key_power * ls ** 2, 1.1 * ls, (1.0, 0.95, 0.88))
        if rim_power > 0:
            _area("rim", tgt, 35, key_azim + 160, 1.4 * ls, 25 * rim_power * key_power * ls ** 2, 0.8 * ls, (0.88, 0.93, 1.0))
    if top_power > 0:                                              # big overhead softbox: compact drop shadow
        _area("top", tgt, 89, 0, 1.2 * ls, 40 * top_power * ls ** 2, 1.6 * ls, (1.0, 0.99, 0.97))
    w.cycles_visibility.diffuse = world_diffuse; w.cycles_visibility.shadow = world_shadow
    _table(table, table_z, table_size)
    cam_d = bpy.data.cameras.new("camera"); cam = bpy.data.objects.new("camera", cam_d)
    sc.collection.objects.link(cam); sc.camera = cam; cam_d.sensor_width = 36
    orbit_camera((0, 0, table_z + 0.1), 0.6, 25, -35)
    return sc


def _area(name, tgt, elev, azim, dist, power, size, colour):
    import mathutils
    bpy = _bpy(); e, a = math.radians(elev), math.radians(azim)
    p = tgt + dist * np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])
    L = bpy.data.lights.new(name, "AREA"); L.shape = "DISK"; L.size = size; L.energy = power; L.color = colour
    o = bpy.data.objects.new(name, L); bpy.context.scene.collection.objects.link(o)
    o.matrix_world = mathutils.Matrix.Translation(mathutils.Vector(p)) @ mathutils.Vector(tgt - p).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    return o


def _table(kind, z, size):
    bpy = _bpy(); sx, sy = size
    if kind in (None, "none"):
        return
    if kind == "shadow":
        V = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]], float) * max(sx, sy); V[:, 2] = z
        ob = _mesh_obj("shadow_catcher", V, [[0, 1, 2, 3]], pbr("catcher", "#FFFFFF", "paper"))
        ob.is_shadow_catcher = True; return
    if kind == "matte":
        V, F, _ = _prim("box", dict(size=f"{sx} {sy} 0.04"))
        V[:, 2] += z - 0.02
        _mesh_obj("table", V, F, pbr("bench", "#8C857C", "rubber", rough=0.7), bevel=0.003); return
    if kind == "studio":                                           # seamless sweep: floor curving up into a wall
        n = 48; ys, zs = [], []
        for k in range(n + 1):
            t = k / n; ang = t * math.pi / 2; r = 0.35
            ys.append(sy * 0.5 + r * math.sin(ang)); zs.append(z + r * (1 - math.cos(ang)))
        prof = [(-sy * 1.5, z)] + list(zip(ys, zs)) + [(sy * 0.5 + 0.35, z + 2.0)]
        V = [(x, y, zz) for (y, zz) in prof for x in (-sx * 2, sx * 2)]
        F = [[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2] for i in range(len(prof) - 1)]
        _mesh_obj("sweep", V, F, pbr("paper", "#E9E6E1", "paper"), smooth_deg=89); return
    if kind == "tslot":                                            # black anodised T-slot plate, slots along X
        pitch, slot, depth = 0.05, 0.0085, 0.012; ny = int(sy / pitch)
        m = pbr("tslot", "#1E1F22", "metal", rough=0.38); floor = pbr("tslot_floor", "#0E0E10", "metal", rough=0.6)
        for k in range(ny):
            y0 = -sy / 2 + k * pitch + slot / 2
            V, F, _ = _prim("box", dict(size=f"{sx} {pitch - slot} {depth}"))
            V[:, 1] += y0 + (pitch - slot) / 2; V[:, 2] += z - depth / 2
            _mesh_obj(f"tslot_{k}", V, F, m, bevel=0.0012)
        V, F, _ = _prim("box", dict(size=f"{sx} {sy} 0.02")); V[:, 2] += z - depth - 0.01
        _mesh_obj("tslot_base", V, F, floor)
        return
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ camera
def look_at(eye, target, lens=50, fstop=None, focus=None):
    import mathutils
    bpy = _bpy(); cam = bpy.context.scene.camera; eye, target = np.asarray(eye, float), np.asarray(target, float)
    q = mathutils.Vector(target - eye).to_track_quat("-Z", "Y")
    cam.matrix_world = mathutils.Matrix.Translation(mathutils.Vector(eye)) @ q.to_matrix().to_4x4()
    d = float(np.linalg.norm(target - eye)); cam.data.lens = lens; cam.data.clip_start = d / 200; cam.data.clip_end = d * 50
    cam.data.dof.use_dof = fstop is not None
    if fstop is not None:
        cam.data.dof.aperture_fstop = fstop; cam.data.dof.focus_distance = focus or d
    return cam


def cam_dir(elev, azim):
    e, a = math.radians(elev), math.radians(azim)
    return np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])


def orbit_camera(target, distance, elev, azim, lens=50, fstop=None, focus=None):
    target = np.asarray(target, float)
    return look_at(target + distance * cam_dir(elev, azim), target, lens, fstop, focus)


def frame_points(points, elev, azim, lens=70, margin=0.06, fit="circle", fstop=None, aspect=1.0):
    """Place the camera (direction from elev / azim) so the projected point cloud fills the frame: inside the
    inscribed circle (fit="circle", for round insets) or the frame (fit="square"). Returns (target, distance)."""
    import mathutils
    P = np.asarray(points, float); f = cam_dir(elev, azim)
    Rc = np.array(mathutils.Vector(-f).to_track_quat("-Z", "Y").to_matrix())
    t = (18 / lens) * (1 - margin); tv = t / aspect if aspect >= 1 else t; tu = t if aspect >= 1 else t * aspect
    target = (P.min(0) + P.max(0)) / 2
    for _ in range(5):
        rel = P - target; u, v, w = rel @ Rc[:, 0], rel @ Rc[:, 1], rel @ f
        rad = np.sqrt(u ** 2 + v ** 2) / min(tu, tv) if fit == "circle" else np.maximum(abs(u) / tu, abs(v) / tv)
        d = float(np.max(w + rad)); pu, pv = u / (d - w), v / (d - w)
        if fit == "circle":
            cc = np.array([pu.mean(), pv.mean()])
            for k in range(1, 300):
                far = np.argmax((pu - cc[0]) ** 2 + (pv - cc[1]) ** 2); cc += (np.array([pu[far], pv[far]]) - cc) / (k + 1)
            cu, cv = cc
        else:
            cu, cv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
        target = target + (cu * Rc[:, 0] + cv * Rc[:, 1]) * float(np.median(d - w))
    rel = P - target; u, v, w = rel @ Rc[:, 0], rel @ Rc[:, 1], rel @ f
    rad = np.sqrt(u ** 2 + v ** 2) / min(tu, tv) if fit == "circle" else np.maximum(abs(u) / tu, abs(v) / tv)
    d = float(np.max(w + rad)); orbit_camera(target, d, elev, azim, lens, fstop)
    return target, d


def robot_points(robot):
    """World-space bounding-box corners of every visual object of a robot (for frame_points)."""
    _bpy().context.view_layer.update()
    return np.array([ob.matrix_world @ __import__("mathutils").Vector(c)
                     for obs in robot.objects.values() for ob in obs for c in ob.bound_box])


def render(path, quiet=True):
    bpy = _bpy(); sc = bpy.context.scene; sc.render.filepath = str(Path(path).resolve())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        bpy.ops.render.render(write_still=True); return path
    sys.stdout.flush(); fd = os.dup(1); nul = os.open(os.devnull, os.O_WRONLY); os.dup2(nul, 1)
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        os.dup2(fd, 1); os.close(fd); os.close(nul)
    return path
