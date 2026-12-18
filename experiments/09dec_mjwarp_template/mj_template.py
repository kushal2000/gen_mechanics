"""The 29 Oct template articulation (common/robots/template_robot.py) in MuJoCo Warp: ONE compiled model for every hand
of a set, each world's hand written into per-world model rows, so a world switches hands at reset with nothing
recompiled, re-uploaded or re-captured. Prototype, 9 Dec 2026; see README.md.

  build_spec     a TemplateRobot -> MjSpec. Template mode keeps the set's fixed tree (wrist, palm, palm section, finger
                 slots, ghosts included) and gives every body a fixed number of collider slots per kind (box, capsule,
                 mesh; sized by the set). A hand fills its slots; the others are UNUSED: a 0.1 mm geom whose margin is
                 set to -1 m. MuJoCo 4 adds the two geoms' margins and keeps a contact only if dist < margin + gap,
                 so an unused slot never touches anything, and margin is a per-world field -- the per-world stand-in
                 for "no collider", since geom_contype / geom_conaffinity are shared by every world in MJWarp.
                 Every template spec carries the whole set's mesh table (the palms), in one order, so a mesh id
                 means the same mesh in every hand's model. Meshes go in as vertices only: MuJoCo then hulls every
                 mesh (they are convex hulls already), where with faces it builds the collision graph and polygons
                 only for meshes the hand's own geoms use, and those shared tables would differ between hands.
                 Own mode builds only the hand's real links (no ghosts, no unused slots): the reference the
                 template is compared against.
  compile_hand   MjSpec -> MjModel on the CPU (milliseconds): MuJoCo computes the hand's inertial frames, bounding
                 volumes and mass-derived constants (subtreemass, invweight0) as for any standalone model.
  HandBank       every hand's put_model, audited (a field that differs between hands must be per-world in MJWarp,
                 or the template cannot hold the set), and the per-world fields stacked [H, ...] on the GPU.
  Sim            one Model/Data for nworld worlds, a CUDA graph of one control step (substeps x mjw.step), masked
                 resets. TemplateSim adds the bank: reset(mask, hand) gathers the bank's rows into the masked worlds,
                 in place, so the captured graph keeps reading the same arrays.

Kit-free: needs mujoco, mujoco_warp, warp and torch (e.g. the codesign-gym .venv) with this repo on PYTHONPATH.
"""
from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mujoco_warp._src import types as mjw_types
from mujoco_warp._src import warp_util

from isaacsimenvs.common.robots.template_robot import WRIST_JOINTS, WRIST_LINKS, TemplateRobot

GHOST_MARGIN = -1.0          # m: an unused collider slot's per-world margin (pair margins add: never a contact)
UNUSED_SIZE = 1e-4           # m: an unused primitive slot's half-sizes
KINDS = ("box", "capsule", "mesh")
ROLES = ("wrist", "palm", "section", "finger")
UNUSED_MESH = "unused_tetra"
_TETRA_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 1e-3
# Fields that may differ between hands although MJWarp shares them, and why that is harmless here.
IGNORED = {"dof_length": "read only by sleeping (sleep.py), which is off (asserted in audit)"}


@dataclass(frozen=True)
class SceneCfg:
    """A palm-down hand on the olympics' dummy wrist over a table, a slab under its fingers. The hand's drive is the
    grammar set's (every spec.json: stiffness 3.0, damping 0.0775, armature 0.00058, effort 0.5, friction 0.5) and,
    as in the Isaac template (author_template.py: physxRigidBody:disableGravity), the robot feels no gravity."""
    timestep: float = 1 / 240            # s: 4 substeps per 60 Hz control step (Isaac: 120 Hz physics, decimation 2)
    substeps: int = 4
    iterations: int = 100                # MuJoCo's defaults; Newton stops early once converged
    ls_iterations: int = 50
    z_home: float = 0.12                 # m: the wrist's z target (the template's z joint, range 0.02 .. 0.2)
    finger_kp: float = 3.0
    finger_kv: float = 0.0775033248319064
    armature: float = 0.00058
    friction: float = 0.5
    wrist_kp: tuple = (2000.0, 2000.0, 2000.0, 50.0, 50.0, 50.0)
    wrist_kv: tuple = (100.0, 100.0, 100.0, 2.0, 2.0, 2.0)
    obj_half: tuple = (0.05, 0.07, 0.015)    # m: half-sizes of the slab, placed under the hand's footprint
    obj_mass: float = 0.1
    clearance: float = 0.01              # m: the hand's lowest point at home above the slab (a per-hand wrist lift)
    # Ghosts. template_robot's (1e-6 kg, 1e-6 kg m^2) are not negligible: a real finger link's smallest principal
    # inertia is 5e-6 .. 2e-5 kg m^2 in this set, and up to five ghosts hang off a finger, so the template's dynamics
    # differed from the hand's own by ~1e-4 rad per control step. At (1e-9 kg, 1e-12 kg m^2) ~1e-9 rad (CPU, float64).
    # A ghost joint is locked by a (soft) limit; the ghost palm section of a no-cut hand carries a real finger and
    # flexed on it (5.7e-3 rad per step on coarse_s0_026). Armature 1 kg m^2 on ghost joints stiffens that to ~1e-5.
    ghost_mass: float | None = 1e-9      # kg; None: template_robot's (VIRTUAL_LINK_MASS_KG)
    ghost_inertia: float | None = 1e-12  # kg m^2 (diagonal); None: template_robot's (VIRTUAL_LINK_INERTIA)
    ghost_armature: float | None = 1.0   # kg m^2 on a ghost joint; None: the hand's armature
    ghost_solref: tuple | None = None    # (timeconst s, dampratio) of a ghost joint's locking limit; None: MuJoCo's
    exclude_moving_base: bool = True     # exclude palm vs the base link of every moving finger slot (see compile_hand)
    deterministic: bool = False          # MJWarp opt.deterministic = ALL. In mujoco_warp 4.0.1 it did not make a batch
                                         # reproducible (README) and cannot allocate its buffers at 4,096 worlds


# --- one hand as an MjSpec ---------------------------------------------------------------------------------------

def roles(rob: TemplateRobot) -> dict[str, str]:
    """Body name -> wrist | palm | section (the body behind the palm joint, real or ghost) | finger (a finger slot)."""
    palm, section = rob.bodies[6], rob.bodies[7]
    assert palm.name == "palm" and section.parent == "palm", "not a template robot"
    return {b.name: ("wrist" if b.name in WRIST_LINKS else "palm" if b is palm else "section" if b is section
                     else "finger") for b in rob.bodies}


def collider_caps(robots) -> dict[str, dict[str, int]]:
    """Collider slots per body role and kind: the most any body of that role holds in the set. Every finger slot
    gets the same slots, so a new hand fits if no link of it carries more than the set's busiest link."""
    caps = {r: Counter() for r in ROLES}
    for rob in robots:
        role = roles(rob)
        for b in rob.bodies:
            for kind, n in Counter(c.kind for c in b.colliders).items():
                caps[role[b.name]][kind] = max(caps[role[b.name]][kind], n)
    return {r: {k: caps[r][k] for k in KINDS} for r in ROLES}


def hand_meshes(name: str, rob: TemplateRobot) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The hand's mesh colliders (convex hulls, link frame): ``{name}/{body}/{k}`` -> (verts, faces)."""
    out = {}
    for b in rob.bodies:
        for k, c in enumerate(c for c in b.colliders if c.kind == "mesh"):
            out[f"{name}/{b.name}/{k}"] = (np.asarray(c.points, float), np.asarray(c.faces, int))
    return out


def _quat(R) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).ravel())
    return q.tolist()


@dataclass
class HandModel:
    name: str
    robot: TemplateRobot
    model: mujoco.MjModel
    template: bool
    unused_geoms: list[int] = field(default_factory=list)
    real_joints: list[str] = field(default_factory=list)      # the hand's own joints, template order (no wrist)
    real_bodies: list[str] = field(default_factory=list)      # the hand's own links


def compile_hand(name: str, rob: TemplateRobot, cfg: SceneCfg, caps=None, meshes=None) -> HandModel:
    """``rob`` compiled on the CPU. With ``caps`` and ``meshes`` (the set's slots and mesh table): the template.
    Without:
    the hand's own topology, each real link hung off its nearest real ancestor (a no-cut hand's sixth finger, which
    the template hangs off the ghost palm section, hangs off the palm)."""
    template = caps is not None
    s = mujoco.MjSpec()
    s.modelname = name.replace("/", "_")
    s.compiler.degree = False
    s.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    s.option.timestep = cfg.timestep
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.iterations = cfg.iterations
    s.option.ls_iterations = cfg.ls_iterations
    own = hand_meshes(name, rob)
    if template:
        missing = set(own) - set(meshes)
        assert not missing, f"{name}: meshes {sorted(missing)[:3]} not in the set's table"
    s.add_mesh(name=UNUSED_MESH, uservert=_TETRA_V.ravel().tolist())
    for mname, (v, _f) in (meshes if template else own).items():
        s.add_mesh(name=mname, uservert=v.ravel().tolist())          # vertices only: see the module docstring

    fr = [cfg.friction, 0.005, 0.0001]
    wb = s.worldbody
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], friction=fr)
    ob = wb.add_body(name="object", pos=[0.0, 0.0, cfg.obj_half[2]])
    ob.add_freejoint(name="object")
    a, b_, c_ = cfg.obj_half
    ob.explicitinertial = True
    ob.mass = cfg.obj_mass
    ob.inertia = [cfg.obj_mass / 3 * (b_ * b_ + c_ * c_), cfg.obj_mass / 3 * (a * a + c_ * c_),
                  cfg.obj_mass / 3 * (a * a + b_ * b_)]
    ob.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(cfg.obj_half), friction=fr)

    by = {b.name: b for b in rob.bodies}
    joint_of = {j.body1: j for j in rob.joints}
    role = roles(rob)
    built, unused_names = {}, []
    for b in rob.bodies:
        if not template and not b.real:
            continue
        parent = b.parent
        while not template and parent is not None and not by[parent].real:
            parent = by[parent].parent
        rel = b.pose if parent is None else np.linalg.inv(by[parent].pose) @ b.pose
        j = joint_of.get(b.name)
        if template and j is not None:           # the template's joint frames and its body poses agree at q = 0
            R1 = np.eye(4)
            R1[:3, :3] = j.rot1
            assert np.allclose(rel, j.frame0 @ R1.T, atol=1e-9), f"{name}: {b.name} pose vs joint {j.name} frames"
        body = (wb if parent is None else built[parent]).add_body(name=b.name, pos=rel[:3, 3].tolist(),
                                                                  quat=_quat(rel[:3, :3]))
        body.explicitinertial = True
        ghost = template and not b.real
        body.mass = float(cfg.ghost_mass if ghost and cfg.ghost_mass is not None else b.mass)
        body.ipos = np.asarray(b.com, float).tolist()
        I = np.eye(3) * cfg.ghost_inertia if ghost and cfg.ghost_inertia is not None else np.asarray(b.inertia, float)
        body.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
        body.gravcomp = 1.0
        built[b.name] = body
        if j is not None:
            wrist = j.name in WRIST_JOINTS
            body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_SLIDE if j.type == "prismatic"
                           else mujoco.mjtJoint.mjJNT_HINGE, axis=np.asarray(j.rot1, float)[:, 2].tolist(),
                           range=[j.lower, j.upper], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                           armature=0.0 if wrist else cfg.ghost_armature
                           if not j.real and cfg.ghost_armature is not None else cfg.armature,
                           **({"solref_limit": list(cfg.ghost_solref)} if not j.real and cfg.ghost_solref else {}))
        cols = {k: [c for c in b.colliders if c.kind == k] for k in KINDS}
        n = caps[role[b.name]] if template else {k: len(cols[k]) for k in KINDS}
        for kind in KINDS:
            if len(cols[kind]) > n[kind]:
                raise ValueError(f"{name}: {b.name} has {len(cols[kind])} {kind} colliders, the template {n[kind]}")
            for k in range(n[kind]):
                c = cols[kind][k] if k < len(cols[kind]) else None
                g = body.add_geom(name=f"{b.name}/{kind}{k}", friction=fr)
                if kind == "box":
                    g.type = mujoco.mjtGeom.mjGEOM_BOX
                    g.size = (np.asarray(c.dims, float) / 2).tolist() if c else [UNUSED_SIZE] * 3
                elif kind == "capsule":
                    g.type = mujoco.mjtGeom.mjGEOM_CAPSULE   # the converter's capsule: the cylinder's length + 2r
                    g.size = [c.dims[1], max(c.dims[0] / 2, 1e-6), 0.0] if c else [UNUSED_SIZE, UNUSED_SIZE, 0.0]
                else:
                    g.type = mujoco.mjtGeom.mjGEOM_MESH
                    g.meshname = f"{name}/{b.name}/{k}" if c else UNUSED_MESH
                if c is not None and kind != "mesh":
                    g.pos = np.asarray(c.pose, float)[:3, 3].tolist()
                    g.quat = _quat(np.asarray(c.pose, float)[:3, :3])
                if c is None:
                    g.rgba = [0, 0, 0, 0]
                    unused_names.append(g.name)
    # A no-cut hand's finger hung off the ghost section touches the palm at its base. Isaac filters that pair per
    # hand; exclusions are shared here, so the palm is excluded against every moving slot's base link.
    if template and cfg.exclude_moving_base:
        for b in rob.bodies:
            if b.parent == rob.bodies[7].name:
                s.add_exclude(bodyname1="palm", bodyname2=b.name)
    for j in rob.joints:
        if not template and not j.real:
            continue
        if j.name in WRIST_JOINTS:
            k = WRIST_JOINTS.index(j.name)
            kp, kv = cfg.wrist_kp[k], cfg.wrist_kv[k]
        else:
            kp, kv = cfg.finger_kp, cfg.finger_kv
        act = s.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.gainprm = [kp] + [0.0] * 9
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.biasprm = [0.0, -kp, -kv] + [0.0] * 7
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [j.lower, j.upper]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-j.effort, j.effort]
    m = s.compile()
    unused = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in unused_names]
    # Placement: the wrist base lifted so the hand's lowest point at home (wrist at z_home, joints at 0) clears the
    # slab by cfg.clearance, the slab centred under the hand. Both are per-world rows (body_pos, qpos0).
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wrist_z")]] = cfg.z_home
    mujoco.mj_kinematics(m, d)
    root = built["wrist_base"].id
    hand = [g for g in range(m.ngeom) if g not in set(unused) and m.body_rootid[m.geom_bodyid[g]] == root]
    c = np.array([d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3] for g in hand])
    e = np.array([np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_aabb[g, 3:] for g in hand])
    lo, hi = (c - e).min(0), (c + e).max(0)
    built["wrist_base"].pos = [0.0, 0.0, 2 * cfg.obj_half[2] + cfg.clearance - lo[2]]
    ob.pos = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, cfg.obj_half[2]]
    m = s.compile()
    m.geom_margin[unused] = GHOST_MARGIN
    return HandModel(name, rob, m, template, unused,
                     [j.name for j in rob.joints if j.real and j.name not in WRIST_JOINTS],
                     [b.name for b in rob.bodies if b.real and b.name not in WRIST_LINKS])


# --- the bank: every hand's rows, audited --------------------------------------------------------------------------

def _items(obj, prefix=""):
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            yield from _items(v, f"{prefix}{f.name}.")
        else:
            yield prefix + f.name, f.type, v


def _host(v):
    if isinstance(v, wp.array):
        return v.numpy()
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, wp.array) for x in v):
        return [x.numpy() for x in v]
    return v


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def per_world_capable(ftype) -> bool:
    return warp_util.is_array_spec(ftype) and getattr(ftype, "shape", ("",))[0] == "*"


@dataclass
class Audit:
    per_world: list[str]          # fields that differ between the set's hands, all per-world in MJWarp
    shared_bad: list[str]         # fields that differ but MJWarp shares across worlds: the set does not fit
    ignored: list[str]            # shared fields that differ but nothing reads (IGNORED)
    n_fields: int


def audit(dev_models) -> Audit:
    """Compare every Model field across the hands' device models."""
    ref = {n: (t, _host(v)) for n, t, v in _items(dev_models[0])}
    differs = set()
    for dm in dev_models[1:]:
        for n, t, v in _items(dm):
            if n not in differs and not _same(ref[n][1], _host(v)):
                differs.add(n)
    assert not (int(dev_models[0].opt.enableflags) & int(mjw_types.EnableBit.SLEEP)), "IGNORED assumes no sleeping"
    ok = sorted(n for n in differs if "." not in n and per_world_capable(ref[n][0]))
    ign = sorted(n for n in differs - set(ok) if n in IGNORED)
    return Audit(ok, sorted(differs - set(ok) - set(ign)), ign, len(ref))


class HandBank:
    """Hands compiled on the template, their per-world rows stacked on the GPU: rows[field] is [H, ...]."""

    def __init__(self, names, robots, cfg: SceneCfg, caps=None):
        self.cfg = cfg
        self.caps = caps or collider_caps(robots)
        self.meshes = {}
        for n, r in zip(names, robots):
            self.meshes.update(hand_meshes(n, r))
        self.hands = [compile_hand(n, r, cfg, self.caps, self.meshes) for n, r in zip(names, robots)]
        dev = [mjw.put_model(h.model) for h in self.hands]
        self.audit = audit(dev)
        if self.audit.shared_bad:
            raise ValueError(f"fields differ between hands but are shared in MJWarp: {self.audit.shared_bad}")
        self.rows = {f: torch.stack([wp.to_torch(getattr(d, f))[0] for d in dev]).clone()
                     for f in self.audit.per_world}
        del dev
        base = self.hands[0].model
        self.nu = base.nu
        # per hand and actuator: is it the hand's own joint, and its rank among them (the sinusoid's phase index)
        names_u = [mujoco.mj_id2name(base, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(base.nu)]
        self.real_act = torch.zeros(len(self.hands), base.nu, dtype=torch.bool)
        self.rank = torch.zeros(len(self.hands), base.nu, dtype=torch.long)
        for h, hm in enumerate(self.hands):
            for r, jn in enumerate(hm.real_joints):
                a = names_u.index(jn)
                self.real_act[h, a], self.rank[h, a] = True, r
        self.real_act, self.rank = self.real_act.cuda(), self.rank.cuda()

    def __len__(self):
        return len(self.hands)


# --- simulation ----------------------------------------------------------------------------------------------------

class Sim:
    """nworld worlds of one MjModel. One control step (cfg.substeps x mjw.step), a masked reset_data and a forward are
    each captured once as a CUDA graph. Warp launches on its own stream and torch on its own, so every graph launch
    first waits for torch's stream and torch then waits for it (events, no host sync)."""

    def __init__(self, mjm: mujoco.MjModel, nworld: int, cfg: SceneCfg, *, batch_sizes=None, nconmax=96, njmax=512,
                 graph=True):
        self.mjm, self.nworld, self.cfg = mjm, nworld, cfg
        self.m = mjw.put_model(mjm, batch_sizes=batch_sizes)
        det = mjw_types.DeterminismType
        self.m.opt.deterministic = int(det.ALL if cfg.deterministic else det.NONE)
        self.d = mjw.make_data(mjm, nworld=nworld, nconmax=nconmax, njmax=njmax)
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.ctrl, self.xpos = wp.to_torch(self.d.ctrl), wp.to_torch(self.d.xpos)
        self.qws = wp.to_torch(self.d.qacc_warmstart)
        self.nacon = wp.to_torch(self.d.nacon)
        self.nconmax, self.njmax = nconmax, njmax
        self.t = torch.zeros(nworld, dtype=torch.long, device="cuda")
        jid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "wrist_z")
        self.z_adr = int(mjm.jnt_qposadr[jid])
        self.wrist_home = torch.tensor([0.0, 0.0, cfg.z_home, 0.0, 0.0, 0.0], device="cuda")
        self._torch_stream = wp.stream_from_torch(torch.cuda.current_stream())
        self._warp_stream = wp.get_stream("cuda:0")
        self.reset_mask = wp.zeros(nworld, dtype=bool)
        self._mask = wp.to_torch(self.reset_mask)
        self.graph = self.reset_graph = self.forward_graph = None
        self.reset_state(torch.ones(nworld, dtype=torch.bool, device="cuda"))   # also compiles those kernels
        if graph:
            self._simulate()                     # compiles the step's kernels; callers reset before any use
            with wp.ScopedCapture() as cap:
                self._simulate()
            self.graph = cap.graph
            with wp.ScopedCapture() as cap:
                mjw.reset_data(self.m, self.d, reset=self.reset_mask)
            self.reset_graph = cap.graph
            with wp.ScopedCapture() as cap:
                mjw.forward(self.m, self.d)
            self.forward_graph = cap.graph

    def _simulate(self):
        for _ in range(self.cfg.substeps):
            mjw.step(self.m, self.d)

    def _warp(self, graph, fallback):
        """Run ``graph`` (or ``fallback()`` uncaptured) on Warp's stream, ordered after and before torch's work."""
        self._warp_stream.wait_stream(self._torch_stream)
        if graph is not None:
            wp.capture_launch(graph)
        else:
            fallback()
        self._torch_stream.wait_stream(self._warp_stream)

    def reset_state(self, mask: torch.Tensor):
        self._mask.copy_(mask)
        self._warp(self.reset_graph, lambda: mjw.reset_data(self.m, self.d, reset=self.reset_mask))
        self.qpos[mask, self.z_adr] = self.cfg.z_home
        self._warp(self.forward_graph, lambda: mjw.forward(self.m, self.d))
        self.t[mask] = 0

    def step(self, ctrl: torch.Tensor):
        self.ctrl.copy_(ctrl)
        self._warp(self.graph, self._simulate)
        self.t += 1

    def state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(qpos, qvel, qacc_warmstart), copies: with ctrl, everything the next step reads (no act, mocap, plugins)."""
        return self.qpos.clone(), self.qvel.clone(), self.qws.clone()

    def set_state(self, idx: torch.Tensor, qpos, qvel, qws):
        self.qpos[idx], self.qvel[idx], self.qws[idx] = qpos, qvel, qws

    def busiest(self) -> tuple[int, int]:
        """(most contacts, most constraint rows) in any one world now; host sync, for checks only."""
        n = int(self.nacon[0])
        wid = wp.to_torch(self.d.contact.worldid)[:n]
        con = int(torch.bincount(wid, minlength=self.nworld).max()) if n else 0
        return con, int(wp.to_torch(self.d.nefc).max())

    def sinusoid_ctrl(self, real_act: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        """The Isaac equivalence test's command (equivalence.py): a_j = 0.8 sin(0.15 t + 0.7 j) on the hand's j-th own
        joint, mapped from [-1, 1] onto its range; ghosts and the wrist hold home. ``real_act`` / ``rank``:
        [nworld, nu]."""
        lo_hi = wp.to_torch(self.m.actuator_ctrlrange)            # [1 or nworld, nu, 2]
        lo, hi = lo_hi[..., 0], lo_hi[..., 1]
        a = 0.8 * torch.sin(0.15 * self.t[:, None].float() + 0.7 * rank.float())
        target = torch.where(real_act, lo + (a + 1) / 2 * (hi - lo), torch.zeros_like(a))
        target[:, :6] = self.wrist_home
        return target.expand(self.nworld, -1)


class TemplateSim(Sim):
    """The bank's template, one hand per world: reset(mask, hand) writes the masked worlds' rows and resets them."""

    def __init__(self, bank: HandBank, nworld: int, **kw):
        super().__init__(bank.hands[0].model, nworld, bank.cfg,
                         batch_sizes={f: nworld for f in bank.audit.per_world}, **kw)
        self.bank = bank
        self.views = {f: wp.to_torch(getattr(self.m, f)) for f in bank.audit.per_world}
        self.hand = torch.zeros(nworld, dtype=torch.long, device="cuda")

    def reset(self, mask: torch.Tensor, hand: torch.Tensor):
        idx = mask.nonzero().squeeze(1)
        h = hand.to(idx.device)[idx]
        for f, view in self.views.items():
            view[idx] = self.bank.rows[f][h]
        self.hand[idx] = h
        self.reset_state(mask)

    def ctrl_now(self) -> torch.Tensor:
        return self.sinusoid_ctrl(self.bank.real_act[self.hand], self.bank.rank[self.hand])


def single_ctrl_tables(hm: HandModel, device="cuda"):
    """``real_act`` / ``rank`` [1, nu] for a one-hand model (template or own topology): the same command per joint."""
    m = hm.model
    real = torch.zeros(1, m.nu, dtype=torch.bool, device=device)
    rank = torch.zeros(1, m.nu, dtype=torch.long, device=device)
    for r, jn in enumerate(hm.real_joints):
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        real[0, a], rank[0, a] = True, r
    return real, rank


def index_of(m: mujoco.MjModel, obj, names) -> list[int]:
    return [mujoco.mj_name2id(m, obj, n) for n in names]


__all__ = ["GHOST_MARGIN", "Audit", "HandBank", "HandModel", "SceneCfg", "Sim", "TemplateSim", "audit",
           "collider_caps", "compile_hand", "hand_meshes", "index_of", "roles", "single_ctrl_tables"]
