"""Scene: the hand on its dummy wrist (one articulation) above a kinematic table, the pen lying on the table, a
ground plane and a light. With ``hand.robot_spec = "multi:<spec>+<spec>+..."`` several hands, each on its own envs
(round-robin) and its own articulation, which ``env.robot`` presents as one (multi_hand.py). With
``"multi:template:<specs>"`` the hands share ONE authored articulation (common/robots/template_robot.py,
author_template.py): every env gets its own hand's primitives on the set's slot template, so PhysX steps the whole
scene as one view -- the September population path's speed (500k sim fps at 12k envs) against 46k for an
articulation per hand."""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sim.utils import get_current_stage
import numpy as np
import torch
from pxr import Sdf

from isaacsimenvs.common.urdf_to_usd import (
    _apply_self_collision_filters, _convert_urdf_to_usd, _robot_joint_drive_cfg,
)
from hand_sampler.design_space import compute_mass_and_inertia
from isaacsimenvs.common.author_objects import author_handle_head, author_physics_material
from isaacsimenvs.common.usd_flatten import flatten_robot_usd
from isaacsimenvs.common.sdf import attr, define, set_xform
from isaacsimenvs.common.robots import get_robot_spec
from isaacsimenvs.common.robots.multi_hand import hand_set, is_multi_ref
from .wrist import WRIST_JOINTS, build_wrist_urdf, palm_down_rotation, palm_frame

ROBOT_PATH = "/World/envs/env_.*/Robot"
TABLE_PATH = "/World/envs/env_.*/Table"
PEN_PATH = "/World/envs/env_.*/Pen"
SOCKET_PATH = "/World/envs/env_.*/Socket"


def _actuators(spec, cfg) -> dict:
    w = cfg.wrist
    hand = list(spec.hand_joint_names)
    return {
        "wrist_prismatic": ImplicitActuatorCfg(
            joint_names_expr=list(WRIST_JOINTS[:3]), stiffness=w.prismatic_stiffness, damping=w.prismatic_damping,
            effort_limit_sim=w.prismatic_effort_limit, velocity_limit_sim=w.prismatic_velocity_limit, friction=0.0),
        "wrist_revolute": ImplicitActuatorCfg(
            joint_names_expr=list(WRIST_JOINTS[3:]), stiffness=w.revolute_stiffness, damping=w.revolute_damping,
            effort_limit_sim=w.revolute_effort_limit, velocity_limit_sim=w.revolute_velocity_limit, friction=0.0),
        # The hand's own gains, as every hand-only run uses them (pose_reaching_6d assembly._actuator_groups).
        "hand": ImplicitActuatorCfg(
            joint_names_expr=hand, stiffness=dict(spec.hand_stiffness), damping=dict(spec.hand_damping),
            armature=dict(spec.hand_armature), friction=0.0,
            velocity_limit_sim=cfg.hand.velocity_limit or None),
    }


def _hand_usd(spec, cfg, work: Path) -> tuple[Path, str, str]:
    """The hand on its wrist: (URDF, flattened USD, its root prim path)."""
    work.mkdir(parents=True, exist_ok=True)
    urdf = build_wrist_urdf(spec, cfg.wrist, work / "hand_on_wrist.urdf")
    converted = _convert_urdf_to_usd(
        str(urdf), work, fix_base=True, self_collision=True, joint_drive=_robot_joint_drive_cfg(),
        replace_cylinders_with_capsules=spec.replace_cylinders_with_capsules, collider_type=cfg.hand.collider_type)
    _apply_self_collision_filters(converted, spec.adjacent_links)
    flat, root = flatten_robot_usd(converted, work / "robot_flat.usd",
                                   contact_offset=cfg.contact_offset, rest_offset=cfg.rest_offset)
    return urdf, flat, root


def _robot_cfg(spec, cfg, prim_path: str, usd: str | None) -> ArticulationCfg:
    pose = dict(zip(WRIST_JOINTS, cfg.wrist.default_pose))
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=usd) if usd else None,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, cfg.table.top_height), rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={**pose, **spec.hand_default_joint_pos}, joint_vel={".*": 0.0}),
        actuators=_actuators(spec, cfg),
    )


def _block_regex(env_ids) -> str:
    """``/World/envs/env_(i|j|...)/Robot`` over one hand's envs (pose_reaching_6d assembly._block_regex)."""
    ids = [str(int(i)) for i in env_ids]
    return f"/World/envs/env_({'|'.join(ids)})/Robot" if len(ids) > 1 else f"/World/envs/env_{ids[0]}/Robot"


def setup_scene(env) -> None:
    cfg = env.cfg
    multi = is_multi_ref(cfg.hand.robot_spec)
    hs = hand_set(cfg.hand.robot_spec) if multi else None
    spec = hs.template if multi else get_robot_spec(cfg.hand.robot_spec)
    n_joints = len(WRIST_JOINTS) + len(spec.hand_joint_names)
    if cfg.action_space not in (0, n_joints):
        raise ValueError(f"action_space={cfg.action_space}, but the robot has {n_joints} joints")
    # DirectRLEnv reads the spaces after this hook (the env sets observation_space from this).
    cfg.action_space = n_joints

    work = Path(tempfile.mkdtemp(prefix="olympics_assets_"))
    top = cfg.table.top_height
    template = multi and hs.layout == "template"
    if template:
        # One authored articulation for every env (below, after cloning); the wrist URDFs are for the viewers only.
        hands = [(build_wrist_urdf(s, cfg.wrist, work / f"hand{h}" / "hand_on_wrist.urdf"), None, None)
                 for h, s in enumerate(hs.specs)]
        hand_of_env = hs.hand_of_env(env.num_envs)
        urdf = hands[int(hand_of_env[0])][0]
    elif multi:
        # Each hand converted once; referenced into its envs once they exist (below, after cloning).
        hands = [_hand_usd(s, cfg, work / f"hand{h}") for h, s in enumerate(hs.specs)]
        hand_of_env = hs.hand_of_env(env.num_envs)
        urdf = hands[int(hand_of_env[0])][0]
    else:
        urdf, flat, _ = _hand_usd(spec, cfg, work)
        hand_of_env = np.zeros(env.num_envs, dtype=np.int64)
        env.robot = Articulation(_robot_cfg(spec, cfg, ROBOT_PATH, flat))
    sx, sy, sz = cfg.table.size
    env.table = RigidObject(RigidObjectCfg(
        prim_path=TABLE_PATH,
        spawn=sim_utils.CuboidCfg(
            size=(sx, sy, sz),
            # As in-hand's table (assembly._table_props): kinematic, no gravity.
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=cfg.contact_offset,
                                                             rest_offset=cfg.rest_offset),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=cfg.table.friction,
                                                            dynamic_friction=cfg.table.friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.30)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, top - sz / 2)),
    ))
    # The pen, authored exactly as in-hand reorientation authors its objects (author_objects.author_handle_head: a
    # handle-only object, i.e. one capsule or box along +x, its rigid-body and collider properties, inertia from
    # density),
    # into env_0; clone_environments copies it.
    pen = cfg.pen
    handle = density = None
    if pen.twist:                                         # twist_pen.py checks its own shapes (box/capsule/cylinder)
        pass
    elif pen.shape == "capsule":
        handle = (pen.length - pen.diameter, pen.diameter)    # (cylinder length, diameter): a capsule along +x
    elif pen.shape == "box":
        handle = (pen.length, pen.diameter, pen.diameter)     # (x, y, z): a box, its long axis along +x
    else:
        raise ValueError(f"pen.shape must be 'capsule' or 'box', got {pen.shape!r}")
    if handle is not None:
        density = pen.mass / compute_mass_and_inertia(handle, 1.0)[0]
    layer = get_current_stage().GetRootLayer()
    pen_init = dict(pos=(pen.init_xy[0], pen.init_xy[1], top + pen.diameter / 2),
                    rot=(math.cos(pen.init_yaw / 2), 0.0, 0.0, math.sin(pen.init_yaw / 2)))
    if pen.twist:
        _twist_pen(env, cfg, layer, pen_init)
    else:
        _rigid_pen(env, cfg, layer, pen_init, handle, density)
        if "pen_insert" in cfg.task.names and cfg.pen_insert.peg == "round":      # off unless the task and the flag are on
            _round_peg(cfg, layer, density)
    env.socket = _socket(env, cfg, layer) if "pen_insert" in cfg.task.names else None   # off unless the task is on
    spawn_ground_plane("/World/ground", GroundPlaneCfg())
    # A multi-hand scene clones by COPY: inheriting clones (copy_from_source=False) compose env_0's own hand
    # reference into every env, and an inherited opinion beats an env's own reference, so every env got env_0's hand
    # merged over its own (found 15 Oct: in a 6-primitive-hand scene every env had hand 0's finger bearings).
    env.scene.clone_environments(copy_from_source=multi)
    if template:
        from isaacsimenvs.common.robots.template_robot import template_robot
        from .author_template import author_template_robot
        from .multi_hand import TemplateHand
        # One actuator group over the slot names takes the template spec's gains (hand 0's) and an all-zero home pose
        # for every hand, so the hands must agree on both (the 100 random grammar hands do).
        def _gains(s):      # the distinct values of each gain over the hand's joints
            return tuple(frozenset(round(float(v), 9) for v in d.values())
                         for d in (s.hand_stiffness, s.hand_damping, s.hand_armature))
        ref_gains = _gains(hs.specs[0])
        mixed = [s.name for s in hs.specs if _gains(s) != ref_gains or any(len(g) > 1 for g in _gains(s))
                 or any(abs(float(v)) > 1e-12 for v in s.hand_default_joint_pos.values())]
        if mixed:
            raise ValueError(f"multi:template: shares one set of joint gains and a zero home pose across its hands; "
                             f"{mixed[:3]} differ from {hs.specs[0].name}")
        robots = [template_robot(s, hs.layouts[h], cfg.wrist, palm_down_rotation(palm_frame(s)))
                  for h, s in enumerate(hs.specs)]
        # Each hand's template robot authored ONCE into its own layer, then referenced into its envs: a reference
        # composes in microseconds where authoring every env's prims took 33 ms per env.
        t0 = time.perf_counter()
        files = []
        for h, rob in enumerate(robots):
            f = work / f"hand{h}" / "template.usd"
            f.parent.mkdir(parents=True, exist_ok=True)
            lyr = Sdf.Layer.CreateNew(str(f))
            with Sdf.ChangeBlock():
                author_template_robot(lyr, "/Robot", rob, contact_offset=cfg.contact_offset,
                                      rest_offset=cfg.rest_offset)
            lyr.defaultPrim = "Robot"
            lyr.Save()
            files.append(str(f))
        t1 = time.perf_counter()
        with Sdf.ChangeBlock():
            for env_path in env.scene.env_prim_paths:
                h = int(hand_of_env[int(env_path.rsplit("_", 1)[1])])
                prim = define(layer, f"{env_path}/Robot", "Xform")
                prim.referenceList.explicitItems.append(Sdf.Reference(files[h], Sdf.Path("/Robot")))
                set_xform(layer.GetPrimAtPath(f"{env_path}/Robot"), (0.0, 0.0, float(top)))
        env.robot = TemplateHand(_robot_cfg(spec, cfg, ROBOT_PATH, None), hs, torch.as_tensor(hand_of_env))
        counts = {s.name: int((hand_of_env == h).sum()) for h, s in enumerate(hs.specs)}
        g = hs.grid
        print(f"[olympics] template robots: {len(robots)} hands authored in {t1 - t0:.1f} s, referenced into "
              f"{env.num_envs} envs in {time.perf_counter() - t1:.1f} s ({len(robots[0].bodies)} bodies, "
              f"{len(robots[0].joints)} joints each; grid {g.n_rigid}+{g.n_moving} fingers x {g.n_slots}); hands "
              f"dealt round-robin: {counts}", flush=True)
    elif multi:
        with Sdf.ChangeBlock():
            for env_path in env.scene.env_prim_paths:
                h = int(hand_of_env[int(env_path.rsplit("_", 1)[1])])
                _, usd, root_path = hands[h]
                prim = define(layer, f"{env_path}/Robot", "Xform")
                prim.referenceList.explicitItems.append(Sdf.Reference(usd, Sdf.Path(root_path)))
                set_xform(layer.GetPrimAtPath(f"{env_path}/Robot"), (0.0, 0.0, float(top)))
        from .multi_hand import OlympicsMultiHand
        arts = [Articulation(_robot_cfg(s, cfg, _block_regex(np.nonzero(hand_of_env == h)[0]), None))
                for h, s in enumerate(hs.specs)]
        env.robot = OlympicsMultiHand(hs, arts, torch.as_tensor(hand_of_env), env.device)
        counts = {s.name: int((hand_of_env == h).sum()) for h, s in enumerate(hs.specs)}
        print(f"[olympics] hands dealt round-robin: {counts}", flush=True)
    env.scene.filter_collisions(global_prim_paths=["/World/ground"])
    env.scene.articulations["robot"] = env.robot
    env.scene.rigid_objects["table"] = env.table
    if isinstance(env.socket, RigidObject):                 # a TableSocket is the table, registered above
        env.scene.rigid_objects["socket"] = env.socket
    if cfg.pen.twist:
        env.scene.articulations["pen"] = env.pen
    else:
        env.scene.rigid_objects["pen"] = env.pen
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    env.robot_spec = spec                      # a multi-hand scene: the padded template (hs.template)
    env.hand_set = hs
    env.hand_of_env = torch.as_tensor(hand_of_env, device=env.device)
    env.wrist_urdf_path = urdf                 # env 0's hand (the pose viewer's)
    env.hand_urdf_paths = [h[0] for h in hands] if multi else [urdf]   # per hand, env i's is [hand_of_env[i]]


def _float(layer, bodies: list[str]) -> None:
    """Gravity off on these bodies (PenCfg.gravity False)."""
    for b in bodies:
        attr(layer.GetPrimAtPath(b), "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, True)


def _twist_pen(env, cfg, layer, pen_init: dict) -> None:
    """The twist-apart pen (twist_pen.py): barrel and cap on a revolute joint, one articulation, into env_0
    (clone_environments copies it)."""
    from .twist_pen import JOINT, LINKS, author_twist_pen
    pen = cfg.pen
    with Sdf.ChangeBlock():
        mat = author_physics_material(layer, "/World/PhysicsMaterials/pen",
                                      static_friction=pen.friction, dynamic_friction=pen.friction)
        author_twist_pen(layer, "/World/envs/env_0/Pen", length=pen.length, diameter=pen.diameter,
                         cap_length=pen.cap_length, mass=pen.mass, friction=pen.friction, shape=pen.shape,
                         material_path=mat, damping=pen.twist_damping, friction_torque=pen.twist_friction_torque,
                         fixed_barrel=pen.twist_fixed_barrel)
        if not pen.gravity:
            _float(layer, [f"/World/envs/env_0/Pen/{n}" for n in LINKS])
    env.pen = Articulation(ArticulationCfg(
        prim_path=PEN_PATH, spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(**pen_init, joint_pos={JOINT: 0.0}, joint_vel={JOINT: 0.0}),
        actuators={"twist": ImplicitActuatorCfg(joint_names_expr=[JOINT], stiffness=0.0, damping=pen.twist_damping,
                                                effort_limit_sim=pen.twist_friction_torque)},
    ))


def _socket(env, cfg, layer) -> RigidObject:
    """pen_insert's socket (env_cfg.PenInsertCfg), into env_0 (clone_environments copies it): one kinematic body, its
    origin at the floor's centre on the table top -- a plate, and four walls from the table to the rim around a square
    hole the pen's section + 2 x clearance wide (its sides along the body's x and y). The task moves it at every reset."""
    from isaacsimenvs.common.author_objects import _shape_prim
    from pxr import Gf
    c = cfg.pen_insert
    if c.peg == "round":
        return _round_socket(env, cfg, layer)
    a = cfg.pen.diameter / 2 + c.clearance                 # the hole's half-width
    w, h = c.wall, c.plate + c.depth                       # walls from the table up to the rim
    with Sdf.ChangeBlock():
        mat = author_physics_material(layer, "/World/PhysicsMaterials/socket",
                                      static_friction=c.friction, dynamic_friction=c.friction)
        body = _socket_body(layer, cfg)
        boxes = {"plate": ((2 * a, 2 * a, c.plate), (0.0, 0.0, c.plate / 2)),
                 "wall_px": ((w, 2 * a + 2 * w, h), (a + w / 2, 0.0, h / 2)),
                 "wall_nx": ((w, 2 * a + 2 * w, h), (-(a + w / 2), 0.0, h / 2)),
                 "wall_py": ((2 * a, w, h), (0.0, a + w / 2, h / 2)),
                 "wall_ny": ((2 * a, w, h), (0.0, -(a + w / 2), h / 2))}
        for name, (size, xyz) in boxes.items():
            sh = _shape_prim(layer, f"{body}/collisions/{name}", size, xyz, (0.0, 0.0, 0.0), material_path=mat)
            attr(sh, "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray, [Gf.Vec3f(0.25, 0.35, 0.55)])
    return _socket_object(env, cfg)


def _socket_body(layer, cfg) -> str:
    """The prim the socket's shapes go under (``<it>/collisions/...``), its frame the socket's: the floor's centre on
    the table top. Default: the socket's own kinematic body. PenInsertCfg.socket_on_table: an Xform under the table's
    body at the table's top centre, so the socket's shapes are the table body's (no second kinematic body touching
    the table: with one, the pen fell through the table in ~90% of envs at >= ~11k envs per GPU, 18 Dec 2026)."""
    if getattr(cfg.pen_insert, "socket_on_table", False):
        body = "/World/envs/env_0/Table/socket"
        set_xform(define(layer, body, "Xform"), (0.0, 0.0, cfg.table.size[2] / 2))
    else:
        root = "/World/envs/env_0/Socket"
        body = f"{root}/object_root"
        define(layer, root, "Xform")
        b = define(layer, body, "Xform", ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"])
        attr(b, "physics:kinematicEnabled", Sdf.ValueTypeNames.Bool, True)
        attr(b, "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, True)
        attr(b, "physics:mass", Sdf.ValueTypeNames.Float, 1.0)
    define(layer, f"{body}/collisions", "Xform")
    return body


def _socket_object(env, cfg):
    """env.socket: the socket's RigidObject, or (socket_on_table) a TableSocket that moves the table."""
    if getattr(cfg.pen_insert, "socket_on_table", False):
        return TableSocket(env.table, cfg.table.size[2] / 2)
    c = cfg.pen_insert
    return RigidObject(RigidObjectCfg(prim_path=SOCKET_PATH, spawn=None, init_state=RigidObjectCfg.InitialStateCfg(
        pos=(c.socket_x_range[1], c.centre_xy[1], cfg.table.top_height))))


class TableSocket:
    """PenInsertCfg.socket_on_table's env.socket: the socket is shapes of the table's kinematic body, its origin (the
    floor's centre) at the table's top centre, so placing the socket places the table under it (the table is 0.8 m
    square; the socket moves cm). The RigidObject calls pen_insert and the viewers use; yaw-only poses (the origin is
    straight above the table's)."""

    def __init__(self, table: RigidObject, half_thickness: float):
        self.table, self.dz = table, float(half_thickness)

    def write_root_pose_to_sim(self, pose: torch.Tensor, env_ids=None) -> None:
        p = pose.clone()
        p[:, 2] -= self.dz
        self.table.write_root_pose_to_sim(p, env_ids)

    def write_root_velocity_to_sim(self, vel: torch.Tensor, env_ids=None) -> None:
        self.table.write_root_velocity_to_sim(vel, env_ids)

    @property
    def data(self) -> "TableSocket":
        return self

    @property
    def root_pos_w(self) -> torch.Tensor:
        p = self.table.data.root_pos_w.clone()
        p[:, 2] += self.dz
        return p

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.table.data.root_quat_w


def _convex_prism(layer, path: str, points, counts, idx, material_path: str, contact_offset: float, colour) -> None:
    """One convex collider (convexHull of a prism's points, inside GPU PhysX's 64-vertex limit), rest offset 0, the
    material bound on it, coloured for the renders."""
    from pxr import Gf, Vt
    pts = [Gf.Vec3f(*(float(v) for v in p)) for p in points]
    mesh = define(layer, path, "Mesh", ["PhysicsCollisionAPI", "PhysxCollisionAPI", "PhysicsMeshCollisionAPI",
                                        "MaterialBindingAPI"])
    attr(mesh, "points", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray(pts))
    attr(mesh, "faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray([int(v) for v in counts]))
    attr(mesh, "faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray([int(v) for v in idx]))
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    attr(mesh, "extent", Sdf.ValueTypeNames.Float3Array, [Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    attr(mesh, "physics:approximation", Sdf.ValueTypeNames.Token, "convexHull")
    for name, value in (("contactOffset", float(contact_offset)), ("restOffset", 0.0),
                        ("torsionalPatchRadius", 0.0), ("minTorsionalPatchRadius", 0.0)):
        attr(mesh, f"physxCollision:{name}", Sdf.ValueTypeNames.Float, value)
    attr(mesh, "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray, [Gf.Vec3f(*colour)])
    binding = Sdf.RelationshipSpec(mesh, "material:binding:physics", custom=False)
    binding.targetPathList.explicitItems.append(Sdf.Path(material_path))


def _round_socket(env, cfg, layer) -> RigidObject:
    """pen_insert's round socket (PenInsertCfg.peg = "round"; peg_geometry.round_geometry, mjfit's construction): one
    kinematic body, its origin at the floor's centre on the table top -- a floor slab ``plate`` thick and the plate
    around the circumscribed n-gon hole, one convex wedge prism per hole edge, from the floor up peg_length (the rim)."""
    from isaacsimenvs.common.author_objects import _shape_prim
    from pxr import Gf
    from .peg_geometry import prism, round_geometry
    c = cfg.pen_insert
    g = round_geometry(cfg.pen.diameter, c.peg_diameter, c.clearance, c.wall, c.peg_max_error)
    colour = (0.25, 0.35, 0.55)
    with Sdf.ChangeBlock():
        mat = author_physics_material(layer, "/World/PhysicsMaterials/socket",
                                      static_friction=c.friction, dynamic_friction=c.friction)
        body = _socket_body(layer, cfg)
        floor = _shape_prim(layer, f"{body}/collisions/floor", (2 * g["half"], 2 * g["half"], c.plate),
                            (0.0, 0.0, c.plate / 2), (0.0, 0.0, 0.0), material_path=mat)
        floor.attributes["physxCollision:contactOffset"].default = float(c.peg_contact_offset)
        attr(floor, "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray, [Gf.Vec3f(*colour)])
        for k, w in enumerate(g["wedges"]):
            pts, counts, idx = prism(w, c.plate, c.plate + c.peg_length)
            _convex_prism(layer, f"{body}/collisions/wedge_{k:02d}", pts, counts, idx, mat, c.peg_contact_offset,
                          colour)
    print(f"[pen_insert] round socket: hole r {g['r_hole'] * 1000:.2f} mm as a {g['n']}-gon (corners "
          f"{g['hole_corner_error'] * 1000:.3f} mm out), {len(g['wedges'])} wedges {c.peg_length * 1000:.0f} mm deep; "
          f"peg corners at r {g['peg_corner_radius'] * 1000:.3f} mm (fits at any roll: {g['any_roll_fits']}; on the "
          f"table's body: {bool(getattr(c, 'socket_on_table', False))})", flush=True)
    return _socket_object(env, cfg)


def _round_peg(cfg, layer, density: float) -> None:
    """The round peg (PenInsertCfg.peg = "round") on the pen body's tip (+x) end, coaxial: the mjfit peg polygon (the
    hole offset inward by the clearance) in the pen's (y, z) plane, extruded along +x from the box's end for
    peg_length, as convex fan sectors. The body's mass, centre of mass and inertia become the box's plus the peg's
    (the pen's density; the peg's inertia as a cylinder of the polygon's area)."""
    from pxr import Gf
    from .peg_geometry import prism, round_geometry
    c, pen = cfg.pen_insert, cfg.pen
    g = round_geometry(pen.diameter, c.peg_diameter, c.clearance, c.wall, c.peg_max_error)
    body = "/World/envs/env_0/Pen/object_root"
    x0 = pen.length / 2
    with Sdf.ChangeBlock():
        for k, sec in enumerate(g["peg_sectors"]):
            pts, counts, idx = prism(sec, x0, x0 + c.peg_length)        # along the prism's z; (x, y, z) -> (z, x, y)
            _convex_prism(layer, f"{body}/collisions/peg_{k}", pts[:, [2, 0, 1]], counts, idx,
                          "/World/PhysicsMaterials/pen", c.peg_contact_offset, (0.15, 0.15, 0.18))
        poly = g["peg"]
        area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        L, D = pen.length, pen.diameter
        m_box, m_peg = pen.mass, density * area * c.peg_length
        r2 = area / math.pi                                  # the equal-area cylinder's radius squared
        x_peg = x0 + c.peg_length / 2
        m = m_box + m_peg
        com = m_peg * x_peg / m
        ixx = m_box * (2 * D * D) / 12 + m_peg * r2 / 2
        iyy = (m_box * (L * L + D * D) / 12 + m_box * com ** 2
               + m_peg * (3 * r2 + c.peg_length ** 2) / 12 + m_peg * (x_peg - com) ** 2)
        spec = layer.GetPrimAtPath(body)
        for name, tn, value in (("physics:mass", Sdf.ValueTypeNames.Float, float(m)),
                                ("physics:diagonalInertia", Sdf.ValueTypeNames.Float3,
                                 Gf.Vec3f(float(ixx), float(iyy), float(iyy))),
                                ("physics:centerOfMass", Sdf.ValueTypeNames.Point3f, Gf.Vec3f(float(com), 0.0, 0.0))):
            if name in spec.attributes:
                spec.attributes[name].default = value
            else:
                attr(spec, name, tn, value)
    print(f"[pen_insert] round peg: {g['n']}-gon, flats at r {g['r_peg'] * 1000:.2f} mm, {c.peg_length * 1000:.0f} mm "
          f"long, {len(g['peg_sectors'])} convex sectors; pen {m_box * 1000:.1f} g + peg {m_peg * 1000:.1f} g, "
          f"COM x {com * 1000:.2f} mm", flush=True)


def _rigid_pen(env, cfg, layer, pen_init: dict, handle, density) -> None:
    """The one-piece pen, into env_0 (clone_environments copies it)."""
    pen = cfg.pen
    with Sdf.ChangeBlock():
        mat = author_physics_material(layer, "/World/PhysicsMaterials/pen",
                                      static_friction=pen.friction, dynamic_friction=pen.friction)
        define(layer, "/World/envs/env_0/Pen", "Xform")
        author_handle_head(layer, "/World/envs/env_0/Pen", handle, None, density, None,
                           collision=True, material_path=mat)
        # PhysX's rolling/torsion knobs (PenCfg), over author_handle_head's values when set.
        def _set(path: str, name: str, value: float) -> None:
            spec = layer.GetPrimAtPath(path)
            if name in spec.attributes:                 # authored already (author_handle_head)
                spec.attributes[name].default = value
            else:
                attr(spec, name, Sdf.ValueTypeNames.Float, value)
        body = "/World/envs/env_0/Pen/object_root"
        if pen.contact_slop > 0:
            _set(body, "physxRigidBody:contactSlopCoefficient", float(pen.contact_slop))
        if pen.torsional_patch_radius > 0:
            for name in ("torsionalPatchRadius", "minTorsionalPatchRadius"):
                _set(f"{body}/collisions/mesh_0/{'box' if pen.shape == 'box' else 'capsule'}",
                     f"physxCollision:{name}", float(pen.torsional_patch_radius))
        if not pen.gravity:
            _float(layer, [body])
    env.pen = RigidObject(RigidObjectCfg(prim_path=PEN_PATH, spawn=None,
                                         init_state=RigidObjectCfg.InitialStateCfg(**pen_init)))
