"""Config for the in-hand olympics env: one hand on a 6-DOF dummy wrist, palm down above a table.

Every task is a sequence of 6D goal poses for the pen; the task decides where the pen starts and how the next goal
follows a hit one, while success, rewards and terminations are shared (env.py). Tasks (tasks/): pen_lift, pen_spin,
pen_spin_air, pen_flip_air, pen_repose, pen_twist.

Never use a ``None`` default here: a hydra override of a ``None`` default is rejected
(pose_reaching_6d/env_cfg.py says the same).
"""
from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaacsimenvs.common.sim_cfg import default_sim_cfg


@configclass
class HandCfg:
    # A registered single-hand spec (isaacsimenvs/common/robots). Its URDF is wrapped by the wrist chain.
    robot_spec: str = "wuji2_left_uniform_handonly"
    # 0 = the URDF's own per-joint speed cap (the uniform assets: 5 rad/s).
    velocity_limit: float = 0.0
    # How the URDF converter turns each link's mesh into colliders: "convex_hull" (one hull per link, as in-hand
    # reorientation) or "convex_decomposition" (several, closer to concave links such as the palm).
    collider_type: str = "convex_hull"


@configclass
class WristCfg:
    """Six dummy joints between a fixed base and the hand's root body: prismatic x, y, z, then revolute roll (about
    x), pitch (about y), yaw (about z). Axes are world axes at zero roll/pitch; yaw comes last, so it always turns
    about the palm normal.

    The base sits on the table's top surface at the env origin, so ``wrist_z`` is the height of the hand's root
    body above the table. At zero roll/pitch/yaw the palm faces down and the fingers point along world +x.
    """

    # (lower, upper) per joint: metres for x/y/z, radians for roll/pitch/yaw.
    # Narrow on purpose: in-hand manipulation, not the wrist, should do the work.
    x_range: tuple[float, float] = (-0.10, 0.10)
    y_range: tuple[float, float] = (-0.10, 0.10)
    z_range: tuple[float, float] = (0.02, 0.20)
    # Human-like, from the normal anatomical ranges (AAOS). Signs, checked by forward kinematics on the left hand
    # (thumb at -y): roll - = supination (palm turns toward the thumb side), + = pronation; palm-down is already near
    # full pronation, so the range is lopsided and stops with the palm on edge. Pitch + = flexion (fingertips
    # down) 80 deg, - = extension 70 deg. Yaw + = ulnar deviation 30 deg, - = radial deviation 20 deg.
    roll_range: tuple[float, float] = (-1.5708, 0.3491)      # -90 .. +20 deg
    pitch_range: tuple[float, float] = (-1.2217, 1.3963)     # -70 .. +80 deg
    yaw_range: tuple[float, float] = (-0.3491, 0.5236)       # -20 .. +30 deg
    # Pose at reset: (x, y, z, roll, pitch, yaw).
    default_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.15, 0.0, 0.0, 0.0)

    # Implicit PD drives. The robot has gravity off (flatten_robot_usd), so these only fight contacts and inertia.
    prismatic_stiffness: float = 1000.0      # N/m
    prismatic_damping: float = 60.0          # N s/m
    prismatic_effort_limit: float = 100.0    # N
    prismatic_velocity_limit: float = 1.0    # m/s
    revolute_stiffness: float = 50.0         # N m/rad
    revolute_damping: float = 2.0            # N m s/rad
    revolute_effort_limit: float = 20.0      # N m
    revolute_velocity_limit: float = 6.0     # rad/s
    # Mass of each dummy link; PhysX needs a body behind every joint.
    link_mass: float = 0.01


@configclass
class ActionCfg:
    """Wrist: delta position targets. Each step a in [-1, 1] moves an integrated target by a * max_speed * dt
    (clamped to the joint range), and the PD target follows it through an EMA. The EMA runs on the integrated target,
    not on the previous PD target, so the wrist really reaches max_speed (smoothing the previous PD target would
    cap it at ema * max_speed); it lags the command by about dt / ema = 0.17 s.

    Fingers: absolute targets, a in [-1, 1] mapped onto each joint (``finger_target``), through an EMA (as in-hand
    training).
    """

    wrist_max_speed_lin: float = 0.2         # m/s, x/y/z
    # rad/s, roll/pitch/yaw. 0 since 15 Oct (the user's default): the palm keeps its orientation (palm down) and
    # only translates, so reorienting is the hand's job, not the wrist's. 1.5 (~86 deg/s) before.
    wrist_max_speed_ang: float = 0.0
    wrist_ema: float = 0.1
    hand_ema: float = 0.1
    # Action latency, as in-hand training (pose_reaching_6d actions.py): every step each env applies one of its
    # last action_delay_max + 1 actions, picked uniformly, so 0..action_delay_max steps (0-50 ms at 60 Hz) late.
    # At an episode's first step the queue is filled with that step's action.
    use_action_delay: bool = True
    action_delay_max: int = 3
    # How a finger action a in [-1, 1] becomes a joint target. "range": lower + (a + 1) / 2 * (upper - lower), so 0
    # is the middle of the range -- a different pose on every hand (a grammar bend joint, -30..90 deg: 30 deg curled;
    # its start pose, 0 deg, is a = -0.5), and one unit of action moves a wide joint further than a narrow one.
    # "home" (28 Oct, for runs across embodiments): 0 is the hand's default pose (the spec's hand_default_joint_pos,
    # the grammar hands' open pose), +1 the upper limit, -1 the lower: home + a * (upper - home) for a >= 0,
    # home + a * (home - lower) for a < 0. The default stays "range" because a run's saved config is replayed
    # as is (eval_tasks, the viewers) and every run before 28 Oct trained on "range"; new runs set "home".
    finger_target: str = "range"
    # (lo, hi) deg, or None (default: each joint's own limits). Set (8 Nov 2026, v4): finger actions map through this
    # one range for every hand joint -- a in [-1, 1] means the same angle on every hand -- and the target is then
    # clamped to the joint's real limits; with obs.fixed_joint_range_deg the policy needs no limits in its tokens.
    fixed_finger_range_deg: tuple | None = None


@configclass
class ResetCfg:
    """Robot state at every reset. Each finger joint goes ``finger_pos_fraction`` of the way from its default to a
    uniform draw over its whole range (in-hand's reset_dof_pos_random_interval_fingers, there 0.1; here 1.0: any
    pose the joints allow), with a velocity uniform in +-``finger_vel``; the PD targets start at the drawn pose.
    The wrist starts at WristCfg.default_pose, at rest. The pen's yaw: below."""

    finger_pos_fraction: float = 1.0
    finger_vel: float = 0.5                  # rad/s
    # Table-safe finger resets (1 Nov, the user's call; fixed 6 Nov): a drawn pose that puts any real finger link's frame
    # (its joint) below the table top + link_clearance, or any fingertip pad below the top + table_clearance, is
    # redrawn (only those envs; forward kinematics, no physics step), up to max_redraws times; an env still failing keeps
    # its best draw with the wrist raised just enough. Before the fix the check read only each finger's last joint, so
    # ~35% of the 5 Nov population's resets started a fingertip pad inside the table (52% of 6-finger hands';
    # experiments/05nov_noevolution/studies/diag_reset_table.py), and the old home-pose fallback was itself inside for
    # some designs. Before 1 Nov: ~20% of long-fingered hands' episodes started stuck in the table
    # (experiments/oct_2026_experiments/30oct_evolution_evaluation/diag_table_contact.py).
    table_safe: bool = True
    table_clearance: float = 0.02            # m: a fingertip pad (the tip capsule's end; radius 16.5 mm) this far above
    link_clearance: float = 0.022            # m: a joint (motor housing 24 x 33 mm, half-diagonal 20 mm) this far above
    max_redraws: int = 10
    # The pen's starting yaw (every task): uniform over +-180 deg, or fixed at pen_yaw_deg -- the angle of its tip
    # (local +x end) from world +x, the direction the fingers point. -90: across the hand, tip toward the thumb side
    # of the left hand (-y).
    randomize_pen_yaw: bool = True
    pen_yaw_deg: float = -90.0
    # Desynchronise the envs: after the first reset each env's episode clock starts at a random point of its
    # first goal's time (as Isaac Gym's / rsl_rl's random initial episode length). Otherwise every env starts
    # together and, until goals are hit, times out together, so each rollout holds one phase of the episode
    # (the critic loss then cycles every 600/16 = 37.5 epochs). Default since 13 Oct (runs before it: off).
    stagger_initial_episodes: bool = True


@configclass
class TableCfg:
    size: tuple[float, float, float] = (0.8, 0.8, 0.04)   # x, y, thickness (m)
    top_height: float = 0.40                              # top surface above the ground (m)
    friction: float = 0.5


@configclass
class PenCfg:
    """The pen, lying on the table. ``shape``: "capsule" (``length`` tip to tip, caps included; the PhysX capsule's
    cylinder is length - diameter long) or "box" (``length`` long, a ``diameter`` x ``diameter`` square section:
    it rests on a face and cannot roll; 13 Oct, the capsule rolls off by itself on GPU PhysX). The twist pen (twist
    below) also takes "round": a 24-sided convex prism (PhysX's cylinder shape jitters in contact), flat-ended, so turning
    its cap takes grip friction."""

    shape: str = "capsule"
    # The pen's 4 keypoints (obs keypoints_*, reward, success): "axis" (goals.pen_keypoint_offsets, on the long axis:
    # roll-blind; every run up to v16) or "corners" (goals.pen_corner_offsets: bounding-box corners, as Play2Perfect /
    # SimToolReal; the full 6D pose). Same observation width.
    keypoints: str = "axis"
    # The observations' keypoints only (keypoints_rel_ee / keypoints_rel_goal / ...), when they should differ from the
    # reward's and success's (``keypoints``): "axis" | "corners"; "" (or None): the same as ``keypoints`` (17 Dec
    # diagnosis). Not None by default: Isaac Lab's from_dict rejects an override onto a None default.
    obs_keypoints: str = ""

    length: float = 0.10                     # m
    diameter: float = 0.03                   # m
    mass: float = 0.03                       # kg
    friction: float = 0.5
    # PhysX has no rolling friction. These are what it has (0 = in-hand's authored values):
    #   contact_slop  physxRigidBody:contactSlopCoefficient (m): zeroes a contact's angular part when its offset is
    #                 this small, "to improve the behavior of rolling approximate collision shapes"
    #   torsional_patch_radius  physxCollision:(min)torsionalPatchRadius (m): torsional friction about the contact
    #                 normal, i.e. resistance to the pen twisting on the table (not to rolling)
    contact_slop: float = 0.0
    torsional_patch_radius: float = 0.0
    # Spawn pose on the table, in the env frame: centre (x, y), and yaw of the pen's tip (its local +x end) from
    # world +x. Each task places the pen at reset itself; this is only where it is built.
    init_xy: tuple[float, float] = (0.0, 0.0)
    init_yaw: float = 0.0                    # rad
    # The twist-apart pen (twist_pen.py): the pen split into a barrel and a cap on a revolute joint about its long
    # axis, one articulation instead of a rigid body. The cap resists turning like a friction fit up to
    # twist_friction_torque (a damped drive, its effort capped there). Off: the one-piece pen.
    twist: bool = False
    cap_length: float = 0.03                 # m, the +x end
    twist_friction_torque: float = 0.01      # N m
    twist_damping: float = 10.0              # N m s/rad: below the friction torque the cap creeps at torque/damping
    gravity: bool = True                     # False: the pen floats (the twist prototype starts it at the palm)
    twist_fixed_barrel: bool = False         # the barrel fixed where the task puts it; only the cap moves (pen_twist)
    # The keypoints (reward and success only) of the twist pen's barrel and cap sit on rings of this radius around
    # the axis, so turns about it count: the 1 cm success tolerance is then about +-14 deg of twist.
    twist_keypoint_radius: float = 0.04      # m


@configclass
class ObsCfg:
    """In-hand reorientation's format (observations.py): the actor sees obs_list, the critic state_list."""

    obs_list: tuple[str, ...] = (
        "joint_pos", "joint_vel", "prev_joint_pos", "prev_joint_vel", "prev_action_targets",
        "joint_link_bbox", "joint_origin", "joint_lower", "joint_upper", "joint_enabled",
        "keypoints_rel_ee", "keypoints_rel_goal", "object_vel", "palm_extents", "task_onehot",
    )
    state_list: tuple[str, ...] = (
        "joint_pos", "joint_vel", "prev_joint_pos", "prev_joint_vel", "prev_action_targets",
        "joint_link_bbox", "joint_origin", "joint_lower", "joint_upper", "joint_enabled",
        "keypoints_rel_ee", "keypoints_rel_goal", "object_vel", "palm_extents", "task_onehot",
        "object_keypoints_rel_joint", "palm_keypoints", "ee_pos", "ee_rot", "ee_vel", "object_rot",
        "fingertip_pos_rel_palm", "closest_keypoint_max_dist", "closest_fingertip_dist",
        "progress", "successes", "reward",
    )
    clamp_abs_observations: float = 10.0
    # The joint tokens' link boxes (hand_sampler.design_space.joint_link_boxes). "extent" (since 27 Oct) covers each
    # link exactly, capsule ends included, and "joint_origin" (in the lists above) says where the joint is. "ordered"
    # (every run before) puts each box at its joint, which misplaces a link that reaches behind its joint or runs along
    # its axis (a twist joint) and leaves out capsule ends; the box then also locates the joint. An obs_list without
    # joint_origin -- every config saved before 27 Oct -- gets "ordered" whatever this says (env.py), so an old
    # checkpoint replayed from its saved config sees exactly its training inputs.
    joint_box: str = "extent"
    # (lo, hi) deg, or None (default: each joint's own limits). Set (8 Nov 2026, v4): joint_pos / prev_joint_pos are
    # normalised with this one range on every hand, so a value is the same angle on every hand (a joint past it
    # reads past +-1) -- drop joint_lower / joint_upper from the lists then.
    fixed_joint_range_deg: tuple | None = None


@configclass
class LogCfg:
    """Grouped episode logging (5 Nov): a multi-hand scene whose manifest gives each hand a group (its "niche")
    logs, per group, the min / avg / max over its hands of each hand's mean episode stats -- successes, return,
    length, every reward term's episode sum -- and the avg of each termination reason, every ``group_interval_steps``
    env steps, as ``niche_<group>/<metric>_<stat>`` (plus ``niches_<metric>/<group>`` for the avg, one panel per
    metric across groups). The per-hand ``per_hand_*`` metrics are logged only for up to ``max_per_hand`` hands."""

    group_stats: bool = True
    group_interval_steps: int = 400          # 25 epochs of 16 steps: ~4 episodes per hand at 6 envs per hand
    max_per_hand: int = 64
    # Per-episode training records (6 Nov): every episode that ends -- its end step, env, hand, goals, length, return,
    # each reward term's episode sum, its termination flags -- one row each, written every design_interval_steps env
    # steps to <design_dir>/step_<NNNNNNNN>.npz (meta.npz: hand_of_env, task_id, step_dt; hands.json: the hand set's
    # spec paths in order). SAPG block of env e: e // expl_coef_block_size, the leader last. design_dir empty:
    # train.py puts it in the run dir. Off by default.
    design_stats: bool = False
    design_interval_steps: int = 1600        # 100 epochs of 16 steps
    design_dir: str = ""


@configclass
class TaskCfg:
    """Which tasks the env samples from, one per env at every reset, uniformly. The policy sees the task as a
    one-hot over ``tasks/__init__.py``'s TASK_NAMES (fixed order, so a policy's input never changes meaning when
    the mix does)."""

    names: tuple[str, ...] = ("pen_spin",)


@configclass
class PenSpinCfg:
    """Spin the pen flat on the table, in place. Goals: the pen lying flat with its centre at ``centre_xy``, at
    yaw = previous goal's yaw + direction * step; the direction is drawn per episode. The pen starts at the centre at
    a random yaw and the first goal is one step from it."""

    centre_xy: tuple[float, float] = (0.0, 0.0)   # env frame, on the table
    step_deg: float = 45.0


@configclass
class PenSpinAirCfg:
    """Spin the pen in the air (tasks/pen_spin.py PenSpinAir): it starts flat on the table at a random yaw; the
    first goal is it picked up flat to pen_lift's lift_height (the same height as the held pen) at that yaw, and
    each goal after that is ``step_deg`` further round about the vertical at that height, one direction per
    episode."""

    centre_xy: tuple[float, float] = (0.0, 0.0)
    step_deg: float = 45.0
    # Staying on course (all off by default; tasks/rotation_course.py): forward_only -- a goal counts only once the
    # pen has also turned that far, in the episode's direction, about the task's axis since the pickup (its angular
    # velocity integrated); max_off_axis_deg -- the episode ends ("off_course") once the pen's long axis leaves the
    # task's plane by more than this; max_backward_deg -- or once it has turned back this far from its furthest.
    forward_only: bool = False
    max_off_axis_deg: float = 0.0
    max_backward_deg: float = 0.0


@configclass
class PenFlipAirCfg:
    """Flip the pen end over end in the air (tasks/pen_flip.py): picked up flat to pen_lift's lift_height at its
    starting yaw (the first goal), then each goal ``step_deg`` further about the horizontal axis across the pen, its
    centre staying put, one direction per episode."""

    centre_xy: tuple[float, float] = (0.0, 0.0)
    step_deg: float = 45.0
    # Staying on course (all off by default; tasks/rotation_course.py): forward_only -- a goal counts only once the
    # pen has also turned that far, in the episode's direction, about the task's axis since the pickup (its angular
    # velocity integrated); max_off_axis_deg -- the episode ends ("off_course") once the pen's long axis leaves the
    # task's plane by more than this; max_backward_deg -- or once it has turned back this far from its furthest.
    forward_only: bool = False
    max_off_axis_deg: float = 0.0
    max_backward_deg: float = 0.0


@configclass
class PenReposeCfg:
    """Repose the pen in 6D in the air (tasks/pen_repose.py): picked up flat to ``first_height`` at its starting yaw (the
    first goal), then a random walk -- each goal the previous one turned by an angle drawn from ``step_deg`` about a
    random axis, and its centre moved up to ``step_pos``, kept within ``half_width_xy`` of ``centre_xy`` and between
    an orientation-dependent floor (the pen's lowest point ``min_clearance`` above the table, in THAT orientation)
    and ``max_height`` above the pen's resting height."""

    centre_xy: tuple[float, float] = (0.0, 0.0)
    # The first goal: a uniformly random orientation at a random centre in the bounds (True), or the pen picked up
    # flat to first_height at its starting yaw (False, the pen_lift / pen_flip_air pickup).
    random_first_goal: bool = True
    first_height: float = 0.08               # m above resting: pen_lift's lift_height (random_first_goal=False)
    half_width_xy: float = 0.04              # m
    min_clearance: float = 0.02              # m: the goal pose's lowest point above the table top
    max_height: float = 0.12                 # m: the goal centre's ceiling above the pen's resting height
    step_pos: float = 0.05                   # m, at most
    step_deg: tuple[float, float] = (15.0, 30.0)
    # Each goal after the first: "walk" (the previous goal moved by step_pos / step_deg) or "uniform" (a fresh pose
    # from the whole goal space, as the random first goal is: uniform orientation, centre uniform in its bounds).
    goal_sampling: str = "walk"


@configclass
class PenTwistCfg:
    """Twist the cap off the pen (tasks/pen_twist.py; needs pen.twist). Level 1: the pen stands upright on the table,
    cap up, its barrel fixed (pen.twist_fixed_barrel), and the hand twists the cap, a quarter turn per goal."""

    centre_xy: tuple[float, float] = (0.0, 0.0)
    lift: float = 0.001                      # m: the barrel's bottom this far above the table top
    # Subgoals: the pen's goal is where it stands; the cap's is turned step_deg further than the last, in the
    # unscrewing direction (counter-clockwise seen from above, as a bottle cap).
    step_deg: float = 90.0
    # Tightness curriculum: the cap's friction torque starts at pen.twist_friction_torque. After every window of
    # finished episodes (curriculum_window; 0 = as many as there are envs), if they averaged at least
    # curriculum_turns full turns, it is multiplied by curriculum_factor (up to curriculum_max_torque); the next
    # window then has to recover that many turns at the new torque before it advances again.
    curriculum: bool = False
    curriculum_turns: float = 1.0
    curriculum_factor: float = 1.5
    curriculum_max_torque: float = 0.2       # N m
    curriculum_window: int = 0
    # Cool-off: at least this many env steps between step-ups (16 per epoch at horizon 16: 3200 = 200 epochs), and a
    # window counts only episodes that started after the last step-up (none played partly at the easier torque).
    curriculum_min_steps: int = 3200


@configclass
class PenInsertCfg:
    """Insert the pen into a matched square slot (tasks/pen_insert.py; 17 Dec 2026), modelled on Play2Perfect's
    tight_insertion (precise_assembly, goal_mode preInsertAndFinal, no retract). The socket (scene.py) exists only when
    "pen_insert" is in task.names: one kinematic body, a plate and four walls around a square hole matched to the box
    pen's section with ``clearance`` per side, ``depth`` deep. The actor's observations are v16's: its keypoints lie on
    the pen's axis, so it must find the roll alignment by feel. Goals: A pre-insert (upright over the hole, lower end
    pre_insert_gap above the rim, its roll the hole's), B inserted (lower end floor_gap above the floor); the episode
    ends at B (the task sets goal.max_successes)."""

    # Placement, env frame: the pen starts flat at centre_xy +- pen_jitter at a random yaw; the socket's centre is
    # uniform in the x / y ranges, redrawn while closer than min_socket_distance to the pen's start; its yaw uniform in
    # +-socket_yaw_range_deg (0: the hole's sides along the world axes, as Play2Perfect's default).
    centre_xy: tuple[float, float] = (0.0, 0.0)
    pen_jitter: float = 0.01                 # m
    socket_x_range: tuple[float, float] = (-0.04, 0.08)
    socket_y_range: tuple[float, float] = (-0.09, 0.09)
    min_socket_distance: float = 0.085       # m: pen start to socket centre (pen corner 5.2 cm + socket corner 2.9 cm)
    socket_yaw_range_deg: float = 0.0
    clearance: float = 0.0005                # m per side (Play2Perfect hole_tol0p5mm)
    depth: float = 0.05                      # m: floor to rim (Play2Perfect: the peg 4.9 cm in)
    plate: float = 0.01                      # m: the floor's thickness (the inserted pen stays this far off the table)
    wall: float = 0.005                      # m
    friction: float = 0.5
    pre_insert: bool = True                  # goal A (False: B is the only goal)
    pre_insert_gap: float = 0.001            # m: goal A's lower end above the rim (Play2Perfect: 1 mm)
    # Goal A's tolerance (m, max keypoint distance), tighter than the env's first-goal one (goal.first_goal_tolerance,
    # 3 cm in v16), so the insert phase starts from a pose aligned over the hole. 0 (or None): the env's (as before).
    pre_insert_tolerance: float = 0.0
    # Goal roll: the hole-compatible one (hole yaw + k quarter turns) nearest the pen's orientation when the goal is set;
    # False: k = 0. Matters only with pen.keypoints="corners" (axis keypoints cannot see roll).
    snap_roll: bool = True
    floor_gap: float = 0.001                 # m: goal B's lower end above the floor (Play2Perfect: 1 mm)
    hold_steps: int = 6                      # consecutive steps within tolerance for every goal after the first
    # The round peg (17 Dec; built as mjfit builds pegs: peg_geometry.py). "none": the box pen into the square slot
    # above. "round": a round peg, peg_diameter x peg_length, coaxial on the pen's tip (+x) end -- always the insert
    # end -- and the socket's hole the mjfit round hole: radius peg_diameter / 2 + clearance as a CIRCUMSCRIBED n-gon
    # (n: the fewest sides with corners within peg_max_error of the circle; None: clearance / 10), the plate cut into one
    # convex wedge per hole edge, peg_length deep, on a ``plate``-thick floor (``depth`` and ``snap_roll`` unused). The
    # peg: the hole offset inward by the clearance (a convex prism, in fan sectors for GPU PhysX's hull limit). Goal
    # roll: the pen's own when the goal is set (roll is free: the peg fits the hole at any roll).
    peg: str = "none"
    peg_diameter: float = 0.02               # m
    peg_length: float = 0.03                 # m
    peg_max_error: float = 0.0               # m (0 or None: clearance / 10)
    peg_contact_offset: float = 0.0001       # m: PhysX contactOffset of the peg's and the round socket's shapes (rest 0)
    # The socket as shapes of the table's kinematic body (pen_insert moves the table under it) instead of its own
    # kinematic body: with its own body, the pen fell through the table in ~90% of envs at >= ~11k envs per GPU (none
    # at 4k; not PhysX buffer sizes; 18 Dec 2026).
    socket_on_table: bool = False


@configclass
class PenLiftCfg:
    """Lift the pen flat and hold it (tasks/pen_lift.py). The goal: the pen at its starting yaw, flat, centred at
    ``centre_xy``, ``lift_height`` above where it rests on the table. A goal counts after ``hold_steps``
    consecutive steps within tolerance; the next goal is the same pose."""

    centre_xy: tuple[float, float] = (0.0, 0.0)
    lift_height: float = 0.08                # m
    hold_steps: int = 30                     # 0.5 s at 60 Hz
    # The first goal (picking the pen up to the pose) counts after this many steps, as pen_flip_air's do; every
    # later goal needs hold_steps. 1 gives the pickup the same full bonus a one-step goal gets (13 Oct: with 30 for
    # every goal pen_lift never scored, while pen_flip_air, whose first goal is the same pose, learned).
    first_goal_steps: int = 1


@configclass
class PerturbCfg:
    """Random pushes and twists on the pen, for tasks that ask for them (pen_lift): once the pen has been held at
    the goal (the task's first full hold: pen_lift's second goal), while it is lifted.
    In-hand reorientation's wrench DR with pose reaching's defaults (pose_reaching_6d/obs_utils/actions.py): each
    step a new force fires with the env's probability (log-uniform over ``prob_range``, drawn at reset):
    randn(3) * pen mass * force_scale (N); likewise the torque with torque_scale (N m). With decay 0 each lasts one
    policy step."""

    force_scale: float = 20.0
    torque_scale: float = 2.0
    prob_range: tuple[float, float] = (0.001, 0.1)
    force_decay: float = 0.0
    torque_decay: float = 0.0
    decay_interval: float = 0.08             # s
    # "Lifted": the pen's centre this far above its resting height (m).
    lifted_height: float = 0.02


@configclass
class DomainRandomizationCfg:
    """SENSING randomisation of the ACTOR's observation, as SimToolReal (17 Dec 2026; arXiv 2602.16863 Table I;
    simtoolreal/isaacgymenvs/tasks/simtoolreal/env.py:2858-2887, 3119-3139, 3186-3196; ported as
    isaacsimenvs/pose_reaching_6d/obs_utils/observations.py). Everything is OFF by default, so a config without
    env.dr.* builds exactly the observations it always did (no extra random draws either). Only obs["policy"] changes:
    the critic's state_list, the reward, success and terminations all read the clean, current simulator state.
    Delays follow SimToolReal: a queue of the last ``*_delay_max`` samples (newest first), one picked uniformly per env
    at every step, so a delay of 0 .. max - 1 steps (obs 0-2, pen pose 0-9 at 60 Hz with the defaults); queues are
    refilled with the current sample in envs that were just reset. Action latency is env.action (use_action_delay,
    action_delay_max = 2 gives SimToolReal's 0-2 steps)."""

    # The pen's pose as a tracker would report it: delayed (pose and velocity together), then position noise
    # N(0, xyz_noise_std) per axis and a rotation by an angle uniform in +-rotation_noise_deg about a random axis, fresh
    # every step. Every pen-derived actor field is recomputed from it: keypoints_rel_ee, keypoints_rel_goal,
    # keypoints_rel_palm, object_rot, object_vel (delayed, no noise), object_keypoints_rel_joint, pen_pose.
    use_object_pose_delay_noise: bool = False
    object_pose_delay_max: int = 10
    object_pose_xyz_noise_std: float = 0.01              # m
    object_pose_rotation_noise_deg: float = 5.0
    # The whole actor observation delayed (after the pen-pose delay and the noise below).
    use_obs_delay: bool = False
    obs_delay_max: int = 3
    # Gaussian noise on the actor's joint_vel and prev_joint_vel, fresh every step: hand joints (rad/s), and the dummy
    # wrist's joints separately (m/s for x / y / z, rad/s for roll / pitch / yaw; SimToolReal's arm was revolute, so
    # its 0.1 rad/s has no direct counterpart for a prismatic wrist).
    joint_vel_noise_std: float = 0.0                     # rad/s, hand joints
    wrist_vel_noise_std: float = 0.0


@configclass
class GoalCfg:
    """Success = every pen keypoint (4 points along the long axis, tip to tail, so the ends are distinct) within
    ``success_tolerance`` of its goal position, for the task's success_steps consecutive steps (pen_spin 1,
    pen_lift its hold_steps). Roll about the long axis is invisible to it, as it is to a capsule."""

    success_tolerance: float = 0.01          # m, max keypoint distance
    # An episode's FIRST goal only (the pickup, in the carried tasks): a looser tolerance, so a run stuck before its
    # first success has an easier one to find; every later goal keeps success_tolerance. 0 = success_tolerance.
    first_goal_tolerance: float = 0.0
    max_successes: int = 50                  # goals after which the episode ends
    # Each goal gets this long (s); a hit restarts the clock, as in in-hand reorientation.
    seconds_per_goal: float = 10.0


@configclass
class RewardCfg:
    # The keypoint term, on the goal distance d (max keypoint distance, m):
    #   "best_so_far"  keypoint_rew_scale * max(0, best d so far for this goal - d) (in-hand's): pays progress once
    #   "absolute"     keypoint_abs_scale / (d + keypoint_abs_eps) every step (Visual Dexterity's rotation reward,
    #                  dexenv/envs/rewards.py, there 1 / (|angle| + 0.1)): being near always pays, holding included.
    #                  0.1 / (d + 0.01): 10 per step at the goal, 5 at 1 cm, 1.1 at 8 cm -- their 10 : 800 against
    #                  the goal bonus.
    keypoint_reward: str = "best_so_far"
    keypoint_rew_scale: float = 2000.0
    keypoint_abs_scale: float = 0.1
    keypoint_abs_eps: float = 0.01           # m
    # Per goal, paid as goal_bonus / success_steps on each step within tolerance (all at once for a one-step goal).
    goal_bonus: float = 1000.0
    # Getting the fingertips to the pen: scale * the mean over fingertips of (closest distance so far - current).
    approach_rew_scale: float = 50.0
    # Charged on the step an episode ends because the pen was lost (termination "away", when on, "fell" or "dropped"). Without it, a
    # policy that cannot reach a goal learns to swat the pen away and restart, collecting the approach reward every
    # episode (pen_lift, 12-13 Oct: episodes of ~0.6 s from epoch 500 on).
    lost_pen_penalty: float = 100.0
    # L1 on joint velocities.
    wrist_action_penalty: float = 0.03
    hand_action_penalty: float = 0.0003


@configclass
class TerminationCfg:
    # The pen's centre more than this far from the goal's (m): "away". 0 = off: only a pen off the table ends the
    # episode (13 Oct; 0.15 m cut off pens still on the table, e.g. rolling or pushed aside).
    max_goal_distance: float = 0.0
    # Below the table top (m): it fell off.
    fall_below_table: float = 0.05
    # "dropped", for tasks that carry the pen in the air (pen_lift, pen_spin_air, pen_flip_air): once the episode's
    # first goal is hit, the pen's lowest point within this of the table top ends the episode -- no setting it down
    # and picking it up again.
    table_touch_margin: float = 0.003        # m


@configclass
class SimFixesCfg:
    """PhysX workarounds, task-independent; all off by default.

    ``reupload_rigid_shapes``: after the sim starts, switch collision off and back on for every collision shape of
    the dynamic, non-articulation rigid bodies (everything in an env except the Robot and kinematic bodies: today
    the pen). That re-uploads each shape's GPU record. Found 18 Dec 2026 (PhysX 5.6.1, GPU): in large scenes some rigid bodies' shapes
    stopped following their body after the first step (GPU transform cache / bounds never refreshed), so the
    narrowphase kept seeing the reset pose: pens sank through the socket and table with no contact force. The
    affected envs were a lexicographic tail of env names (multi:template) or a mod-8 / mod-16 stripe (single USD):
    6,144 envs 51%, 10,880 92%, 24,576 75%. With the toggle: 0 at 6,144 / 10,880 / 24,576, and it survives env
    resets. Articulation links are not affected (they take another path). Toggling the kinematic table and socket
    too (all ~252k non-articulation shapes at 6,144 envs in one go) did not heal, so they are skipped.
    """
    reupload_rigid_shapes: bool = False


@configclass
class InHandOlympicsEnvCfg(DirectRLEnvCfg):
    decimation: int = 2
    episode_length_s: float = 10.0          # set from goal.seconds_per_goal by the env (after any override)
    # Derived in setup_scene (6 wrist joints + the hand's); a stale non-zero value raises.
    action_space: int = 0
    observation_space: int = 0
    state_space: int = 0

    # In-hand reorientation's simulation settings, unchanged (120 Hz TGS, 8 position iterations, its friction and
    # GPU buffer settings).
    sim: SimulationCfg = default_sim_cfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=1.5, replicate_physics=True)

    hand: HandCfg = HandCfg()
    wrist: WristCfg = WristCfg()
    action: ActionCfg = ActionCfg()
    reset: ResetCfg = ResetCfg()
    table: TableCfg = TableCfg()
    pen: PenCfg = PenCfg()
    obs: ObsCfg = ObsCfg()
    log: LogCfg = LogCfg()
    task: TaskCfg = TaskCfg()
    pen_spin: PenSpinCfg = PenSpinCfg()
    pen_lift: PenLiftCfg = PenLiftCfg()
    pen_spin_air: PenSpinAirCfg = PenSpinAirCfg()
    pen_flip_air: PenFlipAirCfg = PenFlipAirCfg()
    pen_repose: PenReposeCfg = PenReposeCfg()
    pen_twist: PenTwistCfg = PenTwistCfg()
    pen_insert: PenInsertCfg = PenInsertCfg()
    perturb: PerturbCfg = PerturbCfg()
    dr: DomainRandomizationCfg = DomainRandomizationCfg()     # actor sensing DR (SimToolReal), all off by default
    goal: GoalCfg = GoalCfg()
    reward: RewardCfg = RewardCfg()
    termination: TerminationCfg = TerminationCfg()
    sim_fixes: SimFixesCfg = SimFixesCfg()   # PhysX workarounds, all off by default
    contact_offset: float = 0.002            # as in-hand (PhysicsCfg)
    rest_offset: float = 0.0
