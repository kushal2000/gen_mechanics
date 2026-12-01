"""The hand grammar's genotype, its constants and its rules
(`project-notes/grammar/GRAMMAR-LOCK-2026-10-07.md`, revised 2026-10-14).

A hand is a flat palm plate with 2-6 fingers, built from one motor (the
Feetech HL-3915, `motor.py`). Sampling and mutation step on a grid:
millimetres in steps of 10, degrees in steps of 30, a link at a servo floor
off it (41 mm, `motor.floor_mm`). Bases and link lengths may take any value
(Martin, 12/01: continuous values, no grid; `check` asks only for the
floors and limits); angles stay on the 30 degree grid.

Frames
------
Palm frame: origin at the palm centre, where the hand mounts (the mount is a
disc behind the plate's back face), x = the palm normal on the grasp side,
y and z in the plate. The plate runs from x = -12 to +12 mm.

Every direction is two angles, `direction(az, el) = (sin el, cos el sin az,
cos el cos az)`: `az` turns in the y-z plane from +z toward +y, `el` lifts
toward +x.

- A finger's base sits at (y, z) on the plate and the finger leaves along
  e = `direction(facing, tilt)`. Its link frame: x = e, y = the closing
  direction c = (+x of the palm turned by the tilt), z = x cross y (the bend
  axis, in the plate). The base joint sits below the front face, as deep as
  its motor needs (`derive.base_depth_mm`).
- Links are straight at the zero pose, so every link of a finger has that
  frame at q = 0, and a joint's axis is `direction(az, el)` in it: (0, 0) is
  z (bend), (90, 0) is y (spread), el = 90 is x (twist). An axis is a line;
  its sign is derived (`derive.joint_sign`), so az is kept in [0, 180) and
  the twist axis is written (0, 90).
- A palm joint is a straight cut across the palm: the line with direction
  `direction(facing, 0)` at signed distance `offset` from the palm centre
  along its normal n = (palm normal) x (line direction). The part beyond the
  line (on the side n points to) hinges on the rest along the line.

Joint j of a finger sits at the start of link j; link j runs to joint j + 1,
and the last link to the fingertip.
"""

from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import motor as mt

GRAMMAR_VERSION = "hand_grammar/2.0"

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

GRID_MM = 10                # every stored position and length (but an off-grid servo floor)
GRID_DEG = 30               # every stored angle

# Links: 0 mm (two joints at one point) or 10 mm up to the longest link; the
# fingertip link 10 mm up, never 0. A buildable rule set raises the minimum to
# the motor floors (`motor.link_floor_mm`, `motor.tip_floor_mm`).
# The grammar's own limits (longest link and finger, farthest base) are the
# commercial hands' extremes at the scale they are buildable from Feetech
# servos (`build_conformed`, 2026-10-14: 180 mm, SHARPA x 3.1; 450 mm, SHARPA;
# 329 mm, SVH x 3.05), x 1.1, rounded out to 10 mm; the Feetech rules keep
# 90 mm links and bases 40-90 mm out, and fingers at most 225 mm (Martin,
# 2026-10-16).
LINK_MIN_MM = 10
TIP_MIN_MM = 10
LINK_MAX_MM = 200
FINGER_LENGTH_MAX_MM = 500
BASE_DISTANCE_MAX_MM = 370

# Palm: a flat plate as thick as a flat bend motor in its housing (20 + 2 x 2
# mm), the convex hull of the mount disc and the base motors' housings.
PALM_THICKNESS_MM = 24.0
PLATE_HALF_MM = PALM_THICKNESS_MM / 2.0
# The mount: a disc at the palm centre behind the back face, where the hand
# attaches to the arm (or the world). It is the smallest palm. Assumed size.
MOUNT_RADIUS_MM = 20.0
MOUNT_DEPTH_MM = 40.0
MOUNT_POINTS = 16
# The board bay: a box at the far end of the mount's column, where the hand
# meets the arm, holding the Palm Hub board (Martin, 2026-10-23: the board
# behind the palm). Outline: the board (69.5 x 38 mm) with 8 mm of plug room
# along each long edge, 1 mm of play and 2 mm walls. Depth: a 4.5 mm floor
# that bolts straight to the arm's flange (slots for ISO 9409-1-31.5-4-M5 and
# -50-4-M6, button heads inside), the board on 4 mm standoffs over those
# heads, its 7.75 mm parts, 1.15 mm of play and the 3 mm lid the column
# stands on. Each hand turns and shifts the bay to clear its base links over
# their ranges (`derive.hand_geometry`).
BAY_SIZE_MM = (76.0, 60.0)         # along its long axis, across it
BAY_DEPTH_MM = 22.0
BAY_GAP_MM = MOUNT_DEPTH_MM - BAY_DEPTH_MM     # from the back face to the lid: 18 mm
PALM_OUTLINE_MAX_VERTICES = 32     # a GPU convex hull: 2 x 32 vertices, 34 faces
# A palm cut is an open seam: a 24 mm plate cannot swing +/-30 degrees through
# a zero-width cut. Both parts stop half the seam short of the line (the gap
# that keeps a wall between the two plate edges at 30 degrees).
SEAM_MM = 2.0 * (PLATE_HALF_MM * math.sin(math.radians(30.0)) + mt.WALL_MM) / (1.0 + math.cos(math.radians(30.0)))
# The cut must leave the whole mount on the fixed part.
MIN_CUT_OFFSET_MM = mt.ceil10(MOUNT_RADIUS_MM + SEAM_MM / 2.0)   # 30
CENTRE_TOLERANCE_MM = 20.0
"""How far the palm's centre may lie from the mount (`Rules.mount_at_centre`):
half the coarse stage's 40 mm base step, in every stage, so every coarse
hand stays a fine one (2026-11-04: the fine stage's bases every 10 mm).
Random draws, mutations and the commercial fits move a hand by the fewest
grid steps that bring it within this (`operators.recentre`)."""

# Finger tilt out of the plate, toward the grasp side: from lying in the
# plate's directions (0) to standing straight up (+90, DClaw's fingers). No
# finger points under the palm (Martin, 2026-10-16; the range was -30 to +90
# for Barrett's thumb at -25). Facing covers the full circle unless a rule set
# asks for outward-facing fingers.
TILT_RANGE_DEG = (0, 90)
# A finger whose first joint is a bend has tilt 0: the tilt turns the finger
# about its bend axis (in the plate, whatever the tilt), so a tilted bend-first
# finger is the same chain as an untilted one with its first bend offset by
# the tilt (Martin, 2026-10-16). `bend_first`.

# Joint ranges, degrees; sliding joints in millimetres (Dex1's jaws, -20 to
# +24.5 mm, the only commercial sliding joints, rounded out).
KINDS = ("flexion", "abduction", "roll")
KIND_RANGE_DEG = {"flexion": (-30, 90), "abduction": (-30, 30), "roll": (-90, 90)}
PALM_RANGE_DEG = (-30, 30)
SLIDING_RANGE_MM = (-20, 25)
COUPLING_RATIO = 1.1        # a coupled joint follows the joint before it, offset 0

# The random draw's kind mix (palm-and-axis-study.md, 263 commercial joints).
KIND_MIX = {"flexion": 0.69, "abduction": 0.27, "roll": 0.04}
KIND_AXIS = {"flexion": (0, 0), "abduction": (90, 0), "roll": (0, 90)}

JOINT_TYPES = ("hinge", "coupled", "sliding")   # no continuous joints
REVOLUTE_TYPES = ("hinge", "coupled")

# Physical properties for every hand (Kushal's uniform values), except the
# effort: the Feetech HL-3915-C001's stall torque at 12 V, 14.2 kg cm = 1.39 N m
# (Martin, 2026-10-14: "use feetech torque numbers"; was 0.5 N m). Its rated
# load is 4.5 kg cm (0.44 N m) and its no-load speed 0.1 s per 60 degrees
# (10.5 rad/s); the speed limit stays Kushal's 5 rad/s.
JOINT_EFFORT_NM = 1.39
JOINT_VELOCITY_RAD_S = 5.0
JOINT_STIFFNESS = 3.0
JOINT_DAMPING = 0.078
JOINT_ARMATURE = 0.00058
LINK_DENSITY_KG_M3 = 1750.0
FRICTION = 0.5


# --------------------------------------------------------------------------
# Genotype
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Joint:
    """One joint and the link after it."""

    type: str = "hinge"                  # "hinge" | "coupled" | "sliding"
    axis: Tuple[int, int] = (0, 0)       # (az, el), degrees, in the link frame
    length: int = 50                     # mm, the link after this joint


@dataclass(frozen=True)
class Finger:
    y: int                               # mm, base position on the plate
    z: int
    facing: int = 0                      # degrees, in the plate, from +z toward +y
    tilt: int = 0                        # degrees, out of the plate toward the grasp side
    joints: Tuple[Joint, ...] = (Joint(length=30),)


@dataclass(frozen=True)
class PalmJoint:
    """A straight cut across the palm; the part beyond it hinges along it."""

    facing: int = 0                      # degrees: the line's direction in the plate
    offset: int = MIN_CUT_OFFSET_MM      # mm: the line's distance from the palm centre along its normal


@dataclass(frozen=True)
class Hand:
    fingers: Tuple[Finger, ...]
    palm_joints: Tuple[PalmJoint, ...] = ()


def finger_length_mm(f: Finger) -> int:
    return sum(j.length for j in f.joints)


def base_distance_mm(f: Finger) -> float:
    return math.hypot(f.y, f.z)


def axis_unit(axis: Tuple[int, int]) -> np.ndarray:
    """`direction(az, el)` of a joint axis in its link frame."""
    a, e = math.radians(axis[0]), math.radians(axis[1])
    return np.array([math.sin(e), math.cos(e) * math.sin(a), math.cos(e) * math.cos(a)])


# --------------------------------------------------------------------------
# The cut
# --------------------------------------------------------------------------


def cut_direction_yz(p: PalmJoint) -> np.ndarray:
    """The cut line's direction in the plate, as (y, z)."""
    f = math.radians(p.facing)
    return np.array([math.sin(f), math.cos(f)])


def cut_normal_yz(p: PalmJoint) -> np.ndarray:
    """The cut's normal in the plate, as (y, z): (palm normal) x (direction).
    The moving part lies on the side it points to."""
    f = math.radians(p.facing)
    return np.array([-math.cos(f), math.sin(f)])


def cut_side_mm(p: PalmJoint, y: float, z: float) -> float:
    """Signed distance of the plate point (y, z) beyond the cut line (> 0 on
    the moving part)."""
    n = cut_normal_yz(p)
    return float(n[0] * y + n[1] * z) - p.offset


def finger_section(hand: Hand, i: int) -> int:
    """Which palm part finger i sits on: 0 (the part beyond the cut) or -1
    (the main palm), from its base point."""
    if not hand.palm_joints:
        return -1
    f = hand.fingers[i]
    return 0 if cut_side_mm(hand.palm_joints[0], f.y, f.z) > 0.0 else -1


# --------------------------------------------------------------------------
# Canonical angles
# --------------------------------------------------------------------------


def canonical_axis(az: int, el: int) -> Tuple[int, int]:
    """The canonical (az, el) of the line through `direction(az, el)`:
    az in [0, 180), el in [-90, 90], the twist axis as (0, 90)."""
    az, el = int(az), int(el)
    if el > 90 or el < -90:      # over the pole: the same line seen from the other side
        el = (180 - el) if el > 90 else (-180 - el)
        az += 180
    az %= 360
    if az >= 180:
        az, el = az - 180, -el
    if abs(el) == 90:
        return (0, 90)
    return (az, el)


def canonical_facing(facing: int) -> int:
    return int(facing) % 360


# --------------------------------------------------------------------------
# Rules (the limits sampling and every operator obey)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """Limits that random hands and every mutation keep by construction. The
    grammar's own limits (`NO_RULES`) are the widest allowed values; a rule
    set may only tighten them. `FEETECH_RULES` (the simulator's and
    evolution's) are the hands buildable from Feetech servos: hinges only,
    bases on a 40 mm grid 40-90 mm from the palm centre, fingers facing
    outward, links at least the motor floors, the mount at the palm's centre.

    `mount_at_centre`: the centroid of the base servos' hull lies within half
    a base step of the mount (`derive.palm_centre_mm`), so no two hands
    differ only in where the mount sits (Martin, 2026-10-16). It belongs to
    the rule set because the step does: the grammar's own limits leave the
    mount free and so contain every rule set's hands."""

    joint_types: Tuple[str, ...] = JOINT_TYPES
    min_fingers: int = 2
    max_fingers: int = 6
    max_joints: int = 5
    max_palm_joints: int = 1
    max_finger_length_mm: int = FINGER_LENGTH_MAX_MM
    base_pitch_mm: int = GRID_MM
    base_distance_mm: Tuple[int, int] = (10, BASE_DISTANCE_MAX_MM)
    outward_facing: bool = False
    buildable_links: bool = False
    max_link_mm: int = LINK_MAX_MM
    mount_at_centre: bool = False
    link_step_mm: int = GRID_MM       # links: the floor, then every this many mm (the coarse stage: 20)
    axis_step_deg: int = GRID_DEG     # joint axes on this grid: 30 (31 directions) or 90 (the three kinds)
    tip_grip_mm: int = 0              # fingertips this much over their servo floor (the Feetech rules: 10 mm of cylinder
                                      # for a gel cot, `motor.TIP_GRIP_MM`; Martin, 11/30: commercial hands may break it)

    def clamp(self) -> "Rules":
        """The same rules, every field inside the grammar's own limits."""
        g = NO_RULES
        types = ("hinge",) + tuple(t for t in ("coupled", "sliding") if t in self.joint_types)
        max_f = max(g.min_fingers, min(int(self.max_fingers), g.max_fingers))
        lo = max(int(self.base_distance_mm[0]), g.base_distance_mm[0])
        hi = min(int(self.base_distance_mm[1]), g.base_distance_mm[1])
        pitch = max(GRID_MM, int(self.base_pitch_mm) // GRID_MM * GRID_MM)
        return Rules(
            joint_types=types, min_fingers=g.min_fingers, max_fingers=max_f,
            max_joints=max(1, min(int(self.max_joints), g.max_joints)),
            max_palm_joints=max(0, min(int(self.max_palm_joints), g.max_palm_joints)),
            max_finger_length_mm=max(TIP_MIN_MM, min(int(self.max_finger_length_mm), g.max_finger_length_mm)),
            base_pitch_mm=pitch, base_distance_mm=(lo, max(lo, hi)),
            outward_facing=bool(self.outward_facing), buildable_links=bool(self.buildable_links),
            max_link_mm=max(TIP_MIN_MM, min(int(self.max_link_mm) // GRID_MM * GRID_MM, g.max_link_mm)),
            mount_at_centre=bool(self.mount_at_centre),
            link_step_mm=max(GRID_MM, int(self.link_step_mm) // GRID_MM * GRID_MM),
            axis_step_deg=90 if int(self.axis_step_deg) >= 90 else GRID_DEG,
            tip_grip_mm=max(0, int(self.tip_grip_mm)) if self.buildable_links else 0,
        )


NO_RULES = Rules()
FEETECH_RULES = Rules(joint_types=("hinge",), base_pitch_mm=10, base_distance_mm=(40, 90),
                      outward_facing=True, buildable_links=True, max_finger_length_mm=225, max_link_mm=90,
                      mount_at_centre=True, tip_grip_mm=mt.TIP_GRIP_MM)
FEETECH_COARSE_RULES = replace(FEETECH_RULES, base_pitch_mm=40, link_step_mm=20, axis_step_deg=90)
"""The coarse stage (Martin, 2026-10-20): the Feetech rules with bases on a
40 mm grid, joints only on the three kinds and links in 20 mm steps from
their shortest. Random hands start here and evolve here first; the fine
stage (`FEETECH_RULES`: bases every 10 mm, as the commercial fits'; 31 axis
directions; 10 mm steps) then refines them (Martin, 11/04: "stick to the
current grid for the coarse, and then the 'fine' stage can have its values
adjusted to allow good matching to commercial hands"). Every coarse hand is
a fine one."""
STAGE_RULES = {"coarse": FEETECH_COARSE_RULES, "fine": FEETECH_RULES}
EVOLUTION_RULES = FEETECH_RULES
COMMERCIAL_RULES = Rules(buildable_links=True, mount_at_centre=True)
"""The grammar's own limits with servo link lengths: what a commercial hand,
scaled up until it is buildable from Feetech servos, is fitted under. Its
fingertips need only their servo floor, not the 10 mm of cylinder the
Feetech rules add for a gel cot (Martin, 11/30: "allow commercial hands to
break the minimum fingertip rule")."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_real(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _length_ok(f: "Finger", j: int, L, r: "Rules") -> bool:
    """Link j of finger f may be `L` mm long: any value from its floor to the
    longest link, 0 where two joints may share a point, and anything short of
    the lying floor where it may be side-mounted (Martin, 12/01: continuous
    values, no grid; sampling and mutation keep their steps,
    `allowed_lengths`)."""
    if not _is_real(L) or L < 0:
        return False
    if L in allowed_lengths(f, j, r.buildable_links, r.max_link_mm, r.link_step_mm, r.tip_grip_mm):
        return True
    if L > r.max_link_mm:
        return False
    if 0 < L and side_mount_ok(f, j, r.buildable_links) and L < _side_floor(tuple(f.joints[j].axis), tuple(f.joints[j + 1].axis)):
        return True
    return L >= length_floor_mm(f, j, r.buildable_links, r.tip_grip_mm)


def bend_first(f: Finger) -> bool:
    """The finger's first joint turns about its bend axis (a hinge on the
    flexion axis), which is what its tilt turns it about: such a finger has
    tilt 0."""
    return bool(f.joints) and f.joints[0].type in REVOLUTE_TYPES and tuple(f.joints[0].axis) == KIND_AXIS["flexion"]


def tilts_for(kind: str) -> List[int]:
    """The tilts a finger whose first joint is of `kind` may take."""
    if kind == "flexion":
        return [0]
    return list(range(TILT_RANGE_DEG[0], TILT_RANGE_DEG[1] + 1, GRID_DEG))


def faces_outward(f: Finger) -> bool:
    """The finger does not point back across the palm: its direction in the
    plate makes at most 90 degrees with the line from the palm centre to its
    base (tangential allowed)."""
    fa = math.radians(f.facing)
    return math.sin(fa) * f.y + math.cos(fa) * f.z >= -1e-9


@lru_cache(maxsize=None)
def _link_floor(ax_a: Tuple[int, int], ax_b: Tuple[int, int], turned_a: bool, turned_b: bool) -> int:
    return mt.link_floor_mm(axis_unit(ax_a), axis_unit(ax_b), turned_a, turned_b)


@lru_cache(maxsize=None)
def _crossing_floor(ax: Tuple[int, int], turned: bool) -> int:
    return mt.crossing_floor_mm(axis_unit(ax), turned)


@lru_cache(maxsize=None)
def _tip_floor(ax: Tuple[int, int], turned: bool) -> int:
    return mt.tip_floor_mm(axis_unit(ax), turned)


@lru_cache(maxsize=None)
def _is_bend(ax: Tuple[int, int]) -> bool:
    return mt.is_bend(axis_unit(ax))


@lru_cache(maxsize=None)
def _side_floor(ax_a: Tuple[int, int], ax_b: Tuple[int, int]) -> int:
    return mt.link_floor_mm(axis_unit(ax_a), axis_unit(ax_b), False, False)


@lru_cache(maxsize=None)
def _crossable(ax_a: Tuple[int, int], ax_b: Tuple[int, int]) -> bool:
    return mt.crossing_ok(axis_unit(ax_a), axis_unit(ax_b))


def _side_capable(f: Finger, j: int) -> bool:
    """Link j joins two hinges whose axes are square to the finger and differ
    (`motor.crossing_ok`): shorter than their servos' floor lying along the
    finger, it is a side mount (`crossing_link`)."""
    if j >= len(f.joints) - 1:
        return False
    jt, nxt = f.joints[j], f.joints[j + 1]
    return (jt.type in REVOLUTE_TYPES and nxt.type in REVOLUTE_TYPES
            and _crossable(tuple(jt.axis), tuple(nxt.axis)))


def crossing_link(f: Finger, j: int) -> bool:
    """Whether link j of finger f is a crossing: its first servo slides along
    its own axis to sit beside the second (`motor.crossing_slide_mm`), whose
    case the plate on its horn holds. A 0 mm link (the two joints share a
    point), or a side mount: two hinges whose axes are square to the finger
    and differ, closer than the floor their servos need lying along the
    finger (`motor.link_floor_mm`, 41-42 mm) (Martin, 2026-11-04: LEAP bolts
    its PIP servo by its side to the abduction servo's horn 15 mm on). Never
    the fingertip."""
    if j >= len(f.joints) - 1:
        return False
    jt = f.joints[j]
    if jt.length == 0:
        return True
    return _side_capable(f, j) and jt.length < _side_floor(tuple(jt.axis), tuple(f.joints[j + 1].axis))


def turned_servo(f: Finger, j: int) -> bool:
    """Whether joint j's servo is turned, its body on the back of the finger
    instead of along the link: a bend servo whose link before it is too short
    for it to lie along the link (Martin, 2026-10-16). Servos at the base, on
    either side of a 0 mm link lie along the finger: the servo after a
    crossing shares its point and lies along the finger, so the link before
    the crossing must fit it too (2026-10-23, found building the parts)."""
    if j == 0:
        return False
    jt, prev = f.joints[j], f.joints[j - 1]
    if jt.type == "sliding" or crossing_link(f, j - 1) or not _is_bend(tuple(jt.axis)):
        return False
    if crossing_link(f, j):
        return False
    return prev.length < _pose_floor(tuple(prev.axis), tuple(jt.axis), short_pose(f, j - 1), "lying")


def _flip_spread_ok(f: Finger, j: int) -> bool:
    """Whether joint j's servo is a spread that may flip (`flipped_spread`):
    a servo square to the finger but no bend, past a link that is no
    crossing, clear of crossings and of sliding joints on either side (as a
    bend's flip, `_flip_candidate`)."""
    n = len(f.joints)
    if j == 0:
        return False
    jt = f.joints[j]
    if jt.type == "sliding" or _is_bend(tuple(jt.axis)) or not mt.is_transverse(axis_unit(jt.axis)):
        return False
    if crossing_link(f, j - 1) or crossing_link(f, j):
        return False
    return not (j + 1 < n and (f.joints[j + 1].type == "sliding" or crossing_link(f, j + 1)))


def flipped_spread(f: Finger, j: int) -> bool:
    """Whether joint j's servo is a spread flipped to lie along the link after
    its joint (the link before holds its horns): a spread servo whose link
    before it is too short for it to lie along that link, as LEAP's thumb
    servos sit (2026-11-04; a bend servo turns there instead,
    `turned_servo`)."""
    if not _flip_spread_ok(f, j):
        return False
    prev, jt = f.joints[j - 1], f.joints[j]
    return prev.length < _pose_floor(tuple(prev.axis), tuple(jt.axis), short_pose(f, j - 1), "lying")


def short_pose(f: Finger, j: int) -> str:
    """How joint j's servo sits by the grammar's floors (`SERVO_POSES`):
    turned (a bend past a link too short for it to lie along), flipped (a
    spread past one), else lying. `servo_poses` may flip or turn bend servos
    besides, where every link keeps room."""
    if turned_servo(f, j):
        return "turned"
    return "flipped" if flipped_spread(f, j) else "lying"


SERVO_POSES = ("lying", "flipped", "turned")
"""How a joint's servo sits (`servo_poses`): lying along the link before its
joint (its back toward the palm), flipped along the link after it (its back
toward the fingertip; the link before holds its horns), or turned (standing
on the finger's back in the link before)."""


def _flip_candidate(f: Finger, j: int) -> bool:
    """A bend servo that may lie either way along the finger or turn: past a
    non-zero link, clear of crossings and of sliding joints on either side."""
    n = len(f.joints)
    if j == 0:
        return False
    jt, prev = f.joints[j], f.joints[j - 1]
    if jt.type == "sliding" or crossing_link(f, j - 1) or not _is_bend(tuple(jt.axis)):
        return False
    if crossing_link(f, j):
        return False
    if j + 1 < n and (f.joints[j + 1].type == "sliding" or crossing_link(f, j + 1)):
        return False
    return True


@lru_cache(maxsize=None)
def _pose_floor(ax_a: Tuple[int, int], ax_b: Tuple[int, int], pose_a: str, pose_b: str) -> int:
    return mt.pose_floor_mm(axis_unit(ax_a), axis_unit(ax_b), pose_a, pose_b)


@lru_cache(maxsize=None)
def _tip_pose_floor(ax: Tuple[int, int], pose: str) -> int:
    return mt.tip_pose_floor_mm(axis_unit(ax), pose)


@lru_cache(maxsize=None)
def servo_poses(f: Finger) -> Tuple[str, ...]:
    """How each joint's servo sits (`SERVO_POSES`): a spread past a short
    link flipped (`flipped_spread`); of the ways the finger's
    bend servos can sit with room in every link (`motor.pose_floor_mm`), the
    one with the fewest turned, then the fewest flipped, then the turned ones
    nearest the palm (the fingertip stays slim) (Martin, 2026-10-29: a servo flipped
    to lie along the link after it keeps the finger as thin as a lying one,
    where turning it stands it 24.5 mm out on the finger's back). The
    grammar's floors come from turning (`turned_servo`), which always fits
    where anything does, so the lengths a finger may take are unchanged; a
    finger shorter than its floors keeps the turned servos."""
    n = len(f.joints)
    base = tuple(short_pose(f, j) for j in range(n))
    cands = [j for j in range(n) if _flip_candidate(f, j)]
    if not cands:
        return base
    links = sorted({k for j in cands for k in (j - 1, j)})
    rank = {p: k for k, p in enumerate(SERVO_POSES)}
    best, best_key = base, None
    for combo in itertools.product(SERVO_POSES, repeat=len(cands)):
        poses = list(base)
        for j, p in zip(cands, combo):
            poses[j] = p
        ok = True
        for k in links:
            a = tuple(f.joints[k].axis)
            if k == n - 1:
                fl = _tip_pose_floor(a, poses[k])
                if poses[k] != base[k] and f.joints[k].length >= _tip_pose_floor(a, base[k]) + mt.TIP_GRIP_MM:
                    # a fingertip with the gel cot's grip keeps it when a servo moves in (2026-12-01: since the grip
                    # left the servo floors on 11/30, a 50 mm fingertip took a flipped servo, 6 mm left to grip);
                    # one without (a commercial fit's) takes the servo as before
                    fl += mt.TIP_GRIP_MM
            else:
                fl = _pose_floor(a, tuple(f.joints[k + 1].axis), poses[k], poses[k + 1])
            if f.joints[k].length < fl:
                ok = False
                break
        if not ok:
            continue
        key = (poses.count("turned"), poses.count("flipped"), tuple(rank[p] for p in reversed(poses)))
        if best_key is None or key < best_key:
            best, best_key = tuple(poses), key
    return best


def zero_link_ok(f: Finger, j: int, buildable: bool) -> bool:
    """Whether link j of finger f may be 0 mm: never the fingertip; under
    buildable rules only between two different axes square to the finger,
    and never next to another crossing (`crossing_link`: a servo slides
    beside one neighbour only)."""
    n = len(f.joints)
    if j >= n - 1:
        return False
    if not buildable:
        return True
    if not _crossable(tuple(f.joints[j].axis), tuple(f.joints[j + 1].axis)):
        return False
    return not ((j > 0 and crossing_link(f, j - 1)) or (j + 1 < n - 1 and crossing_link(f, j + 1)))


def side_mount_ok(f: Finger, j: int, buildable: bool) -> bool:
    """Whether link j may be a side mount (`crossing_link`) under buildable
    rules: it joins two such hinges, and is not next to another crossing."""
    return buildable and _side_capable(f, j) and zero_link_ok(f, j, True)


def length_floor_mm(f: Finger, j: int, buildable: bool, grip: int = 0) -> int:
    """The shortest non-zero length link j may have: before a bend servo,
    the length at which it turns (`turned_servo`), before a spread the one
    at which it flips (`flipped_spread`); before a crossing, room for the
    servo after it too (`motor.crossing_floor_mm`). A fingertip `grip` mm
    over its servo floor (`Rules.tip_grip_mm`)."""
    n = len(f.joints)
    if not buildable:
        return TIP_MIN_MM if j == n - 1 else LINK_MIN_MM
    a = tuple(f.joints[j].axis)
    pose = short_pose(f, j)
    if j == n - 1:
        return _tip_pose_floor(a, pose) + grip
    nxt = f.joints[j + 1]
    b = tuple(nxt.axis)
    # (a 0 mm link between hinges that cannot cross, which only the grammar's own limits allow, raises no floor)
    crossing = crossing_link(f, j + 1) and _crossable(b, tuple(f.joints[j + 2].axis))
    side = _side_capable(f, j)
    # where this link is too short for the next servo to lie along it, a bend servo turns and a spread flips
    short = None
    if nxt.type != "sliding" and not crossing and not side:
        short = "turned" if _is_bend(b) else ("flipped" if _flip_spread_ok(f, j + 1) else None)
    fl = _pose_floor(a, b, pose, short or "lying")
    if side:
        fl = max(fl, _side_floor(a, b))           # any shorter is a side mount
    if crossing:
        # the crossing's second servo reaches back past the joint by its offset less (a side mount's)
        fl = max(fl, _crossing_floor(a, pose == "turned") - int(nxt.length))
    return fl


def allowed_lengths(f: Finger, j: int, buildable: bool, max_mm: int = LINK_MAX_MM, step: int = GRID_MM,
                    grip: int = 0) -> List[int]:
    """Every length link j of finger f may take, ascending, given its
    neighbours: the floor, then every `step` mm up to `max_mm`
    (`motor.lengths_from`), and 0 where allowed. Without the servo floors the
    grid also takes every servo length off the grid (27, 42 mm), so every
    buildable hand stays inside the grammar's own limits. A fingertip
    starts `grip` mm over its servo floor (`Rules.tip_grip_mm`)."""
    if buildable and _side_capable(f, j):
        # a side mount at any grid length short of the servos' lying floor (where one may be), lying from there on
        side = _side_floor(tuple(f.joints[j].axis), tuple(f.joints[j + 1].axis))
        short = list(range(0, min(side, max_mm + 1), step)) if side_mount_ok(f, j, True) else []
        return short + mt.lengths_from(length_floor_mm(f, j, True), max_mm, step)
    out = mt.lengths_from(length_floor_mm(f, j, buildable, grip if buildable else 0), max_mm, step)
    if buildable and out and j < len(f.joints) - 1 and not crossing_link(f, j + 1):
        # where the next servo could turn or flip, also the length from which it lies along the link (off the
        # grid: 42 mm)
        lie = _pose_floor(tuple(f.joints[j].axis), tuple(f.joints[j + 1].axis), short_pose(f, j), "lying")
        if out[0] < lie <= max_mm:
            out = sorted(set(out) | {lie})
    if not buildable and f.joints[j].type != "sliding" and (j == len(f.joints) - 1 or
                                                             f.joints[j + 1].type != "sliding"):
        # every servo length off the grid too (the floor, and where a servo lies along the link: 27, 42 mm)
        extra = [v for v in allowed_lengths(f, j, True, max_mm, step) if v % GRID_MM and out and out[0] <= v]
        if j == len(f.joints) - 1:
            # and a fingertip the Feetech rules' shortest (their gel cot's grip, `Rules.tip_grip_mm`: 43 mm)
            extra += [v for v in allowed_lengths(f, j, True, max_mm, step, mt.TIP_GRIP_MM)[:1] if v % GRID_MM]
        if extra:
            out = sorted(set(out) | set(extra))
    if zero_link_ok(f, j, buildable):
        out = [0] + out
    return out


def check(hand: Hand, rules: Optional[Rules] = None) -> List[str]:
    """Every way `hand` breaks the grammar or `rules` (default: the grammar's
    own limits). Empty for a valid hand. Sampling and the operators never
    produce a hand with a violation; this is for tests, imports and the
    viewer's status line. Geometry (motors clear of each other, of the mount
    and of the palm) is the clearance check, `viability.c1_self_overlap`."""
    r = rules or NO_RULES
    out: List[str] = []
    n = len(hand.fingers)
    if not (r.min_fingers <= n <= r.max_fingers):
        out.append(f"{n} fingers, allowed {r.min_fingers}-{r.max_fingers}")
    npj = len(hand.palm_joints)
    if npj > r.max_palm_joints:
        out.append(f"{npj} palm joints, allowed at most {r.max_palm_joints}")
    for i, f in enumerate(hand.fingers):
        tag = f"finger {i}"
        if not (all(_is_real(v) for v in (f.y, f.z)) and all(_is_int(v) for v in (f.facing, f.tilt))):
            out.append(f"{tag}: base position must be numbers (mm), facing and tilt integers (degrees)")
            continue
        if f.facing % GRID_DEG or f.tilt % GRID_DEG:
            out.append(f"{tag}: facing/tilt off the {GRID_DEG} degree grid")
        if not (0 <= f.facing < 360):
            out.append(f"{tag}: facing {f.facing} outside [0, 360)")
        if not (TILT_RANGE_DEG[0] <= f.tilt <= TILT_RANGE_DEG[1]):
            out.append(f"{tag}: tilt {f.tilt} outside {TILT_RANGE_DEG[0]} to {TILT_RANGE_DEG[1]}")
        if f.tilt and bend_first(f):
            out.append(f"{tag}: tilt {f.tilt} with a bend first (the bend already turns the finger out of "
                       f"the plate; tilt 0)")
        d = base_distance_mm(f)
        lo, hi = r.base_distance_mm
        if not (lo <= d <= hi):
            out.append(f"{tag}: base {d:.1f} mm from the palm centre, allowed {lo}-{hi}")
        if r.outward_facing and not faces_outward(f):
            out.append(f"{tag}: faces back across the palm")
        nj = len(f.joints)
        if not (1 <= nj <= r.max_joints):
            out.append(f"{tag}: {nj} joints, allowed 1-{r.max_joints}")
        bad_axis = False
        for j, jt in enumerate(f.joints):
            jtag = f"{tag} joint {j}"
            if jt.type not in JOINT_TYPES:
                out.append(f"{jtag}: unknown type {jt.type!r}")
            elif jt.type not in r.joint_types:
                out.append(f"{jtag}: {jt.type} joints not allowed")
            if jt.type == "coupled" and (j == 0 or f.joints[j - 1].type not in REVOLUTE_TYPES):
                out.append(f"{jtag}: a coupled joint must follow a hinge or coupled joint in its finger")
            az, el = jt.axis
            if not (_is_int(az) and _is_int(el)) or az % r.axis_step_deg or el % r.axis_step_deg:
                out.append(f"{jtag}: axis off the {r.axis_step_deg} degree grid")
                bad_axis = True
            elif canonical_axis(az, el) != (az, el):
                out.append(f"{jtag}: axis {jt.axis} not canonical ({canonical_axis(az, el)})")
        if not bad_axis:
            for j, jt in enumerate(f.joints):
                if not _length_ok(f, j, jt.length, r):
                    lo_mm = length_floor_mm(f, j, r.buildable_links, r.tip_grip_mm)
                    zero = "0 or " if zero_link_ok(f, j, r.buildable_links) else ""
                    if side_mount_ok(f, j, r.buildable_links):
                        side = _side_floor(tuple(jt.axis), tuple(f.joints[j + 1].axis))
                        zero = f"0-{side - 1} side-mounted or "
                    out.append(f"{tag} joint {j}: link length {jt.length} mm not allowed "
                               f"({'fingertip ' if j == nj - 1 else ''}{zero}{lo_mm}-{r.max_link_mm} mm)")
        if finger_length_mm(f) > r.max_finger_length_mm:
            out.append(f"{tag}: {finger_length_mm(f)} mm long, allowed {r.max_finger_length_mm}")
    for k, p in enumerate(hand.palm_joints):
        if not (_is_int(p.facing) and _is_int(p.offset)):
            out.append(f"palm joint {k}: facing and offset must be integers")
            continue
        if p.facing % GRID_DEG or not (0 <= p.facing < 360):
            out.append(f"palm joint {k}: facing {p.facing} off the {GRID_DEG} degree grid or outside [0, 360)")
        if p.offset % GRID_MM:
            out.append(f"palm joint {k}: offset {p.offset} off the {GRID_MM} mm grid")
        if p.offset < MIN_CUT_OFFSET_MM:
            out.append(f"palm joint {k}: cut {p.offset} mm from the palm centre, through the mount "
                       f"(at least {MIN_CUT_OFFSET_MM})")
        moving = sum(1 for i in range(n) if finger_section(hand, i) == 0)
        if moving == 0:
            out.append(f"palm joint {k}: no finger beyond the cut")
        if moving == n:
            out.append(f"palm joint {k}: no finger left on the main palm")
    if r.mount_at_centre and n and not out:
        # the mount sits at the palm's centre (Martin, 2026-10-16): so no two hands differ only in where it sits
        from .derive import palm_centre_mm      # derive builds on this module
        cy, cz = palm_centre_mm(hand)
        h = CENTRE_TOLERANCE_MM
        if not (-h <= cy < h and -h <= cz < h):
            out.append(f"palm centre ({cy:.1f}, {cz:.1f}) mm from the mount; the mount sits at the palm's centre, "
                       f"within {h:g} mm")
    return out


def is_valid(hand: Hand, rules: Optional[Rules] = None) -> bool:
    return not check(hand, rules)


def follows(hand: Hand, rules: Rules) -> bool:
    return not check(hand, rules)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def with_finger(hand: Hand, i: int, finger: Finger) -> Hand:
    fs = list(hand.fingers)
    fs[i] = finger
    return replace(hand, fingers=tuple(fs))


def with_joint(hand: Hand, i: int, j: int, joint: Joint) -> Hand:
    f = hand.fingers[i]
    js = list(f.joints)
    js[j] = joint
    return with_finger(hand, i, replace(f, joints=tuple(js)))


def shifted(hand: Hand, dy: int, dz: int) -> Hand:
    """The same hand with the mount moved by (-dy, -dz): every base moved by
    (dy, dz), the cut with them (its offset to the nearest 10 mm)."""
    fingers = tuple(replace(f, y=f.y + dy, z=f.z + dz) for f in hand.fingers)
    cuts = tuple(replace(p, offset=int(round((p.offset + float(cut_normal_yz(p) @ (dy, dz))) / GRID_MM)) * GRID_MM)
                 for p in hand.palm_joints)
    return replace(hand, fingers=fingers, palm_joints=cuts)


def drop_empty_cut(hand: Hand) -> Hand:
    """Remove the cut if a side has no finger (a palm part without a finger
    is not a palm)."""
    if not hand.palm_joints:
        return hand
    sides = {finger_section(hand, i) for i in range(len(hand.fingers))}
    return hand if sides == {-1, 0} else replace(hand, palm_joints=())


def parameter_count(hand: Hand) -> Dict[str, int]:
    """Numbers per hand: 4 per finger (y, z, facing, tilt), 3 per joint (two
    axis angles and the link length; the type is a choice, not a number), 2
    per palm cut (facing, offset)."""
    n_f = len(hand.fingers)
    n_j = sum(len(f.joints) for f in hand.fingers)
    n_p = len(hand.palm_joints)
    return {"fingers": n_f, "joints": n_j, "palm_joints": n_p,
            "numbers": 4 * n_f + 3 * n_j + 2 * n_p,
            "choices": n_j}   # joint types


# --------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------


def hand_to_dict(hand: Hand) -> dict:
    return {
        "grammar": GRAMMAR_VERSION,
        "fingers": [
            {"y": f.y, "z": f.z, "facing": f.facing, "tilt": f.tilt,
             "joints": [{"type": j.type, "axis": list(j.axis), "length": j.length} for j in f.joints]}
            for f in hand.fingers
        ],
        "palm_joints": [{"facing": p.facing, "offset": p.offset} for p in hand.palm_joints],
    }


def _mm(v) -> Union[int, float]:
    """A stored base position or link length, mm: whole values stay integers
    (every sampled hand), others keep their value (Martin, 12/01: continuous
    values, no grid; a hand built from a commercial one, as LEAP's 45.4 mm
    finger pitch)."""
    x = float(v)
    return int(x) if x.is_integer() else round(x, 3)


def hand_from_dict(d: dict) -> Hand:
    if d.get("grammar") != GRAMMAR_VERSION:
        raise ValueError(f"hand written by grammar {d.get('grammar')!r}, this checkout reads {GRAMMAR_VERSION!r}")
    fingers = tuple(
        Finger(y=_mm(f["y"]), z=_mm(f["z"]), facing=int(f["facing"]), tilt=int(f["tilt"]),
               joints=tuple(Joint(type=str(j["type"]), axis=(int(j["axis"][0]), int(j["axis"][1])),
                                  length=_mm(j["length"])) for j in f["joints"]))
        for f in d["fingers"]
    )
    palm = tuple(PalmJoint(facing=int(p["facing"]), offset=int(p["offset"])) for p in d.get("palm_joints", []))
    return Hand(fingers=fingers, palm_joints=palm)


def hand_to_json(hand: Hand) -> str:
    return json.dumps(hand_to_dict(hand), sort_keys=True, separators=(",", ":"))


def hand_from_json(text: str) -> Hand:
    return hand_from_dict(json.loads(text))
