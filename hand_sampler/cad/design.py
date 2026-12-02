"""From a grammar hand to its printable parts: where every servo, yoke,
housing and part goes, as OpenSCAD statements over the library
`scad/feetech_hand.scad` (Martin, 2026-10-23: the grammar drives, OpenSCAD
builds).

No new kinematics: every frame comes from the grammar (`derive.fk` at the
zero pose, `derive.finger_geometry`, `derive.hand_geometry`). Millimetres
throughout; a part's frame is its rigid body's frame (the palm frame for the
palm, link j's frame for finger link j).

Each joint has a parent (the part holding the servo's case: the palm or
link j - 1) and a child (link j, holding the horns in a yoke); a flipped
servo (`hand.servo_poses`) the other way round, its case in link j and its
horns in a yoke on link j - 1, which turns about it. Every part is
its positive pieces, less the keep-outs of the servos it holds, less
- as a child: what its joint's servo case (and plug) sweeps over the joint's
  range relative to it;
- as a parent: what its child sweeps relative to it (every convex piece of
  the child, its horns and the servo it carries, grown by `PART_CLEAR`).
The child keeps its shape near a joint and the parent gives way.

The palm is a tray (`_palm`): a plate whose face stands a few mm over the
base servos' tops, one wall round its edge, a grid of ribs under the face,
every base servo screwed straight into its housing under the face (the case
screws' screwdrivers pass under the plate) and each finger's base turning in
a pocket. Every finger is built off the hand and slotted into the palm with
its base servo.

A servo's frame S (servo.py): X along its axis toward the driven horn. It
is the grammar's motor frame (a, v, w), flipped to (-a, v, -w) where the
driven horn must face the other way: along the finger for a single-arm yoke.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from hand_sampler.grammar import derive as dv
from hand_sampler.grammar import motor as mt
from hand_sampler.grammar.hand import (PLATE_HALF_MM, SEAM_MM, Hand, crossing_link, cut_side_mm,
                                      finger_section)

from .servo import HL3915

SINGLE_ARM_LEAN = 0.5
"""A joint whose axis leans this much along the finger (|a . x| >= 0.5:
twist, and 30 degrees of elevation or more) gets a one-arm yoke on its
driven horn (the idler horn comes off): a U's rear arm would need room
behind the servo that the link floors do not budget."""

BRIDGE_HALF_MM = 9.5         # a U's bridge, either side of the axis across the finger: as wide as its arms' discs
ARM_X0 = 14.5                 # an arm's inner face from the servo's mid-plane, on its horn's face (Martin, 11/04: 29 mm inside, snug)
ARM_MM = 3.0                  # each arm of a yoke, on either horn (Martin, 11/03: both alike; the idler's was 2 mm)
CASE_CLEAR, PART_CLEAR, WALL, FIT = 0.5, 1.0, 2.0, 0.2
BUTT_FIT = 0.6                # in the palm, a slid-in case's end to the wall it stops at (library BUTT_FIT)
HORN_HOLES_DRIVEN = (45.0, 135.0, 225.0, 315.0)   # degrees from +Z about X (the 12 mm circle)
HORN_HOLES_IDLER = (45.0, 135.0, 225.0, 315.0)     # four screws on every horn (Martin, 10/26); it has 8, every 45 degrees
SCREWDRIVER_MM = 25.0         # an arm screw's screwdriver way out from the arm (library SCREWDRIVER_REACH)
WINDOW_Z = (8.0, 12.3)        # a housing's connector window through its wall, along Z (library housing_keepout)
PLUG = ((-9.2, -2.9), (4.8, 13.2), 9.0)          # (X range, Y range, length beyond the case face)
CASE_Z = 10.0
YOKE_REACH_MM = 20.0          # how far a yoke turning round its axis reaches from it (bridge corners and a gap)
FACE_TRIM_MM = BRIDGE_HALF_MM + PART_CLEAR    # the face stops this far behind a lying base servo's axis (its arms turning)
ARM_R_MM = 9.5                # an arm's disc round the axis (library ARM_R)
REACH_MM = 1.2                # pieces that join reach this far into each other (library REACH)
TIP_COVER_MM = 1.75           # a silicone gel finger cot over each fingertip (Martin, 11/30: size L, 32 mm wide flat,
                              # 2.25 mm wall, so about 15.9 mm inside): the printed core is the simulator's 28 mm
                              # tip less this all round, 24.5 mm, which stretches the cot about 54% round it and
                              # thins its wall to 1.6-1.8 mm, its outside 27.6-28.1 mm (the simulator's 28 kept)
ROUND_MM = 0.8                # every part's outer edges, rounded on its whole body (render.round_body)
BLOCK_MIN_MM = 6.0            # a right-angle connector at least this thick (Martin, 10/26: not a thin plate)
GUSSET_MM = 16.0              # a gusset's legs (library GUSSET)
GUSSET_ROUND_MM = 8.0
"""Where a gusset's face meets the connector's (the gusset stops at the
connector's edge), the corner is rounded this much, so the arm's edge runs
on into the connector without an angle (Martin, 11/02: the sharp angles
where a horn's arm joins the rest of the link); less where the gusset is
too short for it."""
HOUSING_MM = (13.6, 26.6, 11.3)   # a housing's outer faces in its servo's frame: side plates (X), back (Y), walls (Z)
SOCKET_Y0_MM = 17.0               # where a cradle's socket starts (library SOCKET_Y0)
CRADLE_BACK_MM = (2 * HOUSING_MM[0], 2 * HOUSING_MM[2])     # a cradle's back face (along its servo's X, Z)
CRADLE_SIDE_MM = (2 * HOUSING_MM[0], HOUSING_MM[1] - SOCKET_Y0_MM)   # a socket's side face (X, Y)
CRADLE_SIDE_Y = (HOUSING_MM[1] + SOCKET_Y0_MM) / 2.0


def housing_corners(S: np.ndarray, grow: float = 0.0, y0: float = -9.5) -> np.ndarray:
    """A housing's (or, from `y0` = SOCKET_Y0_MM, a socket's) corners placed
    by the servo frame S, grown by `grow`."""
    hx, hy, hz = HOUSING_MM
    C = mt.box_corners(np.array([0.0, (y0 + hy) / 2.0, 0.0]), np.eye(3),
                       np.array([hx + grow, (hy - y0) / 2.0 + grow, hz + grow]))
    return C @ S[:3, :3].T + S[:3, 3]
PALM_TOP_MM = PLATE_HALF_MM - mt.WALL_MM   # the base servos' tops (the grammar's palm face less a wall)
FACE_RAISE_MM = 3.5
"""The palm's face stands this far over the base servos' tops, its plate's
underside just above them (Martin, 10/29): the screwdrivers for their case
screws pass under the plate, never through the face."""
PALM_FACE_MM = PALM_TOP_MM + FACE_RAISE_MM   # the palm's face (library PALM_FACE)
PALM_PLATE_MM = 3.0           # the palm's plate, under its face
PLATE_ROUND_MM = 3.0          # the plate's corners, and with them the wall's (library PLATE_ROUND)
RIM_MM = 2.5                  # the tray's wall round the face's edge, and a pocket's walls
CRADLE_CHANNEL_MM = 14.0      # a socket's servo needs only its own front clear (it is open on two more sides)
CLIP_MM = 2.4
"""Every link and fingertip is clipped to its simulator body grown by this
much (Martin, 2026-10-23: small overhangs are fine; the checks allow 2.5)."""
RIB_PITCH_MM = 30.0
"""The ribs under the face (Martin, 10/30: the tray needs structure inside):
a square grid along the palm's y and z, this far apart, as deep as the wall
round the edge."""
RIB_MM = RIM_MM               # a rib's thickness
RIB_MIN_MM = 12.0             # a rib that ends on nothing goes back to the last rib it crosses, or goes if shorter
INSIDE_ROUND_MM = 2.0
"""The palm's inside corners square to the face are filleted this much, as a
link's are (render.FILLET_MM): where a pocket cuts the palm (its box's edges,
`_pocket_box`; Martin, 11/03: "internal cutout corners should also be
filleted a little") and wherever the wall, housings, pocket walls and ribs
under the face meet (`_fills`; Martin, 11/04: some were filleted, others
not)."""
CORNER_ROUND_MM = 3.0
"""Where a pocket cuts the palm's edge, the palm's outside corners there are
rounded this much, as the plate's own corners are (library PLATE_ROUND;
Martin, 11/03: "a lot of palm corners are quite sharp")."""
GAP_FILL_MM = 8.0
"""Gaps narrower than this between what stands under the face (the wall,
housings, pocket walls, ribs) are filled solid (Martin, 10/30: material, not
slots)."""
# No back mount (Martin, 12/01: "forget the threaded inserts and focus on the hand itself"). Until then four M5
# heat-set inserts on ISO 9409-1-31.5 stood at the end of the grammar's 40 mm column behind the palm ("we dont need
# this long ass tall cylinder"), and in the palm's back face the base servos' pockets and screwdrivers' ways left
# them 1 mm of plastic at best (LEAP); the simulator still mounts the hand at that column's end.
BOARD_MM = (69.5, 38.0)
"""The board (Palm Hub rev B.2, every part on its top side, its back flat)
lies on the palm's back face, screwed to four standoffs where it finds room
(Martin, 11/04: "if there is space for the board to be screwed somewhere do
it, if not ... just assume the board will be floating"): inside the palm's
outline, its standoffs clear of the pockets, the servos and their ways in
and the case screws' lanes, the board and the room in front of its plugs
clear of what stands or turns behind the back face (`_board_spot`). Board coordinates as its mechanical README: from
its corner at the USB-C, x along the long edge, y toward CH1-CH3."""
BOARD_HOLES = ((2.6, 2.6), (66.9, 2.6), (2.6, 35.4), (66.9, 35.4))
BOARD_PLUGS = (((33.0, 38.0), (64.0, 46.0)),      # the room the plugs and their cables need: CH1-CH3 (8 mm),
               ((33.0, -8.0), (64.0, 0.0)),       # CH4-CH6 (8 mm), the 12 V XT30 and the USB-C (20 mm)
               ((-20.0, 7.0), (0.0, 31.0)))
STANDOFF_MM = (7.0, 2.0)          # a standoff's diameter, how far it stands behind the back face (cables pass under)
BOARD_OVER_MM = 10.0              # how far the board may reach past the palm's outline (where nothing turns there)
BOARD_PILOT_MM = (1.8, 8.0)       # an M2 screw's hole in a standoff: across, deep
FAR_HOLES = ((22.5, -8.0), (22.5, 8.0))   # (Y, Z) of the case holes a housing's screws take (library FAR_HOLES)
NEAR_HOLES = ((-7.5, -8.0), (-7.5, 8.0))  # the idler face's other two (a flange cup's servo takes all four)
DRIVER_R_MM = 2.0
"""The way a case screw's screwdriver takes (the checks' 3.2 mm shaft, with
room), along the servo's axis from either side plate (a flange cup's servo:
from its idler face): the board's standoffs leave it clear."""
LANE_MM = (30.0, 5.0)         # a lying servo's case screws: a screwdriver's way along its axis (reach, half-width)
DRIVER_TILTS_DEG = (20.0, 25.0, 30.0, 35.0)
"""How far a case screw's screwdriver may tilt from the servo's axis toward
its back where the way along the axis runs into another housing (fingers
side by side in one line: past the back of the housing beside it)."""
CONTOUR_R_MM = 6.0 + 2.2      # an arm's way through other walls: a rectangle reaching a head's radius past the
                              # heads (library HORN_HOLE_R + M2_HEAD / 2 for a head on an axis)
CONTOUR_X_MM = (ARM_X0 + ARM_MM + 1.0, ARM_X0 + ARM_MM + 25.0)   # from 1 mm past the arm's face (library SCREWDRIVER_REACH)
BOSS_R_MM = 3.5               # a case screw's boss (checks._bosses)
TONGUE_MM = ((ARM_X0 + 0.5, ARM_X0 + 12.0), (8.0, 26.0), 3.0)
"""A finger's abduction stop (`Design._end_stops`), in the servo's frame: the
tongue on the pivoting part, along the axis (from the driven horn's face, in
the crossing's plate, whose arm disc it starts in: on a side mount it stood
apart from the rest), out from the axis toward the base link, and its
half-width across."""
LUG_MM = ((13.0, 30.0), (ARM_X0 - 1.0, ARM_X0 + ARM_MM))
"""The lugs on the base link the tongue meets (servo frame): out from the axis
toward the base link, and across either side, from the arms of its own U."""
LUG_PAST_MM = 4.0             # a lug runs this far past the tongue both ways along the axis
CAP_SHARE = 0.25
"""A lying base servo's face stops along its trim line, out to the palm's
outline, where what lies ahead of the line is at most this share of the
palm and holds no other base servo."""

Piece = Callable[[str], str]     # growth expression -> a convex OpenSCAD piece in its part's frame


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def T(R: Optional[np.ndarray] = None, t=(0.0, 0.0, 0.0)) -> np.ndarray:
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = np.asarray(t, dtype=float)
    return M


def inv(M: np.ndarray) -> np.ndarray:
    R, t = M[:3, :3], M[:3, 3]
    return T(R.T, -R.T @ t)


def _translate(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def _rot_z(deg: float) -> np.ndarray:
    """A turn about Z by `deg` (X toward Y)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def mm(M: np.ndarray) -> str:
    """`multmatrix(...)` for a 4x4 (mm)."""
    rows = ",".join("[" + ",".join(f"{v:.5f}" for v in r) + "]" for r in M)
    return f"multmatrix([{rows}])"


def _mat(M: np.ndarray) -> str:
    return "[" + ",".join("[" + ",".join(f"{v:.5f}" for v in r) + "]" for r in M) + "]"


def v3(p) -> str:
    return "[" + ",".join(f"{float(x):.4f}" for x in p) + "]"


def _pts(P) -> str:
    """Points as an OpenSCAD list (for `hull_pts`)."""
    return "[" + ",".join(v3(q[:3]) for q in P) + "]"


def _seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each point's distance to the segment a-b."""
    e = b - a
    t = np.clip((P - a) @ e / max(float(e @ e), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * e), axis=1)


# the palm seen from its face: polygons (y, z), convex unless said


def _area2d(P) -> float:
    """A polygon's signed area (> 0 counter-clockwise)."""
    P = np.asarray(P, float)
    return 0.5 * float(P[:, 0] @ np.roll(P[:, 1], -1) - P[:, 1] @ np.roll(P[:, 0], -1))


def _ccw(P) -> np.ndarray:
    P = np.asarray(P, float)
    return P if _area2d(P) >= 0.0 else P[::-1]


def _depth_in(p: np.ndarray, loops) -> float:
    """How far p lies inside a region given by its loops (holes too; < 0 outside)."""
    best, inside = math.inf, False
    for L in loops:
        a = np.asarray(L, float)
        b = np.roll(a, -1, axis=0)
        e = b - a
        t = np.clip(((p - a) * e).sum(axis=1) / np.maximum((e * e).sum(axis=1), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t[:, None] * e - p, axis=1).min()))
        up = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
        x = a[up, 0] + (p[1] - a[up, 1]) * e[up, 0] / e[up, 1]
        inside ^= bool(int((x > p[0]).sum()) % 2)
    return best if inside else -best


def _edges(P):
    """A counter-clockwise polygon's edges as (a, b, the outward normal as long as the edge)."""
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        e = b - a
        yield a, b, np.array([e[1], -e[0]])


def _clip_half(P, n, d) -> np.ndarray:
    """A convex polygon's part where n . q <= d."""
    out = []
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        ha, hb = float(a @ n) - d, float(b @ n) - d
        if ha <= 0.0:
            out.append(a)
        if ha * hb < 0.0:
            out.append(a + ha / (ha - hb) * (b - a))
    return np.array(out, dtype=float).reshape(-1, 2)


def _overlap2d(P, Q) -> float:
    """The area two convex counter-clockwise polygons share."""
    R = np.asarray(P, float)
    for a, _, n in _edges(Q):
        R = _clip_half(R, n, float(a @ n))
        if len(R) < 3:
            return 0.0
    return abs(_area2d(R))


def _line_in_convex(p, u, P) -> Optional[Tuple[float, float]]:
    """Where the line p + t u is inside a convex counter-clockwise polygon:
    (t0, t1), or None."""
    t0, t1 = -math.inf, math.inf
    for a, _, n in _edges(P):
        num, den = float((p - a) @ n), float(u @ n)
        if abs(den) < 1e-12:
            if num > 0.0:
                return None
            continue
        if den > 0.0:
            t1 = min(t1, -num / den)
        else:
            t0 = max(t0, -num / den)
    return (t0, t1) if t1 > t0 else None


def _minus(spans: List[Tuple[float, float]], cut: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Intervals less one interval."""
    a, b = cut
    out = []
    for s, e in spans:
        if b <= s or a >= e:
            out.append((s, e))
            continue
        if a > s:
            out.append((s, a))
        if b < e:
            out.append((b, e))
    return out



# --------------------------------------------------------------------------
# servos
# --------------------------------------------------------------------------


@dataclass
class ServoSpot:
    """One servo: its joint, its frame and how it is held and driven."""

    key: Tuple                    # ("f", i, j) or ("hinge",)
    parent: Tuple                 # body holding its case: ("palm", k) or ("link", i, j - 1) (flipped: link j)
    child: Tuple                  # body holding its horns: ("link", i, j) or ("palm", 0) (flipped: link j - 1)
    S_child: np.ndarray           # 4x4: the servo frame in the child's frame (q = 0)
    S_parent: np.ndarray          # 4x4: the servo frame in the parent's frame (q = 0)
    rot_deg: Tuple[float, float]  # the child's turn about the servo's X over the joint's range
    yoke: str                     # "u", "single" or "crossing"
    turned: bool = False
    flip: bool = False
    sign: float = 1.0             # + joint angle turns the driven horn this way about S's X (servo's own sign)
    across: bool = False              # lies across the finger (its 23 x 34 face toward the palm): a square connector
    flange: bool = False              # held by its idler face in a flange cup (its idler horn off: a one-arm yoke)
    flipped: bool = False             # lies along the link after its joint, which holds its case (`hand.servo_poses`)
    holes: Dict[int, Tuple[float, ...]] = field(
        default_factory=lambda: {1: HORN_HOLES_DRIVEN, -1: HORN_HOLES_IDLER})   # each arm's four horn holes (`_horn_holes`)
    ways: Dict[int, Tuple[int, int]] = field(default_factory=dict)   # Z face: (axis, sign) of its plug's way (`_plug_way`)

    @property
    def idler_horn(self) -> bool:
        return self.yoke == "u"


def _contour_clear(y: "ServoSpot", s: int, cases: List["ServoSpot"]) -> bool:
    """Whether arm `s` of yoke `y` takes one contour over its screws and the
    centre (Martin, 12/01: four round ways and a centre one were "awkward,
    just make it one large contour"), the screwdriver's way through it clear
    of every case screw's boss of the servos `cases` the same part holds;
    else round ways (a wide way cut into a neighbouring housing's bosses)."""
    Si = np.linalg.inv(y.S_child)
    t = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    # the way's rectangle square to the servo round the arm's heads (library arm_keepout)
    hy = max(abs(6.0 * math.sin(math.radians(a))) for a in y.holes[s]) + CONTOUR_R_MM - 6.0
    hz = max(abs(6.0 * math.cos(math.radians(a))) for a in y.holes[s]) + CONTOUR_R_MM - 6.0
    for c in cases:
        for yy, zz in FAR_HOLES + (NEAR_HOLES if c.flange else ()):
            for side in ((-1,) if c.flange else (1, -1)):
                P = np.array([[side * xx, yy + r * math.cos(a), zz + r * math.sin(a), 1.0]
                              for xx in (11.6, 12.6, 13.6) for r in (0.0, BOSS_R_MM) for a in (t if r else [0.0])])
                Q = (Si @ c.S_parent @ P.T).T
                along = s * Q[:, 0]
                if np.any((along >= CONTOUR_X_MM[0]) & (along <= CONTOUR_X_MM[1]) & (np.abs(Q[:, 1]) <= hy)
                          & (np.abs(Q[:, 2]) <= hz)):
                    return False
    return True


PLUG_WAY_MM = 40.0
"""A plug's way out of its room (library plug_way), where a link's connector
lands on that Z face and buries the room: this far past the room."""


def _plug_way(S: np.ndarray) -> Tuple[int, int]:
    """The way a buried plug's room opens (servo frame S in a link's frame):
    along the face toward the finger's back (the link frame's -y), where the
    cables run; across a face that looks that way, toward the idler horn
    (the socket's nearer edge)."""
    dS = S[:3, :3].T @ np.array([0.0, -1.0, 0.0])
    k, s = max(((k, s) for k in (0, 1) for s in (1, -1)), key=lambda ks: ks[1] * float(dS[ks[0]]))
    return (k, s) if s * float(dS[k]) > 0.3 else (0, -1)


def _servo_frame(a: np.ndarray, v: np.ndarray, origin: np.ndarray, flip: bool) -> np.ndarray:
    a, v = np.asarray(a, float), np.asarray(v, float)
    w = np.cross(a, v)
    s = -1.0 if flip else 1.0
    return T(np.column_stack([s * a, v, s * w]), origin)


def finger_servos(hand: Hand, i: int) -> List[ServoSpot]:
    f = hand.fingers[i]
    fg = dv.finger_geometry(f)
    pose = dv.fk(hand)
    sec = finger_section(hand, i)
    out = []
    for j, jt in enumerate(f.joints):
        a = fg.axes[j]
        M = fg.motors[j].axes                      # (a, v, w), joint j frame
        turned, flipped = fg.poses[j] == "turned", fg.poses[j] == "flipped"
        crossing = crossing_link(f, j)             # a 0 mm link, or a side mount (Martin, 11/04)
        single = abs(float(a[0])) >= SINGLE_ARM_LEAN - 1e-9 and not crossing
        # a one-arm yoke's driven horn faces the part carrying it: the fingertip's way (a flipped servo: the palm's)
        flip = single and (float(a[0]) > 0.0 if flipped else float(a[0]) < 0.0)
        origin = fg.slides_mm[j] * a
        S_joint = _servo_frame(M[:, 0], M[:, 1], origin, flip)       # at joint j, in link j's frame at q = 0
        if j == 0:
            Tpj = pose.pre[i][0].copy()
            Tpj[:3, 3] *= 1e3
            before = ("palm", sec)                 # beyond a cut, that part's own frame is the palm frame at q = 0
        else:
            Tpj = T(None, (float(f.joints[j - 1].length), 0.0, 0.0))
            before = ("link", i, j - 1)
        sgn = dv.joint_sign(hand, i, j) * (-1.0 if flip else 1.0)
        if flipped:
            # its case turns with link j and its horns stay with the link before: that link turns about the servo,
            # back by the joint's angle
            parent, child, S_parent, S_child, sgn = ("link", i, j), before, S_joint, Tpj @ S_joint, -sgn
        else:
            parent, child, S_parent, S_child = before, ("link", i, j), Tpj @ S_joint, S_joint
        lo, hi = (math.degrees(x) for x in dv.joint_limits(hand, i, j))
        rot = tuple(sorted((sgn * lo, sgn * hi)))
        yoke = "crossing" if crossing else ("single" if single else "u")
        sp = ServoSpot(("f", i, j), parent, child, S_child, S_parent, rot, yoke, turned, flip, sgn,
                       flipped=flipped)
        if parent[0] == "link":
            # a servo lying across the finger (its 23 x 34 face toward the palm: a turned bend, a twist) gets a square
            # connector (Martin, 10/24); one whose idler horn is off (a one-arm yoke on its output horn) is held by its
            # idler face in a flange cup, nothing round its horn (10/26)
            sp.across = yoke != "crossing" and abs(float(S_parent[0, 1])) < 0.7
            sp.flange = yoke == "single"
        out.append(sp)
    return out


def hinge_servo(hand: Hand) -> Optional[ServoSpot]:
    if not hand.palm_joints:
        return None
    g = dv.hand_geometry(hand)
    hb = g.hinge_box
    S = _servo_frame(hb.axes[:, 0], hb.axes[:, 1], g.hinge_mm, False)
    sgn = float(np.sign(dv.palm_axis(hand) @ hb.axes[:, 0])) or 1.0
    lo, hi = (math.degrees(x) for x in dv.palm_limits())
    rot = tuple(sorted((sgn * lo, sgn * hi)))
    return ServoSpot(("hinge",), ("palm", -1), ("palm", 0), S, S.copy(), rot, "u", False, False, sgn)


# --------------------------------------------------------------------------
# parts
# --------------------------------------------------------------------------


@dataclass
class Part:
    name: str
    body: Tuple                                # ("palm", k) or ("link", i, j)
    frame: np.ndarray                          # 4x4: the body frame in the palm frame at q = 0 (mm)
    positive: List[str] = field(default_factory=list)
    negative: List[str] = field(default_factory=list)
    relief: List[str] = field(default_factory=list)     # links: what they give way to as they turn, cut before the rounding
    pieces: List[Piece] = field(default_factory=list)   # convex pieces (for the parent's sweep)
    holds: List[ServoSpot] = field(default_factory=list)  # servos whose case it holds
    carries: List[ServoSpot] = field(default_factory=list)  # servos whose horns it holds (two where the next is flipped)
    clip: Optional[str] = None                 # a convex body the part stays inside (its simulator body, grown)
    stops: List[str] = field(default_factory=list)       # links: an abduction stop's tongue, past the clip (`_end_stops`)
    swept_by: Dict[int, List[str]] = field(default_factory=dict)   # palm parts: each finger's sweeps
    kept: List[Tuple[int, str]] = field(default_factory=list)      # palm parts: (finger, pocket walls kept from other fingers)
    tunnels: List[str] = field(default_factory=list)                # screwdrivers' ways in (never through a kept housing)
    face: Optional[np.ndarray] = None                                # palm parts: the face's outline (y, z)
    print_up: Optional[Tuple[float, float, float]] = None            # a fixed way up on the printer (its frame)

    def scad(self) -> str:
        """Five modules: `solid_` (its positive pieces, sharp, within its
        clip), `reliefs_` (what a link gives way to as the joints turn),
        `pieces_` (the solid less its reliefs), `body_` (that rounded as a
        whole: imported from bodies/, made by `render.round_body`) and
        `part_` (the body less everything else it gives way to). A link's
        solid has its inside corners filleted before its reliefs are cut and
        the rest rounded (Martin, 11/02: no sharp edges, fillets where the
        arms join the rest), so the reliefs stay exact and their edges come
        out rounded too; the servos' keep-outs and screw holes are cut after
        it, exact."""
        n = self.name
        solid = "union() {\n        " + ("\n        ".join(self.positive) or "cube(0.001);") + "\n        }"
        if self.clip:
            solid = f"intersection() {{\n    {solid}\n    {self.clip}\n    }}"
        if self.stops:
            solid = "union() {\n    " + solid + "\n    " + "\n    ".join(self.stops) + "\n    }"
        reliefs = "union() {\n    " + "\n    ".join(self.relief) + "\n    }" if self.relief else ""
        pieces = f"difference() {{\n    solid_{n}();\n    reliefs_{n}();\n    }}" if self.relief else f"solid_{n}();"
        neg = "\n    ".join(self.negative + [x for xs in self.swept_by.values() for x in xs] + self.tunnels)
        body = f"difference() {{\n        body_{n}();\n    {neg}\n    }}"
        if self.kept:
            # a servo's housing keeps its walls against other fingers' sweeps (fingers colliding in
            # motion is left to the physics and the policy, as in the simulator), and gives way to
            # everything else: its own finger's sweeps, the cut's hinge, every servo's keep-outs
            keep = []
            for i, walls in self.kept:
                rest = (self.negative + self.swept_by.get(i, [])
                        + (self.swept_by.get(-1, []) if i != -1 else []))
                keep.append(f"difference() {{ intersection() {{ body_{n}(); {walls} }}\n        "
                            + "\n        ".join(rest) + " }")
            body = f"union() {{\n    {body}\n    " + "\n    ".join(keep) + "\n    }"
        return (f"module solid_{n}() {{\n    {solid}\n}}\n"
                f"module reliefs_{n}() {{\n    {reliefs}\n}}\n"
                f"module pieces_{n}() {{\n    {pieces}\n}}\n"
                f"module body_{n}() if (ROUNDED) import(\"bodies/{n}.stl\"); else pieces_{n}();\n"
                f"module part_{n}() {{\n    {body}\n}}\n")


def _bridge_frame(origin: np.ndarray, front: np.ndarray, a: np.ndarray, x_b: float) -> np.ndarray:
    """A U's bridge frame: x along `front` (the way the yoke leaves the
    joint), from `origin` at x_b, y along the joint axis (canonical), z
    across."""
    a = np.asarray(a, float)
    ex = np.asarray(front, float) / np.linalg.norm(front)
    ay = a - ex * float(a @ ex)
    ay /= np.linalg.norm(ay)
    return T(np.column_stack([ex, ay, np.cross(ex, ay)]), np.asarray(origin, float) + x_b * ex)


FACE_PLATE_MIN_MM = 3.0
"""A U's face is closed by a flat plate wherever its servo's case, swept over
the joint's range, keeps at least this far from the bridge along that face
(Martin, 11/02: no large openings in a link's face; a turned servo's U runs
on 21.4 mm to clear its case's back corner, which swings forward on the
back of the finger only, and left an 11 mm window on both faces)."""


def _plug_boxes() -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """The room a plug and its cable's bend take on each of a servo's Z faces
    (servo frame): every servo is daisy-chained, a cable in each socket
    (Martin, 12/02: "both ports on every motor must be accessible")."""
    (x0, x1), (y0, y1), out = PLUG
    return [((x0, y0, CASE_Z), (x1, y1, CASE_Z + out)), ((x0, y0, -CASE_Z - out), (x1, y1, -CASE_Z))]


def _case_edge_points(step: float = 0.25) -> np.ndarray:
    """Points along the edges of a servo's case and its two plugs (its
    servo's frame), `step` apart: over a convex piece cut by a plane, a
    linear function is largest at a corner or where an edge crosses the
    plane."""
    pts = []
    for lo, hi in [((-11.5, -9.5, -CASE_Z), (11.5, 24.5, CASE_Z))] + _plug_boxes():
        C = np.array([[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)])
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:
                    n = max(2, int(math.ceil(float(np.linalg.norm(C[b] - C[a])) / step)) + 1)
                    pts.append(C[a] + np.linspace(0.0, 1.0, n)[:, None] * (C[b] - C[a]))
    return np.concatenate(pts)


def _face_plates(sp: "ServoSpot", B: np.ndarray, a_lo: float, a_hi: float) -> List[Piece]:
    """A U's face plates (`FACE_PLATE_MIN_MM`): on each face of the U (its
    bridge frame B's z = +/-BRIDGE_HALF_MM) along which the servo's case and
    plug, swept over the joint's range, keep away from the bridge, a 2 mm
    plate flush with the arms' and bridge's faces, from the sweep (and a
    case's clearance) to the bridge, across the arms."""
    P = _case_edge_points()
    Bi = np.linalg.inv(B) @ sp.S_child
    lo, hi = sp.rot_deg
    swept = []
    for q in np.arange(lo, hi + 0.5, 1.0):
        c, s = math.cos(math.radians(-q)), math.sin(math.radians(-q))
        M = Bi @ np.array([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]])
        swept.append(P @ M[:3, :3].T + M[:3, 3])
    Q = np.concatenate(swept)
    out: List[Piece] = []
    Bm = mm(B)
    for side in (1.0, -1.0):
        band = Q[side * Q[:, 2] >= BRIDGE_HALF_MM - WALL - CASE_CLEAR]
        x0 = (float(band[:, 0].max()) if len(band) else -1e9) + CASE_CLEAR
        x0 = max(x0, float(Bi[0, 3]) + ARM_R_MM)          # never nearer the axis than the arms' discs reach
        if -x0 < FACE_PLATE_MIN_MM:
            continue
        z0, z1 = sorted((side * (BRIDGE_HALF_MM - WALL), side * BRIDGE_HALF_MM))
        out.append(lambda g, x0=x0, z0=z0, z1=z1: (
            f"{Bm} box_lh([{x0:.3f} - ({g}), {a_lo:.3f} - ({g}), {z0:.3f} - ({g})], "
            f"[{REACH_MM:.3f} + ({g}), {a_hi:.3f} + ({g}), {z1:.3f} + ({g})]);"))
    return out


def _yoke_pieces(sp: ServoSpot, a: np.ndarray, front: np.ndarray, x_b: float) -> Tuple[List[Piece], Piece]:
    """The yoke's convex pieces in the child's frame, and the piece the rest
    of the part joins to (the bridge, or the one arm). A U's bridge lies
    `x_b` along `front` from the joint, past the case's swing."""
    S = mm(sp.S_child)
    if sp.yoke == "u":
        B = _bridge_frame(sp.S_child[:3, 3], front, a, x_b)
        a_lo, a_hi = -(ARM_X0 + ARM_MM), ARM_X0 + ARM_MM       # the arms' outer faces along the axis
        Bm = mm(B)

        def bridge(g: str, Bm=Bm, a_lo=a_lo, a_hi=a_hi) -> str:
            return (f"{Bm} box_lh([-({g}), {a_lo:.3f} - ({g}), {-BRIDGE_HALF_MM:.3f} - ({g})], "
                    f"[{WALL:.3f} + ({g}), {a_hi:.3f} + ({g}), {BRIDGE_HALF_MM:.3f} + ({g})]);")

        def arm(s: int) -> Piece:
            return lambda g: (f"hull() {{ {S} arm_disc({s}, {g}); intersection() {{ {bridge(g)} {S} arm_slab({s}, {g}); }} }}")

        return [arm(1), arm(-1), bridge] + _face_plates(sp, B, a_lo, a_hi), bridge
    if sp.yoke == "single":
        arm1: Piece = lambda g: f"{S} arm_disc(1, {g});"
        return [arm1], arm1
    # crossing: one plate on the near (driven) horn, as thick as the gap to the next case
    raise ValueError("crossing yokes are built with their next housing")


def _horn_pieces(sp: ServoSpot) -> List[Piece]:
    """The horns and their centre screws, fixed to the child."""
    S = mm(sp.S_child)
    out: List[Piece] = [lambda g: f"{S} cyl_x(HORN_R + ({g}), DRIVEN_X[0], HEAD_X + ({g}));"]
    if sp.idler_horn:
        out.append(lambda g: f"{S} cyl_x(HORN_R + ({g}), -HEAD_X - ({g}), IDLER_X[1]);")
    return out


def _case_pieces(S_in_body: np.ndarray, idler_horn: bool = True) -> List[Piece]:
    """A servo's case, the plugs in its two sockets and, with the idler horn
    off, the idler stub: convex, in the body holding it."""
    S = mm(S_in_body)
    pieces: List[Piece] = [lambda g: f"{S} case_box({g});"]
    pieces += [lambda g, lo=lo, hi=hi: (f"{S} box_lh([{lo[0]} - ({g}), {lo[1]} - ({g}), {lo[2]} - ({g})], "
                                        f"[{hi[0]} + ({g}), {hi[1]} + ({g}), {hi[2]} + ({g})]);")
               for lo, hi in _plug_boxes()]
    if not idler_horn:
        pieces.append(lambda g: f"{S} cyl_x(STUB_R + ({g}), STUB_X - ({g}), 0);")
    return pieces


def _hole_clear(S_yoke: np.ndarray, s: int, a: float, cases: List["ServoSpot"], swung=()) -> bool:
    """Whether arm `s`'s horn hole at `a` degrees (the yoke's servo frame
    S_yoke, in the part's frame) is clear: it and its screwdriver's way, 0.8
    mm round, clear of the connector windows and plugs of the servos
    `cases`; its screw head clear of where the next link's bridge swings
    past as each servo of `swung` turns ((servo, its bridge's distance from
    its axis): a crossing's plate is a wall of the next servo's housing, cut
    back there)."""
    r = 2.0 + ROUND_MM
    ring = [(0.0, 0.0)] + [(rr * math.cos(f), rr * math.sin(f)) for rr in (r / 2.0, r)
                           for f in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)]

    def points(x_out: float) -> np.ndarray:
        xs = s * np.arange(ARM_X0, ARM_X0 + ARM_MM + x_out + 1e-9, 1.0)
        return np.array([[x, 6.0 * math.sin(math.radians(a)) + dy, 6.0 * math.cos(math.radians(a)) + dz, 1.0]
                         for x in xs for dy, dz in ring])

    P = points(SCREWDRIVER_MM)
    (x0, x1), (y0, y1), out = PLUG
    for c in cases:
        Q = (inv(c.S_parent) @ S_yoke @ P.T).T
        inside = (Q[:, 0] > x0) & (Q[:, 0] < x1) & (Q[:, 1] > y0) & (Q[:, 1] < y1)
        z = Q[:, 2]
        boxes = [WINDOW_Z, (-WINDOW_Z[1], -WINDOW_Z[0]), (CASE_Z, CASE_Z + out), (-CASE_Z - out, -CASE_Z)]
        if np.any(inside & np.any([(z > lo) & (z < hi) for lo, hi in boxes], axis=0)):
            return False
    P = points(0.0)
    for c, x_b in swung:
        Q = inv(c.S_parent) @ S_yoke @ P.T
        for th in np.radians(np.arange(c.rot_deg[0], c.rot_deg[1] + 1e-9, 2.0)):
            y, z = Q[1] * math.cos(th) + Q[2] * math.sin(th), -Q[1] * math.sin(th) + Q[2] * math.cos(th)
            if np.any((y <= -(x_b - PART_CLEAR)) & (y >= -(x_b + YOKE_REACH_MM)) & (np.abs(z) <= BRIDGE_HALF_MM + PART_CLEAR)):
                return False
    return True


def _pocket_round(S: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Tuple[int, float]:
    """Which of a pocket's box's axes (lo, hi in its servo's frame S, in the
    palm) stands square to the face, and how much its edges along it are
    rounded (`INSIDE_ROUND_MM`, less on a thin box); (-1, 0) for a tilted
    servo's box, which stays sharp."""
    k = int(np.argmax(np.abs(S[0, :3])))
    if abs(float(S[0, k])) < 0.999:
        return -1, 0.0
    return k, min([INSIDE_ROUND_MM] + [0.5 * float(hi[i] - lo[i]) - 0.01 for i in range(3) if i != k])


def _pocket_box(S: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> str:
    """A pocket's box, its edges square to the face rounded (`_pocket_round`)."""
    k, r = _pocket_round(S, lo, hi)
    if k < 0:
        return f"box_lh({v3(lo)}, {v3(hi)});"
    return f"box_round({v3(lo)}, {v3(hi)}, {k}, {r:.3f});"


def _clip_body(f, j: int) -> str:
    """Link j's simulator body grown by `CLIP_MM`, as a convex OpenSCAD body:
    the link's box, or the fingertip's hull (its capsule and yoke)."""
    fg = dv.finger_geometry(f)
    if j < len(f.joints) - 1:
        b = fg.links[j].grown(CLIP_MM)
        lo, hi = b.centre - b.half, b.centre + b.half
        return f"box_lh({v3(lo)}, {v3(hi)});"
    pts = fg.tip_hull.points          # the simulator's own points (its capsule is a 12-sided polygon)
    return f"minkowski() {{ hull_pts({_pts(pts)}); sphere(r = {CLIP_MM}, $fn = 16); }}"


def along_only(eS: np.ndarray) -> bool:
    """A finger leaving its base servo along the servo's axis (a twist)."""
    return bool(abs(float(eS[0])) > max(abs(float(eS[1])), abs(float(eS[2]))))


def build_design(hand: Hand) -> "Design":
    return Design(hand)


class Design:
    """Every part of `hand`, its servos and screws."""

    def __init__(self, hand: Hand, more_tubes: Optional[set] = None, tpu_tips: bool = False):
        self.hand = hand
        self.more_tubes = set(more_tubes or ())     # links whose cradle gets a tube to each face it can take
        # fingertips: hard plastic, whole, the simulator's 28 mm (Martin, 12/02: "default to hard plastic for now");
        # `tpu_tips`: a core under a printed TPU cover (`f<i>_cover`) instead, an option in the viewer
        self.tpu_tips = tpu_tips
        self.tubes: Dict[Tuple[int, int], np.ndarray] = {}    # each link's connector: its 8 corners (link frame)
        self.reach: Dict[Tuple[int, int], List[np.ndarray]] = {}   # and where its gussets may reach (the same, moved)
        self.servos: Dict[Tuple, ServoSpot] = {}
        self.parts: Dict[Tuple, Part] = {}
        self.entry: Dict[Tuple, int] = {}         # a palm-held servo's way in: from its front (-1) or its back (+1)
        self.tunnelled: List[Tuple] = []          # servos whose case screws are reached through a tunnel (`_screw_ways`)
        self.angled: Dict[Tuple, float] = {}      # servos whose case screws are driven at an angle (degrees; `_screw_ways`)
        self.notes: List[str] = []                # what the design had to give up (the checks report them)
        self.board: Optional[Dict] = None         # where the board lies on the palm's back (`_board_spot`), or None
        pose = dv.fk(hand)
        for i, f in enumerate(hand.fingers):
            for sp in finger_servos(hand, i):
                self.servos[sp.key] = sp
            for j in range(len(f.joints)):
                Tl = pose.links[i][j].copy()
                Tl[:3, 3] *= 1e3
                self.parts[("link", i, j)] = Part(f"f{i}_l{j}" if j < len(f.joints) - 1 else f"f{i}_tip",
                                                  ("link", i, j), Tl)
            # with `tpu_tips`, a TPU cover over the fingertip's core (Martin, 12/02: "can you make a version using
            # tpu"): rides on the fingertip, printed open end down
            if tpu_tips:
                self.parts[("cover", i)] = Part(f"f{i}_cover", ("link", i, len(f.joints) - 1), Tl,
                                                print_up=(1.0, 0.0, 0.0))
        self.parts[("palm", -1)] = Part("palm", ("palm", -1), np.eye(4))
        self.extras: List[Part] = []          # parts fixed to the main palm (the bay: later)
        h = hinge_servo(hand)
        if h is not None:
            self.servos[h.key] = h
            self.parts[("palm", 0)] = Part("palm_beyond", ("palm", 0), np.eye(4))
        for sp in self.servos.values():
            self.parts[sp.parent].holds.append(sp)
            self.parts[sp.child].carries.append(sp)
        for i, f in enumerate(hand.fingers):
            for j in range(len(f.joints)):
                self._link(i, j)
        self._palm(-1)
        if h is not None:
            self._palm(0)
        self._end_stops()
        self._sweeps()
        for i, f in enumerate(hand.fingers if tpu_tips else []):
            # a fingertip's cover gives way where its fingertip does to what sits in it or turns past it: the
            # cases (and plugs) of the servos the fingertip holds, and its reliefs (a servo set at a slant can
            # reach past the core, into the cot's room)
            tip, cov = self.parts[("link", i, len(f.joints) - 1)], self.parts[("cover", i)]
            cov.negative += [pc("CASE_CLEAR") for h in tip.holds for pc in _case_pieces(h.S_parent, h.idler_horn)]
            cov.negative += tip.relief

    # ---------------------------------------------------------------- links

    def _link(self, i: int, j: int) -> None:
        """Link j: at its joint the yoke on servo j's horns (a U, one arm, or a
        crossing's plate) or, where servo j is flipped, its case in a cradle;
        at the next joint servo j + 1's case in a cradle or, where that one is
        flipped, a yoke on its horns; a connector from one end's face to the
        other's, with gussets in the L pieces' inside corners. The fingertip:
        its yoke or cradle flared to a 28 mm cylinder ending in a dome."""
        f = self.hand.fingers[i]
        fg = dv.finger_geometry(f)
        part = self.parts[("link", i, j)]
        sp = self.servos[("f", i, j)]
        a = fg.axes[j]
        last = j == len(f.joints) - 1
        nxt = None if last else self.servos[("f", i, j + 1)]
        X = np.array([1.0, 0.0, 0.0])
        yokes: List[Tuple[ServoSpot, np.ndarray, np.ndarray]] = []    # (servo, its axis, the way its yoke leaves it)
        cases: List[ServoSpot] = []                                  # servos whose case this link holds
        if sp.yoke == "crossing":
            # the plate on servo j's near horn, as far as the next servo's case
            S = mm(sp.S_child)
            Sn = mm(nxt.S_parent)
            gap = self._crossing_gap(sp, nxt)
            plate: Piece = lambda g, S=S, Sn=Sn, gap=gap: (
                f"hull() {{ {S} cyl_x(ARM_R + ({g}), ARM_X0 - ({g}), {gap:.3f} + ({g})); {Sn} housing_box({g}); }}")
            pieces = [plate]
            near = None
        elif sp.flipped:
            cases.append(sp)
            near = ("case", sp)
            pieces = []
        else:
            yokes.append((sp, a, X))
            near = ("yoke", sp, a, X)
            pieces = []
        far = None
        if nxt is not None and sp.yoke != "crossing":
            if nxt.flipped:
                far = ("yoke", nxt, fg.axes[j + 1], -X)
                yokes.append((nxt, fg.axes[j + 1], -X))
            else:
                far = ("case", nxt)
                cases.append(nxt)
        elif nxt is not None:
            cases.append(nxt)
        # each end's pieces and the face a connector meets
        ends = []
        for e in (near, far):
            if e is None:
                ends.append(None)
            elif e[0] == "yoke":
                _, y, ax, front = e
                x_b = mt.swept_front_mm(ax, y.turned) + CASE_CLEAR
                yp, jp = _yoke_pieces(y, ax, front, x_b)
                A, sa = self._yoke_face(y, ax, front)
                ends.append({"kind": "yoke", "sp": y, "axis": ax, "front": front, "pieces": yp, "joint": jp,
                             "face": A, "size": sa, "reach": REACH_MM if y.yoke == "u" else 0.0})
            else:
                c = e[1]
                Sc = mm(c.S_parent)
                if c.flange:
                    cradle: Piece = lambda g, Sc=Sc: f"{Sc} flange_cup({g});"
                else:
                    cradle = lambda g, Sc=Sc: f"{Sc} cradle_socket({g});"
                ends.append({"kind": "case", "sp": c, "pieces": [cradle], "joint": cradle, "reach": REACH_MM})
        for e in ends:
            if e is not None:
                pieces += e["pieces"]
        if last:
            e = ends[0]
            tip = fg.tip
            p1, r = tip.p1, tip.radius
            # the fingertip only ahead of the yoke or the case (behind it, round the servo, it would be cut away
            # anyway; the part before it should not give way to it)
            if e["kind"] == "case":
                x_cut = float((sp.S_parent @ np.array([0.0, HOUSING_MM[1], 0.0, 1.0]))[0])
            elif sp.yoke == "u":
                x_cut = mt.swept_front_mm(a, sp.turned) + CASE_CLEAR
            else:
                th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
                disc = np.array([[x, 9.5 * math.cos(t), 9.5 * math.sin(t)] for x in (ARM_X0, ARM_X0 + ARM_MM) for t in th])
                x_cut = float((disc @ sp.S_child[:3, :3].T + sp.S_child[:3, 3])[:, 0].min())
            # the same on every finger (Martin, 11/02: a cylinder ending in a dome whatever the link's length, as on
            # D'Claw; it was the hull of the yoke and the ball, which slanted more steeply the shorter the link): from
            # where the yoke starts, a flare to the simulator's 28 mm cylinder (Martin, 11/03; 33 until then), which
            # runs on to the dome; the flare runs on 1.2 mm into the cylinder, so they overlap (the floors leave room
            # for both)
            # the printed core is the simulator's tip less the cot over it (`TIP_COVER_MM`): the cot's outside is
            # what touches, at the simulator's 28 mm
            if self.tpu_tips:
                r = r - TIP_COVER_MM
            a1 = float(p1[0])
            x_f = max(x_cut, min(x_cut + mt.TIP_FLARE_MM, a1))
            a1 = max(a1, x_f + 0.01)
            flare: Piece = lambda g, jp=e["joint"], x_f=x_f, r=r: (
                f"hull() {{ {jp(g)} cyl_x({r:.3f} + ({g}), {x_f:.3f}, {x_f + REACH_MM:.3f}, $fn = 64); }}")
            rod: Piece = lambda g, x_f=x_f, a1=a1, r=r: (
                f"intersection() {{ hull() {{ cyl_x({r:.3f} + ({g}), {x_f:.3f} - ({g}), {a1:.3f}, $fn = 64); "
                f"translate([{a1:.3f}, 0, 0]) sphere(r = {r:.3f} + ({g}), $fn = 64); }} "
                f"translate([{x_f:.3f} - ({g}), -100, -100]) cube([300, 200, 200]); }}")
            pieces = pieces + [flare, rod]
        elif far is not None:
            # a bracket frame: a connector from the near end's whole face (a bridge's, a single arm's horn face, a
            # cradle's) to the far end's (`_connector`)
            n0, n1 = ends
            if n0["kind"] == "case":
                n0["face"], n0["size"], n0["side"] = self._tube_end(n0["sp"], self._end_centre(n1))
            if n1["kind"] == "case":
                n1["face"], n1["size"], n1["side"] = self._tube_end(n1["sp"], n0["face"][:3, 3])
            square = any(e["kind"] == "case" and e["sp"].across for e in ends)
            # a single arm's face leads: a quarter-turned connector's block then stands out from the arm, along its
            # servo's axis, never round the front of that servo's case (the part holding the case gives way to it)
            arm = [e for e in ends if e["kind"] == "yoke" and e["sp"].yoke == "single"]
            lead, other = (n1, n0) if arm and arm[0] is n1 and len(arm) == 1 else (n0, n1)
            A, sa, B, sb = self._connector(lead["face"], lead["size"], other["face"], other["size"], square=square)
            self.tubes[(i, j)] = np.array([(F @ np.array([0.0, sy * sz_[0] / 2.0, sz * sz_[1] / 2.0, 1.0]))[:3]
                                           for F, sz_ in ((A, sa), (B, sb)) for sy in (-1, 1) for sz in (-1, 1)])
            for e in ends:
                if e["kind"] == "case" and e["side"] in (1, -1):
                    # the tube lands on that Z face, over its socket: the plug's room opens through the tube
                    e["sp"].ways[e["side"]] = _plug_way(e["sp"].S_parent)
            # its ends reach into a bridge and a cradle (a single arm's face stays on its horn's face: nothing round
            # a horn)
            ea, eb = lead["reach"], other["reach"]
            cut = self._block_chamfer(A, sa, B, sb, other) if other["kind"] == "case" else None
            if cut is None:
                tube: Piece = lambda g, A=A, B=B, sa=sa, sb=sb, ea=ea, eb=eb: (
                    f"tube({_mat(A)}, {list(sa)}, {_mat(B)}, {list(sb)}, {g}, {ea}, {eb});")
                tubes = [tube]
            else:
                # a block wider than the cradle's face: it ends in a 45-degree chamfer down to that face (Martin,
                # 11/02: a step there should be "a gradual chamfer or fillet or some slant"); two convex pieces,
                # reaching into each other
                B1, Bc, sc = cut
                block: Piece = lambda g, A=A, B1=B1, sa=sa, ea=ea: (
                    f"tube({_mat(A)}, {list(sa)}, {_mat(B1)}, {list(sa)}, {g}, {ea}, {REACH_MM});")
                chamfer: Piece = lambda g, B1=B1, Bc=Bc, sa=sa, sc=sc, eb=eb: (
                    f"tube({_mat(B1)}, {list(sa)}, {_mat(Bc)}, {list(sc)}, {g}, {REACH_MM}, {eb});")
                tube = lambda g, block=block, chamfer=chamfer: f"union() {{ {block(g)} {chamfer(g)} }}"
                tubes = [block, chamfer]
            extra: List[Piece] = []
            if ("link", i, j) in self.more_tubes:
                # this link came out in pieces (something turns through its tube): a tube to every face of a cradle
                for k, e in enumerate(ends):
                    if e["kind"] != "case":
                        continue
                    o = ends[1 - k]
                    for Bx, sbx, fx in self._tube_ends(e["sp"]):
                        if fx != e["side"]:
                            Ax, sax, Bx, sbx = self._connector(o["face"], o["size"], Bx, sbx, square=square)
                            extra.append(lambda g, A=Ax, B=Bx, sa=sax, sb=sbx, ea=o["reach"]:
                                         f"tube({_mat(A)}, {list(sa)}, {_mat(B)}, {list(sb)}, {g}, {ea}, {REACH_MM});")

            def along(o: Piece, v: np.ndarray) -> Piece:
                """The connector and its copy moved `GUSSET_MM` along v: where a gusset may stand on it."""
                sh = mm(T(None, tuple(float(c) for c in v * GUSSET_MM)))
                self.reach.setdefault((i, j), []).append(self.tubes[(i, j)] + v * GUSSET_MM)
                return lambda g: f"hull() {{ {o(g)} {sh} {o(g)} }}"

            def behind(F: np.ndarray, size, v: np.ndarray) -> Piece:
                """The connector's end face (frame F, its y-z plane) and its copy moved a gusset's legs along v:
                where a U's gussets may stand, so none reaches past that face. Beside a bridge as tall as the
                connector's end there is no corner to fill (Martin, 11/02: they stood a millimetre proud of the
                arms, a step at each end). It runs on into the connector by `GUSSET_ROUND_MM`, where the
                round at a gusset's end may run on along the connector's face."""
                P = [(F @ np.array([0.0, sy * size[0] / 2.0, sz * size[1] / 2.0, 1.0]))[:3] for sy in (-1, 1) for sz in (-1, 1)]
                P = np.array(P + [p + v * (GUSSET_MM + 2.0 * REACH_MM) for p in P] + [p - v * GUSSET_ROUND_MM for p in P])
                # the palm's pocket round a base link still takes the whole connector moved back (as before): a
                # bound on where these gussets reach, and the palm unchanged by them
                self.reach.setdefault((i, j), []).append(self.tubes[(i, j)] + v * GUSSET_MM)
                return lambda g, P=_pts(P): f"hull_pts({P}, {g});"

            # gussets in the L pieces' inside corners (Martin, 10/26), each kept to where the connector is (none
            # round a flange cup: lying along the servo's sides with nothing to hold, they only read as ears; 10/28)
            gussets: List[Piece] = []
            for e in ends:
                if e["kind"] == "case":
                    c, side = e["sp"], e["side"]
                    if not c.flange and side in (1, -1):
                        Sc = mm(c.S_parent)
                        on = along(tube, -side * c.S_parent[:3, 2])        # from the side it lands on, into the socket
                        gussets += [lambda g, on=on, Sc=Sc, f=side, s=s: (
                            f"intersection() {{ {Sc} socket_gusset({f}, {s}, GUSSET, {g}); {on(g)} }}") for s in (1, -1)]
                elif e["sp"].yoke == "u":
                    F, size = (A, sa) if e is lead else (B, sb)
                    gussets += self._arm_gussets(e["sp"], e["axis"], behind(F, size, -e["face"][:3, 0]), e["front"],
                                                 (F, size))
                else:
                    # a single arm and its connector are one plate: the arm takes in the connector's footprint in
                    # its own layer, so where the connector leaves the horn's face at a slant they still meet
                    # through the arm's whole thickness (not a sliver the body's rounding would take away)
                    S0 = mm(e["sp"].S_child)
                    arm1 = e["pieces"][0]
                    merged: Piece = lambda g, arm1=arm1, S0=S0: (
                        f"hull() {{ {arm1(g)} intersection() {{ {tube(g)} {S0} arm_slab(1, {g}); }} }}")
                    pieces = [merged if q is arm1 else q for q in pieces]
            pieces = pieces + tubes + gussets + extra
        part.pieces = pieces
        part.positive = [p("0") for p in pieces]
        part.clip = _clip_body(f, j)
        if last and self.tpu_tips:
            # the TPU cover: the gel cot's place, the simulator's fingertip outside, the core inside (`COVER_FIT`),
            # from where the fingertip narrows to its yoke; the part before the joint gives way to it (or the cot)
            R = r + TIP_COVER_MM
            cover: Piece = lambda g, R=R, x_f=x_f, a1=a1: (
                f"intersection() {{ hull() {{ cyl_x({R:.3f} + ({g}), {x_f:.3f} - ({g}), {a1:.3f}, $fn = 96); "
                f"translate([{a1:.3f}, 0, 0]) sphere(r = {R:.3f} + ({g}), $fn = 96); }} "
                f"translate([{x_f:.3f} - ({g}), -100, -100]) cube([300, 200, 200]); }}")
            cov = self.parts[("cover", i)]
            cov.pieces, cov.positive = [cover], [cover("0")]
            cov.negative = [f"hull() {{ cyl_x({r:.3f} + COVER_FIT, {x_f - 1.0:.3f}, {a1:.3f}, $fn = 96); "
                            f"translate([{a1:.3f}, 0, 0]) sphere(r = {r:.3f} + COVER_FIT, $fn = 96); }}"]
            part.pieces = part.pieces + [cover]
        # what this part leaves empty: the horns of the servos it carries and their yokes' screws, the keep-outs of
        # the servos it holds
        for y, _, _ in yokes + ([(sp, a, X)] if sp.yoke == "crossing" else []):
            S = mm(y.S_child)
            part.negative.append(f"{S} cyl_x(HORN_R + CASE_CLEAR, DRIVEN_X[0] - FIT, DRIVEN_X[1]);")
            if y.idler_horn:
                part.negative.append(f"{S} cyl_x(HORN_R + CASE_CLEAR, IDLER_X[0], -(DRIVEN_X[0] - FIT));")
            # a crossing's plate is the next servo's housing's wall: the next link's bridge swings past its corner
            swung = ([(nxt, mt.swept_front_mm(fg.axes[j + 1], nxt.turned) + CASE_CLEAR)]
                     if y.yoke == "crossing" and nxt.yoke == "u" else [])
            self._horn_holes(y, cases, swung)
            # (a fingertip keeps round ways: on a twist the way runs out through its whole length and its dome, where
            # one contour opened a 12.8 mm hole under the gel cot, the dome 1.5 mm shorter; 12/01)
            tip = j == len(self.hand.fingers[i].joints) - 1
            part.negative += [f"{S} arm_keepout({s}, {list(y.holes[s])}, "
                              f"{str(not tip and _contour_clear(y, s, cases)).lower()});"
                              for s in ((1, -1) if y.yoke == "u" else (1,))]
        for c in cases:
            Sc = mm(c.S_parent)
            part.tunnels.append(f"{Sc} case_screw_tunnels(40, {str(c.flange).lower()});")
            if c.flange:
                part.negative.append(f"{Sc} flange_keepout();")
            else:
                ch = 80 if c.yoke == "crossing" else CRADLE_CHANNEL_MM
                part.negative.append(f"{Sc} housing_keepout({str(c.yoke != 'u').lower()}, {ch});")
            part.negative += [f"{Sc} plug_way({face}, {k}, {s}, {PLUG_WAY_MM});" for face, (k, s) in c.ways.items()]

    @staticmethod
    def _horn_holes(y: ServoSpot, cases: List[ServoSpot], swung=()) -> None:
        """Each arm of y's yoke takes four of its horn's eight holes: the
        usual four where they are clear (`_hole_clear`), else the other
        square of four, else the clear four most like the usual, spread round
        the horn (no gap over 135 degrees) (Martin, 11/02: a hole cut open
        by a cable's window, on a single arm)."""
        for s in ((1, -1) if y.yoke == "u" else (1,)):
            usual = y.holes[s]
            ok = [a for a in range(0, 360, 45) if _hole_clear(y.S_child, s, float(a), cases, swung)]
            if all(int(a) in ok for a in usual):
                continue
            best = None
            for four in itertools.combinations(ok, 4):
                gaps = [(four[(k + 1) % 4] - four[k]) % 360 for k in range(4)]
                if max(gaps) <= 135:
                    rank = (max(gaps), -len(set(four) & {int(a) for a in usual}), four)
                    best = rank if best is None or rank < best else best
            if best is not None:
                y.holes[s] = tuple(float(a) for a in best[2])

    @staticmethod
    def _end_centre(e: dict) -> np.ndarray:
        """Where a link's end is (its face's centre; a cradle's servo's back)."""
        if "face" in e:
            return e["face"][:3, 3]
        return (e["sp"].S_parent @ np.array([0.0, HOUSING_MM[1], 0.0, 1.0]))[:3]

    @staticmethod
    def _arm_gussets(sp: ServoSpot, a: np.ndarray, on: Piece, front: np.ndarray, face=None) -> List[Piece]:
        """A U's gussets: in each arm's layer, the corners between the arm's
        edges and the connector's back face, where the connector is wider
        than the bridge (`on`: where they may stand; `face`: the connector's
        end there, its frame and size). Outboard of the case, so they turn
        clear of the part holding the servo. Each is one piece with its
        arm's disc (their hull), so its face runs on from the disc at a
        tangent: a 45-degree face met the disc's round end in a notch
        (Martin, 11/02); where it stops at the connector's edge, that corner
        is rounded (`GUSSET_ROUND_MM`)."""
        x_b = mt.swept_front_mm(a, sp.turned) + CASE_CLEAR
        B = _bridge_frame(sp.S_child[:3, 3], front, a, x_b)
        S = mm(sp.S_child)
        s_pos = -1.0 if sp.flip else 1.0
        a_lo, a_hi = -(ARM_X0 + ARM_MM), ARM_X0 + ARM_MM
        x0, L, h, R = WALL - REACH_MM, GUSSET_MM, BRIDGE_HALF_MM, REACH_MM
        if face is not None:
            # the connector's end in the bridge's frame (the same axes): how far out it reaches either side
            c = (np.linalg.inv(B) @ face[0][:, 3])[:3]
            reach_out = {1.0: c[2] + face[1][1] / 2.0, -1.0: face[1][1] / 2.0 - c[2]}
        out: List[Piece] = []
        for (y0, y1), s in (((a_lo, -ARM_X0), int(-s_pos)), ((ARM_X0, a_hi), int(s_pos))):   # s: that arm in S
            for zs in (1.0, -1.0):
                # the triangle (x along the link, w out from the bridge's middle), reaching REACH back into the
                # arm and the connector (one solid with both): its corner, its leg along the arm, its leg up
                # the connector's back face
                prof = [(x0 + R, h - R), (x0 - L - R, h - R), (x0 + R, h + L + R)]
                W = reach_out[zs] if face is not None else h + L + R
                if h - R < W < h + L + R:
                    # it stops at the connector's edge (w = W): there its face meets the connector's at an
                    # angle, rounded by an arc tangent to both (135 degrees inside: the arc's ends lie
                    # 0.414 r from the corner), which may run on along the connector's face past the
                    # bridge (inside the connector, a block as wide there as at its end)
                    xv = x0 - L - R + (W - (h - R))
                    r = min(GUSSET_ROUND_MM, 3.4 * (W - h + R))
                    cx, cw = xv + 0.4142 * r, W - r
                    arc = [(cx + r * math.cos(t), cw + r * math.sin(t)) for t in np.linspace(0.75 * math.pi, 0.5 * math.pi, 13)]
                    prof = prof[:2] + (arc if r > 0.5 else [(xv, W)]) + ([(x0 + R, W)] if cx < x0 + R else [])
                pts = [(B @ np.array([x, y, zs * w, 1.0]))[:3] for x, w in prof for y in (y0, y1)]
                out.append(lambda g, pts=_pts(pts), on=on, s=s: (
                    f"hull() {{ {S} arm_disc({s}, {g}); intersection() {{ hull_pts({pts}, {g}); {on(g)} }} }}"))
        return out

    @staticmethod
    def _block_chamfer(A: np.ndarray, sa, B: np.ndarray, sb, end: dict):
        """Where a block connector (`_connector`: one size from end to end) is
        wider than the cradle face it lands on (`end`), where it stops at
        full size and how it ends: (its frame there, the end's frame and
        size: the block's section within that face), a 45-degree chamfer as
        long as the widest step it replaces. None where there is no step
        (a millimetre or less) or the connector is not a block."""
        if tuple(sa) != tuple(sb):
            return None
        F, size = end["face"], end["size"]
        C = np.array([(F @ np.array([0.0, sy * size[0] / 2.0, sz * size[1] / 2.0, 1.0]))[:3] for sy in (-1, 1) for sz in (-1, 1)])
        loc = (C - B[:3, 3]) @ B[:3, :3]
        y0, y1 = max(-sa[0] / 2.0, loc[:, 1].min()), min(sa[0] / 2.0, loc[:, 1].max())
        z0, z1 = max(-sa[1] / 2.0, loc[:, 2].min()), min(sa[1] / 2.0, loc[:, 2].max())
        c = max(y0 + sa[0] / 2.0, sa[0] / 2.0 - y1, z0 + sa[1] / 2.0, sa[1] / 2.0 - z1)
        length = float((B[:3, 3] - A[:3, 3]) @ A[:3, 0])
        if c <= 1.0 or y1 - y0 < 2.0 or z1 - z0 < 2.0 or length - c < 2.0 * REACH_MM:
            return None
        return B @ T(None, (-c, 0.0, 0.0)), B @ T(None, (0.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)), (y1 - y0, z1 - z0)

    @staticmethod
    def _connector(A: np.ndarray, sa, B: np.ndarray, sb, square: bool = False) -> Tuple[
            np.ndarray, Tuple[float, float], np.ndarray, Tuple[float, float]]:
        """The two rectangles a link's connector joins (frames with the
        rectangle in their y-z plane, and sizes). Where the cradle face is
        turned a quarter turn against the bridge's (a spread and a bend at
        one knuckle), a hull between them twists: then the connector is a
        straight block in the bridge's frame, wide enough for both faces,
        from the bridge to the cradle face's far edge (Martin, 10/24: work
        in right angles there). `square`: a block whatever the faces (a
        servo lying across the finger)."""
        if not square and abs(float(B[:3, 1] @ A[:3, 1])) >= 0.5:
            return A, tuple(sa), B, tuple(sb)
        cb = np.array([B @ np.array([0.0, sy * sb[0] / 2.0, sz * sb[1] / 2.0, 1.0]) for sy in (-1, 1) for sz in (-1, 1)])
        loc = (cb[:, :3] - A[:3, 3]) @ A[:3, :3]
        ys = np.concatenate([loc[:, 1], [-sa[0] / 2.0, sa[0] / 2.0]])
        zs = np.concatenate([loc[:, 2], [-sa[1] / 2.0, sa[1] / 2.0]])
        yc, zc = (ys.min() + ys.max()) / 2.0, (zs.min() + zs.max()) / 2.0
        size = (float(ys.max() - ys.min()), float(zs.max() - zs.min()))
        x_end = max(float(loc[:, 0].max()), BLOCK_MIN_MM)
        return A @ T(None, (0.0, yc, zc)), size, A @ T(None, (x_end, yc, zc)), size

    def _yoke_face(self, sp: ServoSpot, a: np.ndarray, front: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
        """Where a link's connector leaves a yoke whose bridge lies along
        `front` from the joint (link frame): the bridge's whole outer face; a
        single arm's horn face, as wide as the arm's disc (the connector and
        the arm are one plate, Martin 10/26)."""
        if sp.yoke == "u":
            x_b = mt.swept_front_mm(a, sp.turned) + CASE_CLEAR
            B = _bridge_frame(sp.S_child[:3, 3], front, a, x_b)
            return B @ T(None, (WALL, 0.0, 0.0)), (2.0 * (ARM_X0 + ARM_MM), 2.0 * BRIDGE_HALF_MM)
        return sp.S_child @ T(None, (ARM_X0, 0.0, 0.0)), (2.0 * ARM_R_MM, 2.0 * ARM_R_MM)

    @staticmethod
    def _flange_face(nxt: ServoSpot) -> Tuple[np.ndarray, Tuple[float, float]]:
        """A flange cup's plate, seen from behind (link frame): its frame
        (the plate in the frame's y-z plane, x out of it) and size."""
        S = nxt.S_parent
        R = S[:3, :3]
        y0, y1 = -9.5 - FIT - 1.2, 24.5 + FIT + 1.2               # library FLANGE_Y
        F = np.column_stack([-R[:, 0], R[:, 1], -R[:, 2]])
        return T(F, R @ np.array([-HOUSING_MM[0], (y0 + y1) / 2.0, 0.0]) + S[:3, 3]), (y1 - y0, 2.0 * HOUSING_MM[2])

    def _tube_ends(self, nxt: ServoSpot) -> List[Tuple[np.ndarray, Tuple[float, float], int]]:
        """Every cradle face a tube can arrive at: the back plate and both
        side walls (a flange cup: its plate)."""
        if nxt.flange:
            F, size = self._flange_face(nxt)
            return [(F, size, 2)]
        S = nxt.S_parent
        R = S[:3, :3]
        out = []
        hz = HOUSING_MM[2]
        for side, c, F in ((0, np.array([0.0, HOUSING_MM[1], 0.0]), np.column_stack([R[:, 1], -R[:, 0], R[:, 2]])),
                           (1, np.array([0.0, CRADLE_SIDE_Y, hz]), np.column_stack([R[:, 2], R[:, 0], R[:, 1]])),
                           (-1, np.array([0.0, CRADLE_SIDE_Y, -hz]), np.column_stack([-R[:, 2], -R[:, 0], R[:, 1]]))):
            out.append((T(F, R @ c + S[:3, 3]), CRADLE_BACK_MM if side == 0 else CRADLE_SIDE_MM, side))
        return out

    def _tube_end(self, nxt: ServoSpot, start: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], int]:
        """The cradle face a tube arrives at (link frame): its back plate or
        a side wall (Z face), whichever faces the tube's start; the face's
        Z side (0 for the back plate). A flange cup: its plate (side 2)."""
        if nxt.flange:
            F, size = self._flange_face(nxt)
            return F, size, 2
        S = nxt.S_parent
        R = S[:3, :3]
        hz = HOUSING_MM[2]
        faces = [(0, R[:, 1], np.array([0.0, HOUSING_MM[1], 0.0]), np.column_stack([R[:, 1], -R[:, 0], R[:, 2]])),
                 (1, R[:, 2], np.array([0.0, CRADLE_SIDE_Y, hz]), np.column_stack([R[:, 2], R[:, 0], R[:, 1]])),
                 (-1, -R[:, 2], np.array([0.0, CRADLE_SIDE_Y, -hz]), np.column_stack([-R[:, 2], -R[:, 0], R[:, 1]]))]
        best = None
        for side, n, c, F in faces:
            p = S[:3, :3] @ c + S[:3, 3]
            d = start - p
            score = float(n @ d) / (np.linalg.norm(d) + 1e-9)
            if best is None or score > best[0] + 1e-6:
                best = (score, side, T(F, p))
        _, side, M = best
        # the whole face: the back plate, or an open side across both side plates
        return M, (CRADLE_BACK_MM if side == 0 else CRADLE_SIDE_MM), side

    def _crossing_gap(self, sp: ServoSpot, nxt: ServoSpot) -> float:
        """How far from servo j's mid-plane (along its X) the next servo's
        case starts, less the fit: where the crossing plate ends."""
        C = mt.box_corners(np.array([0.0, 7.5, 0.0]), np.eye(3), np.array([11.5, 17.0, 10.0]))
        P = C @ nxt.S_parent[:3, :3].T + nxt.S_parent[:3, 3]       # in the child (link j) frame
        X = (P - sp.S_child[:3, 3]) @ sp.S_child[:3, 0]
        return float(X.min()) - FIT

    # ---------------------------------------------------------------- palm

    def _palm(self, sec: int) -> None:
        """A palm part, a tray designed face first (Martin, 10/28-30): a plate
        whose face stands `FACE_RAISE_MM` over the base servos' tops, over the
        palm's outline less what lies ahead of a lying base servo's yoke (no
        cut-outs round the U outputs: `_face_outline`), one wall round the
        whole outline down to the palm's back face, which stays open (cables
        leave there; the arm and the board come later), and under the face a
        grid of ribs as deep as the wall (`_ribs`), any gap narrower than
        `GAP_FILL_MM` between all of these filled and every inside corner
        between them filleted (`_fills`). Each base servo
        screws straight into its housing under the face and its finger turns
        in a pocket (`_pocket`): a clean box round what turns at the finger's
        base, walled where it lies inside the palm, open where the finger
        leaves it (through the wall for a servo lying at the edge, through the
        face for one under it, and through the back too for a crossing's).
        Past its pocket a finger folding onto the palm stops on it, as in the
        simulator, whose palm is a solid plate (Martin, 10/29).

        Every finger is built off the hand and slotted into the palm with its
        base servo (Martin, 10/30): a lying one from the edge, one under the
        face through its window, a crossing's from the back (`entry`), so no
        screwdriver needs a way through the palm to an arm's screws; the case
        screws are driven along lanes the ribs leave clear, or from outside
        through the wall beside the palm's edge (`_screw_ways`)."""
        g = dv.hand_geometry(self.hand)
        part = self.parts[("palm", sec)]
        x0, x1 = PALM_FACE_MM - PALM_PLATE_MM, PALM_FACE_MM          # the plate's underside and face
        xb = -PLATE_HALF_MM                                          # the palm's back face
        keep: List[np.ndarray] = []
        bridge_up: List[Piece] = []
        if sec == 0 and part.carries:
            # past a cut the hinge yoke carries the part: the face reaches over it, and its arms and bridge run
            # straight up into the plate
            h = part.carries[0]
            B = _bridge_frame(h.S_child[:3, 3], -h.S_child[:3, 1], h.S_child[:3, 0], mt.FRONT_SWEEP_MM + CASE_CLEAR)
            C = mt.box_corners(np.array([WALL / 2.0, 0.0, 0.0]), np.eye(3), np.array([WALL / 2.0, ARM_X0, BRIDGE_HALF_MM]))
            Cp = C @ B[:3, :3].T + B[:3, 3]
            keep += list(Cp[:, 1:])
            lift = (x0 + x1) / 2.0 - float(Cp[:, 0].max())
            yp, _ = _yoke_pieces(h, h.S_child[:3, 0], -h.S_child[:3, 1], mt.FRONT_SWEEP_MM + CASE_CLEAR)
            bridge_up += [lambda gg, q=q, lift=lift: f"hull() {{ {q(gg)} translate([{lift:.3f}, 0, 0]) {q(gg)} }}"
                          for q in yp]
        pockets = {sp.key: self._pocket(sp) for sp in part.holds if sp.key[0] == "f"}
        outline = self._face_outline(part, g.outlines[sec], x0, keep, pockets)
        part.face = outline
        o = "[" + ",".join(f"[{y:.3f},{z:.3f}]" for y, z in outline) + "]"
        plate: Piece = lambda gg, o=o: f"plate({o}, {x0} - ({gg}), {x1} + ({gg}));"
        pieces: List[Piece] = [plate]
        part.clip = f"translate([-500, -500, -500]) cube([{500 + x1}, 1000, 1000]);"    # nothing above the face
        walls: List[np.ndarray] = []         # what stands from the back face up to the plate, seen from the face
        owners: List[Tuple] = []             # whose each is
        if sec == 0 and part.carries:
            # the hinge's yoke, its arms and bridge run up into the plate
            h = part.carries[0]
            reach = ARM_X0 + ARM_MM
            yoke = (np.array([-reach, -(mt.FRONT_SWEEP_MM + CASE_CLEAR + WALL), -ARM_R_MM]), np.array([reach, ARM_R_MM, ARM_R_MM]))
            C = mt.box_corners((yoke[0] + yoke[1]) / 2.0, np.eye(3), (yoke[1] - yoke[0]) / 2.0)
            P = C @ h.S_child[:3, :3].T + h.S_child[:3, 3]
            P = np.vstack([P, P + np.array([x1 - float(P[:, 0].min()), 0.0, 0.0])])
            q = self._outline_between(P, xb, x0)
            if q is not None:
                walls.append(q)
                owners.append(h.key + ("yoke",))
        housings: List[np.ndarray] = []      # the servos' housings among them
        voids: List[np.ndarray] = []         # the pockets, likewise
        case_voids: List[np.ndarray] = []    # the servos' cases and their ways in, likewise
        behind: List[np.ndarray] = []        # what stands or turns behind the back face, likewise
        drivers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []    # the case screws' screwdrivers (`DRIVER_R_MM`)
        square: List[Tuple] = []             # the pockets' boxes whose edges stand square to the face
        for sp in part.holds:
            Sp = mm(sp.S_parent)
            crossing = sp.yoke == "crossing"
            at_plate = self._at_plate(sp)
            pocket = pockets.get(sp.key)
            along_axis = pocket is not None and pocket[1] == 1        # the finger leaves along the servo's axis
            # a crossing's servo standing on its back end goes in from the open back with its finger on, the
            # finger up through its pocket (open through the back too); every other one from its front
            from_back = crossing and float(sp.S_parent[0, 1]) < -0.7
            self.entry[sp.key] = 1 if from_back else -1
            if from_back and sp.key[0] == "f":
                # its finger slides in from behind with it: nothing stands behind the palm where the finger passes
                pts = [s_.points[:, 1:] / dv.MM + np.array(o) * s_.radius / dv.MM for s_ in dv.solids_at(self.hand)
                       if s_.key[0] in ("link", "motor") and s_.key[1] == sp.key[1]
                       for o in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
                behind.append(_ccw(dv._hull2d(np.vstack(pts))))
            ch, back = (0, 80) if from_back else ((80, 0) if (crossing or not at_plate) else (CRADLE_CHANNEL_MM, 0))
            keepout = f"{Sp} housing_keepout({str(sp.yoke != 'u').lower()}, {ch}, {back}, PALM_FIT, BUTT_FIT);"
            part.negative.append(keepout)
            # (the case, its horns' keyholes and its way in, seen from the face: no insert or standoff goes there)
            r = HL3915.horn_r + PART_CLEAR
            ways = [(np.array([-11.5 - FIT, -9.5 - (ch or BUTT_FIT), -10.0 - FIT]),
                     np.array([11.5 + FIT, 24.5 + (back or BUTT_FIT), 10.0 + FIT])),
                    (np.array([-ARM_X0 - ARM_MM - 1.0, -r - ch, -r]), np.array([ARM_X0 + ARM_MM + 1.0, r + back, r]))]
            case_voids += self._footprints(sp.S_parent, ways, xb, x0)
            r = DRIVER_R_MM
            for (y, z), sgn in itertools.product(FAR_HOLES + NEAR_HOLES if sp.flange else FAR_HOLES,
                                                 (-1.0,) if sp.flange else (-1.0, 1.0)):
                x = (14.0, 14.0 + 100.0) if sgn > 0 else (-14.0 - 100.0, -14.0)
                drivers.append((sp.S_parent, np.array([x[0], y - r, z - r]), np.array([x[1], y + r, z + r])))
            behind += self._footprints(sp.S_parent, ways[:1] + [(np.array([-HOUSING_MM[0], -9.5, -HOUSING_MM[2]]),
                                                                 np.array(HOUSING_MM))], xb - 100.0, xb - 0.5)
            if at_plate or crossing or along_axis:
                # its housing, its outline straight up into the plate (the case's keep-out leaves the walls): a
                # lying servo's from its pocket's back face, the case closed in up to where its yoke turns
                # (Martin, 10/30: material, not a slot between the socket and the pocket); a full one for a
                # crossing's servo or one whose finger leaves along its axis
                lying = at_plate and not crossing and not along_axis
                y0 = (float(pocket[0][0][1][1]) if pocket is not None else SOCKET_Y0_MM) if lying else -9.5
                body = f"box_lh([{-HOUSING_MM[0]} - ({{g}}), {y0:.3f} - ({{g}}), {-HOUSING_MM[2]} - ({{g}})], " \
                       f"[{HOUSING_MM[0]} + ({{g}}), {HOUSING_MM[1]} + ({{g}}), {HOUSING_MM[2]} + ({{g}})])"
                C = housing_corners(sp.S_parent, y0=y0)
                up = C.copy()
                up[:, 0] = (x0 + x1) / 2.0
                if 0.0 < float(C[:, 0].min()) - xb < WALL:
                    # ending just short of the back face (a lying servo's, 0.7 mm): down to it, flush with the wall,
                    # the ribs and the fills beside it (Martin, 11/04: a fill hung below it)
                    down = C.copy()
                    down[:, 0] = xb
                    up = np.vstack([up, down])
                ped: Piece = lambda gg, Sp=Sp, body=body, pts=_pts(up): (
                    f"hull() {{ {Sp} {body.format(g=gg)}; hull_pts({pts}); }}")
                pieces.append(ped)
                housing = [lambda gg, ped=ped, Sp=Sp: f"intersection() {{ {ped(gg)} {Sp} housing_box({gg}); }}"]
            else:
                # standing under the face: its housing from its pocket's floor down (the floor and the pocket's
                # walls carry it up to the face)
                y0 = float(pocket[0][0][1][1])
                box: Piece = lambda gg, Sp=Sp, y0=y0: (
                    f"{Sp} box_lh([{-HOUSING_MM[0]} - ({gg}), {y0:.3f} - ({gg}), {-HOUSING_MM[2]} - ({gg})], "
                    f"[{HOUSING_MM[0]} + ({gg}), {HOUSING_MM[1]} + ({gg}), {HOUSING_MM[2]} + ({gg})]);")
                pieces.append(box)
                housing = [box]
            fps = self._footprints(sp.S_parent, [(np.array([-HOUSING_MM[0], y0, -HOUSING_MM[2]]), np.array(HOUSING_MM))],
                                   xb, x0)
            housings += fps
            if pocket is not None:
                # the pocket: emptied of everything but the other fingers' housings (`kept`), walled where it is
                # inside the palm, down to the servo's housing
                top = float(housing_corners(sp.S_parent, y0=-9.5 if crossing else SOCKET_Y0_MM)[:, 0].max())
                x_bot = min(xb, top - RIM_MM)
                if crossing:
                    # a crossing's servo slid out under the palm: the pocket's walls reach down to its housing, a
                    # cup under the tray (a tilted one's housing hull up to the plate is cut by its own pocket)
                    x_bot = min(x_bot, float(housing_corners(sp.S_parent, y0=-9.5)[:, 0].min()) - REACH_MM)
                tray = f"plate({o}, {x_bot:.3f}, {x1 + REACH_MM});"
                for lo, hi in pocket[0]:
                    part.swept_by.setdefault(sp.key[1], []).append(f"{Sp} {_pocket_box(sp.S_parent, lo, hi)}")
                    if float(np.abs(sp.S_parent[0, :3]).max()) >= 0.999:
                        square.append((sp.key[1], sp.S_parent, lo, hi))
                    pw, feet = self._pocket_walls(sp.S_parent, lo, hi, tray, outline, xb, x0)
                    pieces += pw
                    fps += feet
                    voids += self._footprints(sp.S_parent, [(lo, hi)], xb, x0)
                    behind += self._footprints(sp.S_parent, [(lo, hi)], xb - 100.0, xb - 0.5)
                if pocket[2] is not None:
                    m = CLIP_MM + PART_CLEAR
                    part.swept_by[sp.key[1]].append(f"{Sp} hull_pts({_pts(pocket[2])}, {m});")
                    grown = np.array([q + np.array(s) * m for q in pocket[2] for s in itertools.product((-1, 1), repeat=3)])
                    voids += [q for q in [self._outline_between(grown @ sp.S_parent[:3, :3].T + sp.S_parent[:3, 3],
                                                                xb, x0)] if q is not None]
            walls += fps
            owners += [sp.key] * len(fps)
            if sp.key[0] in ("f", "hinge"):
                # its housing keeps its walls against other fingers' pockets (the hinge's: against every finger)
                hw = " ".join(c("0") for c in housing)
                part.kept.append((sp.key[1] if sp.key[0] == "f" else -1,
                                  f"difference() {{ union() {{ {hw} }} {keepout} }}"))
        for i, P, xa in self._corner_rounds(outline, square):
            pts = "[" + ",".join(f"[{y:.3f},{z:.3f}]" for y, z in P) + "]"
            part.swept_by.setdefault(i, []).append(f"prism_yz({pts}, [{list(range(len(P)))}], {xa:.3f}, {x1 + 1.0:.3f});")
        pieces += self._rim(outline, x0, sec)
        lanes: List[np.ndarray] = []
        for sp in part.holds:
            mine = [k != sp.key for k in owners]
            ln, holes = self._screw_ways(sp, outline, [q for q, m in zip(walls, mine) if m and not any(q is h for h in housings)],
                                         [q for q, m in zip(walls, mine) if m and any(q is h for h in housings)])
            lanes += ln
            part.tunnels += holes
        back: List[Piece] = []
        stops: List[np.ndarray] = []
        if sec == -1:
            # the board's standoffs: the ribs end on them, the fills join them
            back, outl = self._back(part, outline, x0, voids + case_voids, lanes, behind, drivers)
            walls += outl
            owners += [("back",)] * len(outl)
        ribs, feet = self._ribs(outline, x0, walls, voids + housings + stops, lanes)
        inside = ribs + self._fills(outline, x0, walls + feet, voids, lanes) + back
        pieces += bridge_up
        if sec == 0 and part.carries:                  # the hinge's yoke on the part beyond the cut
            sp = part.carries[0]
            front = -sp.S_child[:3, 1]                 # ahead of the hinge servo: across the cut
            yp, _ = _yoke_pieces(sp, sp.S_child[:3, 0], front, mt.FRONT_SWEEP_MM + CASE_CLEAR)
            pieces += yp
            S = mm(sp.S_child)
            part.negative += [f"{S} arm_keepout(1, {list(HORN_HOLES_DRIVEN)});",
                              f"{S} arm_keepout(-1, {list(HORN_HOLES_IDLER)});"]
        # the ribs and fills stay inside the tray, under its plate and within its wall: the main palm gives way to
        # those as the part beyond a cut turns (a fill is no convex piece to sweep), and the checks see the rest
        part.pieces = pieces
        part.positive = [p("0") for p in pieces + inside]

    def _pocket(self, sp: ServoSpot) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int, Optional[np.ndarray]]:
        """The pocket a base servo's finger turns in: boxes in the servo's
        frame (lo, hi) round what turns at the finger's base (`_turn_extent`),
        run out 200 mm along the axis the finger leaves the palm by most (its
        front, -Y; along the axis past the driven horn for a twist; a
        crossing's standing on its back end through the back as well); whether
        it leaves along the axis (1, else -2); and the corners of a convex
        pocket where the base link is in the palm ahead of the boxes, turned
        up to 10 degrees either way (or None). Behind a yoke the box stops
        `FACE_TRIM_MM` behind the axis (the arms' discs and a gap) over the
        case, or behind where a single arm's connector turns (it stands out
        behind the axis as far as the arm's disc), with the turning reach
        beside the case in a single arm's layer; a crossing's runs along the
        axis from the near horn past the next servo and the next link's yoke."""
        S = sp.S_parent
        e = dv.finger_geometry(self.hand.fingers[sp.key[1]]).B[:, 0]
        eS = S[:3, :3].T @ e                                     # the finger's direction, servo frame
        hx, r = self._turn_extent(sp)
        twist_up = along_only(eS) and abs(float(S[0, 0])) > 0.7       # a twist whose axis stands out of the face
        if sp.yoke == "crossing":
            jp = (inv(sp.S_child) @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]     # the joints' common point
            far = max(hx, float(jp[0]) + YOKE_REACH_MM + PART_CLEAR)
            r = max(r, YOKE_REACH_MM)
            lo, hi = np.array([ARM_X0 - PART_CLEAR, -r, -r]), np.array([far, r, r])
            if float(S[0, 1]) < -0.7:
                # standing on its back end under the face: it goes in from the palm's back with its finger on, the
                # finger up through the pocket (Martin, 10/30), so the pocket runs out through the back as well
                hi[1] = 200.0
        elif along_only(eS):
            # past the driven horn (the idler side: the stub); a twist out of the face from there on, any other
            # (along the palm) in the arm's layer beside the case
            x_in = ARM_X0 - PART_CLEAR
            x_out = x_in if twist_up else hx
            lo, hi = (np.array([x_in, -r, -r]), np.array([x_out, r, r])) if eS[0] > 0.0 else \
                (np.array([-x_out, -r, -r]), np.array([-x_in, r, r]))
        else:
            lo, hi = np.array([-hx, -r, -r]), np.array([hx, FACE_TRIM_MM, r])
        hull = None
        if sp.yoke != "crossing":
            # the base link where it is in the palm (below the face): a twist turns all of it round the axis (its
            # simulator body); any other's turned up to 10 degrees either way, so the finger moves at least that far
            # before it stops on the palm (Martin, 10/29)
            f = self.hand.fingers[sp.key[1]]
            fg = dv.finger_geometry(f)
            m = CLIP_MM + PART_CLEAR
            x_top = (S[0, :3], PALM_FACE_MM + m - S[0, 3])         # below the face (servo frame: n.p < d)
            qs = [-10.0, -5.0, 0.0, 5.0, 10.0]
            if twist_up:
                body = fg.tip_hull.aabb() if len(f.joints) == 1 else fg.links[0]
                loc = self._in_palm(sp, self._link_frame_points(sp.key[1], body.corners()), [0.0], [x_top])
                if len(loc):
                    r = max(r, float(np.linalg.norm(loc[:, 1:], axis=1).max()) + m)
                    lo[1:], hi[1:] = -r, r
            elif along_only(eS):
                # along the palm: the printed link where it is beside the case, near rest
                sg = 1.0 if eS[0] > 0.0 else -1.0
                beside = (np.array([-sg, 0.0, 0.0]), -(HOUSING_MM[0] + CASE_CLEAR) - m)
                loc = self._in_palm(sp, self._link0_corners(sp.key[1]), qs, [x_top, beside])
                hull = loc if len(loc) >= 4 else None
            else:
                if sp.yoke == "single" and (sp.key[1], 0) in self.tubes:
                    # a single arm's connector stands out behind the axis as far as the arm's disc, all along it:
                    # the face stops behind where it turns, as far along the axis as it reaches there
                    behind = (np.array([0.0, -1.0, 0.0]), PART_CLEAR - FACE_TRIM_MM)
                    loc = self._in_palm(sp, self.tubes[(sp.key[1], 0)], qs, [x_top, behind])
                    if len(loc):
                        lo = np.minimum(lo, loc.min(axis=0) - PART_CLEAR)
                        hi = np.maximum(hi, loc.max(axis=0) + PART_CLEAR)
                # the printed link ahead of the face's trim line, where it is: a convex pocket of its own, grown
                # by m in the palm (a box round it would take a slanting finger's whole corner of the palm)
                loc = self._in_palm(sp, self._link0_corners(sp.key[1]), qs,
                                    [x_top, (np.array([0.0, 1.0, 0.0]), float(hi[1]) - m)])
                hull = loc if len(loc) >= 4 else None
        boxes = [(lo, hi)]
        if sp.yoke == "single" and not along_only(eS):
            # the driven side (+X), past the case: the one arm turning behind the axis
            boxes.append((np.array([HOUSING_MM[0] + CASE_CLEAR, lo[1], -r]), np.array([hx, r, r])))
        k = int(np.argmax(np.abs(eS)))                           # out of the palm the way the finger goes
        for lo, hi in boxes:
            if along_only(eS) and not twist_up:
                break                                            # along the palm: it stops on it past its pocket
            if eS[k] > 0.0:
                hi[k] = 200.0
            else:
                lo[k] = -200.0
        if hull is not None and not along_only(eS):
            # where the printed link stays in the box inside the palm (bar a fraction of a millimetre), the box is
            # the pocket: the convex one, grown past it, only shaved the box's walls thin (Martin, 10/30: awkward
            # gaps)
            O = _ccw(dv.hand_geometry(self.hand).outlines[finger_section(self.hand, sp.key[1])])
            planes = []
            for a, _, nn in _edges(O):
                N = np.array([0.0, float(nn[0]), float(nn[1])])
                planes.append((S[:3, :3].T @ N, float(a @ nn) - float(N @ S[:3, 3])))
            within = self._clip_pts(hull, planes)
            inside = np.zeros(len(within), dtype=bool)
            for lo, hi in boxes:
                inside |= np.all((within >= lo - 0.5) & (within <= hi + 0.5), axis=1)
            if inside.all():
                hull = None
        return boxes, 1 if along_only(eS) else -2, hull

    def _link0_corners(self, i: int) -> np.ndarray:
        """Finger i's printed base link as corners in its frame: its
        connector's, where its gussets may reach, and those of what its far
        end holds (the next servo's housing, or a yoke round its horns where
        that servo is flipped). A fingertip, or a link with no connector: its
        simulator body."""
        f = self.hand.fingers[i]
        if len(f.joints) == 1 or (i, 0) not in self.tubes:
            fg = dv.finger_geometry(f)
            body = fg.tip_hull.aabb() if len(f.joints) == 1 else fg.links[0]
            return self._link_frame_points(i, body.corners())
        nxt = self.servos[("f", i, 1)]
        if nxt.flipped:
            far = mt.box_corners(np.zeros(3), np.eye(3), np.array([ARM_X0 + ARM_MM, YOKE_REACH_MM, YOKE_REACH_MM]))
            far = far @ nxt.S_child[:3, :3].T + nxt.S_child[:3, 3]
        else:
            far = housing_corners(nxt.S_parent)
        return np.vstack([self.tubes[(i, 0)], far] + self.reach.get((i, 0), []))

    def _link_frame_points(self, i: int, P: np.ndarray) -> np.ndarray:
        """A finger's simulator-body corners (finger frame, as
        `finger_geometry` gives them) in its base link's frame."""
        fg = dv.finger_geometry(self.hand.fingers[i])
        sp = self.servos[("f", i, 0)]
        W = P @ fg.B.T + fg.base_mm                               # the palm's frame, at rest
        M = sp.S_child @ inv(sp.S_parent)                         # palm -> link (at rest)
        return W @ M[:3, :3].T + M[:3, 3]

    @staticmethod
    def _in_palm(sp: ServoSpot, P: np.ndarray, qs, planes) -> np.ndarray:
        """Where a convex body (its corners `P`, the base link's frame), turned
        by each angle in `qs` (degrees), is on the inner side of every plane
        (n, d: n.p < d, the servo's frame): the corners of that part of its
        hull (servo frame)."""
        loc0 = (P - sp.S_child[:3, 3]) @ sp.S_child[:3, :3]
        out = []
        for q in qs:
            c, s_ = math.cos(math.radians(q)), math.sin(math.radians(q))
            L = loc0.copy()
            L[:, 1], L[:, 2] = loc0[:, 1] * c - loc0[:, 2] * s_, loc0[:, 1] * s_ + loc0[:, 2] * c
            out += list(Design._clip_pts(L, planes))
        return np.array(out).reshape(-1, 3)

    @staticmethod
    def _clip_pts(P: np.ndarray, planes) -> np.ndarray:
        """A convex body (its corners P) cut by each plane (n, d): where n.p <
        d. The corners of what is left."""
        L = np.asarray(P, float)
        for n, d in planes:
            h = L @ n - d
            cut = [L[a] + h[a] / (h[a] - h[b]) * (L[b] - L[a])
                   for a, b in itertools.combinations(range(len(L)), 2) if h[a] * h[b] < 0.0]
            L = np.array(list(L[h <= 0.0]) + cut).reshape(-1, 3)
            if len(L) >= 4:
                try:
                    L = L[ConvexHull(L).vertices]
                except QhullError:
                    pass
        return L

    def _pocket_walls(self, S: np.ndarray, lo: np.ndarray, hi: np.ndarray, tray: str, outline: np.ndarray,
                      xb: float, x0: float) -> Tuple[List[Piece], List[np.ndarray]]:
        """A pocket's walls (`_wall_boxes`) within the tray (the palm's outline
        from its back face up into the plate): convex pieces, and the outlines
        (seen from the face) of those standing across it. A wall that would
        lie in the tray's own wall round the edge (a pocket running along the
        edge, just inside it) is left out: that wall does its work, and the
        two side by side left a ledge. Where two walls meet square to the
        face, a block fills the box's corner, which the pocket's cut rounds
        as it rounds the face's window (`_pocket_round`; Martin, 11/04: the
        walls' corners were square under the window's round ones)."""
        O = _ccw(outline)
        inner = np.array(O)
        for a, _, n in list(_edges(O)):
            inner = _clip_half(inner, n, float(a @ n) - RIM_MM * float(np.linalg.norm(n)))
        Sm = mm(S)
        pieces: List[Piece] = []
        feet: List[np.ndarray] = []
        for a, b, k in self._wall_boxes(lo, hi):
            fp = self._footprints(S, [(a, b)], xb, x0)
            if fp and len(inner) >= 3:
                q = _ccw(fp[0])
                there = _overlap2d(q, O)
                if there > 1.0 and _overlap2d(q, _ccw(inner)) < 0.25 * there:
                    continue
            pieces.append(lambda gg, a=v3(a), b=v3(b): f"intersection() {{ {Sm} box_lh({a}, {b}); {tray} }}")
            if abs(float(S[0, k])) <= 0.3:
                feet += fp                                       # across the face (not a floor)
        kq, r = _pocket_round(S, lo, hi)
        if kq >= 0:
            m1, m2 = [m for m in range(3) if m != kq]
            for s1, s2 in itertools.product((-1, 1), repeat=2):
                if any(s * 200.0 == (hi[m] if s > 0 else lo[m]) for m, s in ((m1, s1), (m2, s2))):
                    continue                                     # an open side: no corner
                a, b = lo.copy(), hi.copy()
                for m, s in ((m1, s1), (m2, s2)):
                    a[m], b[m] = (hi[m] - r, hi[m] + REACH_MM) if s > 0 else (lo[m] - REACH_MM, lo[m] + r)
                pieces.append(lambda gg, a=v3(a), b=v3(b): f"intersection() {{ {Sm} box_lh({a}, {b}); {tray} }}")
        return pieces, feet

    def _rim(self, outline: np.ndarray, x0: float, sec: int) -> List[Piece]:
        """The tray's wall: `RIM_MM` thick inside the face's edge, from the
        palm's back face up into the plate; one convex piece per edge (its
        strip within the rounded plate). None along a cut, where the two
        parts turn against each other. The pockets cut it where fingers leave
        the palm."""
        P = np.asarray(outline, float)
        o = "[" + ",".join(f"[{y:.3f},{z:.3f}]" for y, z in P) + "]"
        xb, xt = -PLATE_HALF_MM, x0 + REACH_MM
        cut = self.hand.palm_joints[0] if self.hand.palm_joints else None
        out: List[Piece] = []
        n = len(P)
        for k in range(n):
            a, b = P[k], P[(k + 1) % n]
            e = b - a
            L = float(np.linalg.norm(e))
            if L < 1.0:
                continue
            if cut is not None and all(abs(cut_side_mm(cut, *q)) < SEAM_MM + RIM_MM for q in (a, b)):
                continue
            u = e / L
            nin = np.array([-u[1], u[0]])                     # counter-clockwise: the inside is on the left
            pts = [np.array([x, *(q + w * nin)]) for q in (a - u, b + u) for w in (-1.0, RIM_MM) for x in (xb, xt)]
            out.append(lambda gg, pts=_pts(pts), o=o: (f"intersection() {{ hull_pts({pts}, {gg}); "
                                                       f"plate({o}, {xb} - ({gg}), {xt} + ({gg})); }}"))
        return out

    @staticmethod
    def _at_plate(sp: ServoSpot) -> bool:
        """A base servo whose socket reaches up to the plate (the rest stand
        on their back ends under it, or a crossing slid them down)."""
        Pc = housing_corners(sp.S_parent, y0=-9.5 if sp.yoke == "crossing" else SOCKET_Y0_MM)
        return float(Pc[:, 0].max()) >= PALM_TOP_MM - PALM_PLATE_MM - 3.0

    def _lying(self, sp: ServoSpot) -> bool:
        """A base servo lying in the palm under the plate: its back axis in
        the plate's plane (its yoke at the palm's edge, ahead of it)."""
        return sp.key[0] == "f" and self._at_plate(sp) and abs(float(sp.S_parent[0, 1])) < 0.7

    def _face_outline(self, part: "Part", outline: np.ndarray, x0: float, keep=(), pockets=None) -> np.ndarray:
        """The face's outline: the palm's outline less what lies ahead of a
        lying base servo's trim line (`FACE_TRIM_MM` behind its axis, where its
        arms turning stand). Where that is a strip along the palm's edge (no
        other base servo's housing or window in it, at most `CAP_SHARE` of
        the palm) the face stops along the line out to the outline (Martin,
        10/30: no slanting cut past a window); otherwise the outline's corners
        ahead of the line within the servo's reach drop out. The face is the
        hull of what is left, those servos' housings behind their lines,
        every other base servo's housing and the points `keep` (what hangs
        from the face)."""
        pockets = pockets or {}
        P = _ccw(outline)
        whole = abs(_area2d(P))
        lying = [sp for sp in part.holds if self._lying(sp)]
        windows = {}                          # a base servo's housing and window walls at the plate, from the face
        for sp in part.holds:
            if sp.key[0] != "f":
                continue
            y0 = -9.5 if sp.yoke == "crossing" else FACE_TRIM_MM
            qs = [dv._hull2d(housing_corners(sp.S_parent, y0=y0)[:, 1:])]
            if sp.key in pockets and not self._lying(sp):
                qs += self._footprints(sp.S_parent, [(lo - RIM_MM, hi + RIM_MM) for lo, hi in pockets[sp.key][0]],
                                       x0, PALM_FACE_MM)
            windows[sp.key] = qs
        fallback = []
        for sp in lying:
            Si = inv(sp.S_parent)
            c, n = float(Si[1, 0] * x0 + Si[1, 3]), Si[1, 1:3].astype(float)     # its Y at the plate: c + n . q
            cap = _clip_half(P, n, FACE_TRIM_MM - c)
            if len(cap) < 3 or abs(_area2d(cap)) < 1.0:
                continue
            cap = _ccw(cap)
            crowded = any(_overlap2d(cap, _ccw(q)) > 1.0 for k, qs in windows.items() if k != sp.key for q in qs)
            if not crowded and abs(_area2d(cap)) <= CAP_SHARE * whole:
                P = _ccw(_clip_half(P, -n, c - FACE_TRIM_MM))
            else:
                fallback.append(sp.S_parent)
        reach = ARM_X0 + ARM_MM + PART_CLEAR + 2.0

        def ahead(q) -> bool:
            for S in fallback:
                loc = inv(S) @ np.array([x0, q[0], q[1], 1.0])
                if loc[1] < FACE_TRIM_MM and abs(loc[0]) <= reach:
                    return True
            return False

        pts = [np.asarray(q, float) for q in P if not ahead(q)] + [np.asarray(q, float) for q in keep]
        hx, hy, hz = HOUSING_MM
        for sp in lying:
            C = mt.box_corners(np.array([0.0, (FACE_TRIM_MM + hy) / 2.0, 0.0]), np.eye(3),
                               np.array([hx, (hy - FACE_TRIM_MM) / 2.0, hz]))
            pts += list((C @ sp.S_parent[:3, :3].T + sp.S_parent[:3, 3])[:, 1:])
        # every other base servo's housing under the face too (one standing under it, a crossing's slid servo)
        for sp in part.holds:
            if sp.key[0] == "f" and not self._lying(sp):
                pts += list(windows[sp.key][0])
        return dv._hull2d(np.array(pts))

    def _turn_extent(self, sp: ServoSpot) -> Tuple[float, float]:
        """How far what a base servo turns reaches from its axis, with a gap:
        along the axis and round it. A yoke: its arms' span and its bridge's
        corners; a crossing: its next servo's housing, turning with it."""
        if sp.yoke != "crossing":
            return ARM_X0 + ARM_MM + PART_CLEAR + 1.0, YOKE_REACH_MM
        nxt = self.servos[(sp.key[0], sp.key[1], sp.key[2] + 1)]
        loc = (housing_corners(nxt.S_parent) - sp.S_child[:3, 3]) @ sp.S_child[:3, :3]
        along = max(float(np.abs(loc[:, 0]).max()), ARM_X0 + ARM_MM) + PART_CLEAR + 1.0
        return along, float(np.linalg.norm(loc[:, 1:], axis=1).max()) + PART_CLEAR + 1.0

    @staticmethod
    def _outline_between(P: np.ndarray, xa: float, xb: float) -> Optional[np.ndarray]:
        """A convex body (its corners P, palm frame) where it is between palm
        x = xa and xb, seen from the face: its outline (y, z), convex and
        counter-clockwise, or None."""
        P = np.asarray(P, float)
        for n, d in ((np.array([1.0, 0.0, 0.0]), xb), (np.array([-1.0, 0.0, 0.0]), -xa)):
            if len(P) >= 4:
                try:
                    P = P[ConvexHull(P).vertices]                # its corners only
                except QhullError:
                    pass
            h = P @ n - d
            cut = [P[a] + h[a] / (h[a] - h[b]) * (P[b] - P[a])
                   for a, b in itertools.combinations(range(len(P)), 2) if h[a] * h[b] < 0.0]
            P = np.array(list(P[h <= 0.0]) + cut).reshape(-1, 3)
            if len(P) < 3:
                return None
        Q = dv._hull2d(P[:, 1:])
        return Q if len(Q) >= 3 and abs(_area2d(Q)) > 0.5 else None

    def _footprints(self, S: np.ndarray, boxes, xa: float, xb: float) -> List[np.ndarray]:
        """Boxes (lo, hi in the servo frame S) where they are between palm x =
        xa and xb, seen from the face."""
        out = []
        for lo, hi in boxes:
            C = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])], float)
            q = self._outline_between(C @ S[:3, :3].T + S[:3, 3], xa, xb)
            if q is not None:
                out.append(q)
        return out

    @staticmethod
    def _wall_boxes(lo: np.ndarray, hi: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        """A pocket's walls (`RIM_MM`) as boxes in its servo's frame (and the
        axis each faces along): one on each of its box's faces but the open
        ones, outside the box (running on over the corners, no further than
        the box on an open side)."""
        t = RIM_MM
        out = []
        for k in range(3):
            for s in (-1, 1):
                if s * 200.0 == (hi[k] if s > 0 else lo[k]):
                    continue                                     # the open side, out of the palm
                a, b = lo.copy() - t, hi.copy() + t
                if s < 0:
                    a[k], b[k] = lo[k] - t, lo[k]
                else:
                    a[k], b[k] = hi[k], hi[k] + t
                for m in range(3):
                    if m == k:
                        continue                                 # its own thickness
                    if lo[m] <= -199.0:
                        a[m] = lo[m]
                    if hi[m] >= 199.0:
                        b[m] = hi[m]
                out.append((a, b, k))
        return out

    def _screw_ways(self, sp: ServoSpot, outline: np.ndarray, walls, housings) -> Tuple[List[np.ndarray], List[str]]:
        """How a screwdriver reaches the case screws of a servo lying in the
        palm (a base servo or the cut's hinge): along its axis from one side
        (its two screws are enough), the side with less in the way, never
        through another servo's housing (`housings`) nor up through the face
        where the axis tilts into it. A way (`LANE_MM`) out from that side
        plate, cut through whatever else is in it (mostly nothing, or the
        wall at the palm's edge: a hole straight out through it), which no
        rib or fill enters. Through another wall (`walls`) only as a last
        resort (`tunnelled`, a note in the checks): Martin, 10/30, no deep
        screw holes. Where both ways along the axis run into another housing
        (three fingers side by side in one line, as LEAP's), the way tilts
        toward the case's back by the least of `DRIVER_TILTS_DEG` that
        clears, past the back of the housing beside it (Martin, 12/01: "place
        the motors as is in the right place. just leave space so we can
        screw things in at an angle with a screwdriver"; `angled`, a note).
        The lane (seen from the face) and the tunnels."""
        S = sp.S_parent
        if not (self._at_plate(sp) and abs(float(S[0, 1])) < 0.7):
            return [], []
        reach, w = LANE_MM
        hx, y = HOUSING_MM[0], FAR_HOLES[0][0]
        O = _ccw(outline)
        xb, xt = -PLATE_HALF_MM, PALM_FACE_MM - PALM_PLATE_MM
        c = 2.5                                                  # the screwdriver's shaft round the two screw lines

        def way(s: float, tilt: float):
            # the way's frame: at the side plate on the screws' line, its x along the screwdriver
            M = _translate(s * hx, y, 0.0) @ _rot_z(s * tilt)
            St = S @ M
            x0, x1 = (0.0, reach) if s > 0 else (-reach, 0.0)
            lane = self._footprints(St, [(np.array([x0, -w, -8.0 - w]), np.array([x1, w, 8.0 + w]))], xb, xt)
            core = self._footprints(St, [(np.array([x0, -c, -8.0 - c]), np.array([x1, c, 8.0 + c]))], xb, xt)
            ends = [self._leaves_tray((St @ np.array([0.0, 0.0, z, 1.0]))[:3], s * St[:3, 0], O, xb, xt) for _, z in FAR_HOLES]
            plate = any(kind == "plate" and t < reach for t, kind in ends)          # up through the face
            inside = sum((_overlap2d(core[0], _ccw(H)) if core else 0.0) for H in housings)
            other = sum((_overlap2d(core[0], _ccw(W)) if core else 0.0) for W in walls)
            return (1e6 * plate + 1e3 * inside + other, inside + 1e6 * plate, s, tilt, lane, other, St)

        best = min((way(s, 0.0) for s in (1.0, -1.0)), key=lambda r: r[0])
        if best[1] > 0.0:
            tilted = [way(s, t) for t in DRIVER_TILTS_DEG for s in (1.0, -1.0)]
            clear = [r for r in tilted if r[1] == 0.0]
            if clear:
                best = min(clear, key=lambda r: (r[3], r[0]))
        _, _, s, tilt, lane, other, St = best
        if other > 0.5:
            self.tunnelled.append(sp.key)
        if tilt:
            self.angled[sp.key] = tilt
            a, b = (-1.0, reach) if s > 0 else (-reach, 1.0)    # from 1 mm into the side plate: room at the head
            return lane, [f"{mm(St)} cyl_x_at(0, {zz}, 1.9, {a:.3f}, {b:.3f});" for _, zz in FAR_HOLES]
        a, b = (hx, hx + reach) if s > 0 else (-hx - reach, -hx)
        return lane, [f"{mm(S)} cyl_x_at({yy}, {zz}, 1.9, {a:.3f}, {b:.3f});" for yy, zz in FAR_HOLES]

    @staticmethod
    def _leaves_tray(p: np.ndarray, d: np.ndarray, O: np.ndarray, xb: float, xt: float) -> Tuple[float, str]:
        """How far along d (palm frame) a line from p runs inside the tray
        (the outline O between the palm's back face xb and the plate's
        underside xt) and where it leaves: "back", "plate" or "wall"."""
        d = d / float(np.linalg.norm(d))
        t1, kind = math.inf, "back"
        for n, c, k in [((-1.0, 0.0, 0.0), -xb, "back"), ((1.0, 0.0, 0.0), xt, "plate")] + \
                [((0.0, float(nn[0]), float(nn[1])), float(a @ nn), "wall") for a, _, nn in _edges(O)]:
            n = np.array(n)
            den = float(d @ n)
            if den > 1e-9:
                t = (c - float(p @ n)) / den
                if t < t1:
                    t1, kind = t, k
        return max(t1, 0.0), kind

    @staticmethod
    def _ribs(outline: np.ndarray, x0: float, walls, stops, lanes) -> Tuple[List[Piece], List[np.ndarray]]:
        """The ribs under the face (Martin, 11/03: "first start off without
        any - just the outside edge of the palm with some wall thickness, and
        then add the ribs in a grid inside"; the ribs of 10/30, each axis
        spread to its own pitch and left out wherever they ran beside a wall,
        ended in stubs and a square that held onto nothing): one square grid
        `RIB_PITCH_MM` apart along the palm's y and z, set where its lines run
        least beside the walls they meet (the slot a rib leaves beside a wall
        is filled, `_fills`), every line from the wall round the edge to the
        wall opposite, from the palm's back face up into the plate. A line
        breaks where a pocket or a housing stands in it (`stops`; their walls
        hold its ends) and at a case screw's lane; a piece ending at a lane
        goes back to the last rib it crosses (or goes, if that leaves it
        shorter than `RIB_MIN_MM`), one between two walls shorter than
        `GAP_FILL_MM` goes (the fill closes that gap), and ribs that hold
        onto nothing but each other go. The pieces and their outlines (y,
        z)."""
        O = _ccw(outline)
        inner = np.array(O)
        for a, _, n in list(_edges(O)):
            inner = _clip_half(inner, n, float(a @ n) - (RIM_MM - REACH_MM) * float(np.linalg.norm(n)))
        if len(inner) < 3:
            return [], []
        inner = _ccw(inner)
        walls = [_ccw(q) for q in walls]
        lo, hi = O.min(axis=0), O.max(axis=0)
        band = GAP_FILL_MM + RIB_MM / 2.0
        near = [(O, band + RIM_MM)] + [(q, band) for q in walls]

        def line(k: int, c: float) -> Tuple[np.ndarray, np.ndarray]:
            p = np.zeros(2)
            p[k] = c
            return p, (np.array([0.0, 1.0]) if k == 0 else np.array([1.0, 0.0]))

        def pieces_of(k: int, c: float) -> List[Tuple[float, float]]:
            p, u = line(k, c)
            seg = _line_in_convex(p, u, inner)
            if seg is None:
                return []
            keep = [seg]
            side = np.array([-u[1], u[0]]) * RIB_MM / 2.0
            for q in list(stops) + [dv._hull2d(np.vstack([q + side, q - side])) for q in lanes]:
                # (a lane widened by the rib's half-thickness across it: a rib crossing it on a slant keeps its
                # corners out of it too)
                cut = _line_in_convex(p, u, _ccw(q))
                if cut is not None:
                    keep = _minus(keep, cut)
            return keep

        def beside(k: int, c: float, keep) -> float:
            # how much of the line runs alongside a wall or the edge (within 10 degrees), nearer than `band`
            p, u = line(k, c)
            total = 0.0
            for Q, w in near:
                for a, b, nrm in _edges(Q):
                    L = float(np.linalg.norm(b - a))
                    if L < 1.0 or abs(float(nrm @ u)) / L > math.sin(math.radians(10.0)):
                        continue
                    s = nrm / L * w
                    cut = _line_in_convex(p, u, _ccw(np.array([a - s, b - s, b + s, a + s])))
                    if cut is not None:
                        total += sum(max(0.0, min(t1, cut[1]) - max(t0, cut[0])) for t0, t1 in keep)
            return total

        segs: List[List[float]] = []                          # [k, c, t0, t1]: the line q[k] = c, from t0 to t1
        for k in (0, 1):                                      # lines across y (running along z), then across z
            a0, a1 = float(lo[k]) + RIM_MM + RIB_MM, float(hi[k]) - RIM_MM - RIB_MM
            best = None
            for off in np.arange(0.0, RIB_PITCH_MM, 1.0):
                cs = list(np.arange(float(lo[k]) + off, a1, RIB_PITCH_MM))
                cs = [c for c in cs if c > a0]
                if not cs:
                    continue
                score = sum(beside(k, c, pieces_of(k, c)) for c in cs) + 0.01 * abs((cs[0] - lo[k]) - (hi[k] - cs[-1]))
                if best is None or score < best[0] - 1e-9:
                    best = (score, cs)
            for c in (best[1] if best else []):
                segs += [[k, float(c), t0, t1] for t0, t1 in pieces_of(k, c)]

        def sdist(P, q) -> float:                             # > 0 outside a convex polygon
            return max(float((q - a) @ n) / float(np.linalg.norm(n)) for a, _, n in _edges(P))

        def held(k, c, t) -> bool:
            q = np.array([c, t]) if k == 0 else np.array([t, c])
            return sdist(inner, q) > -1.5 or any(sdist(W, q) < 1.5 for W in walls)

        changed = True
        while changed:
            changed = False
            for s in list(segs):
                k, c, t0, t1 = s
                h0, h1 = held(k, c, t0), held(k, c, t1)
                cross = sorted(c2 for k2, c2, a2, b2 in segs if k2 != k and a2 <= c <= b2 and t0 <= c2 <= t1)
                n0 = t0 if h0 else (cross[0] - RIB_MM / 2.0 if cross else None)
                n1 = t1 if h1 else (cross[-1] + RIB_MM / 2.0 if cross else None)
                if n0 is None or n1 is None or n1 - n0 < (GAP_FILL_MM if h0 and h1 else RIB_MIN_MM):
                    segs.remove(s)
                    changed = True
                elif (n0, n1) != (t0, t1):
                    s[2], s[3] = n0, n1
                    changed = True
        # ribs that hold onto nothing but each other (no end on the wall, a housing or a pocket's wall) go
        comp = list(range(len(segs)))

        def root(i: int) -> int:
            while comp[i] != i:
                comp[i] = comp[comp[i]]
                i = comp[i]
            return i

        for i, (k, c, t0, t1) in enumerate(segs):
            for j, (k2, c2, a2, b2) in enumerate(segs):
                if k2 != k and a2 <= c <= b2 and t0 <= c2 <= t1:
                    comp[root(i)] = root(j)
        anchored = {root(i) for i, (k, c, t0, t1) in enumerate(segs) if held(k, c, t0) or held(k, c, t1)}
        segs = [sg for i, sg in enumerate(segs) if root(i) in anchored]
        xb, xt = -PLATE_HALF_MM, x0 + REACH_MM
        pieces: List[Piece] = []
        feet: List[np.ndarray] = []
        for k, c, t0, t1 in segs:
            a, b = (np.array([c, t0]), np.array([c, t1])) if k == 0 else (np.array([t0, c]), np.array([t1, c]))
            sd = (np.array([1.0, 0.0]) if k == 0 else np.array([0.0, 1.0])) * RIB_MM / 2.0
            foot = np.array([a - sd, b - sd, b + sd, a + sd])
            feet.append(foot)
            pts = [[x, *q] for q in foot for x in (xb, xt)]
            pieces.append(lambda gg, pts=_pts(pts): f"hull_pts({pts}, {gg});")
        return pieces, feet

    @staticmethod
    def _corner_rounds(outline: np.ndarray, boxes) -> List[Tuple[int, np.ndarray, float]]:
        """Where pockets cut the palm's edge (`boxes`: (finger, servo frame,
        lo, hi), each box's edges square to the face), its outside corners
        rounded `CORNER_ROUND_MM`: at every convex corner a pocket makes in
        the face's outline (with the edge, or with another pocket), the sliver
        outside the fillet's arc (a little past the faces it rounds off), to
        cut from where every pocket making the corner is open up through the
        face: (finger, sliver (y, z), from palm x)."""
        import manifold3d as m3

        O = _ccw(outline)
        rects = []
        for i, S, lo, hi in boxes:
            C = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])], float)
            C = C @ S[:3, :3].T + S[:3, 3]
            rects.append((i, _ccw(dv._hull2d(C[:, 1:])), float(C[:, 0].min())))
        F = m3.CrossSection([O.tolist()])
        for _, R, _ in rects:
            F = F - m3.CrossSection([R.tolist()])
        out = []
        for loop in F.to_polygons():
            P = np.asarray(loop, float)
            n = len(P)
            for k in range(n):
                p, v, q = P[k - 1], P[k], P[(k + 1) % n]
                e1, e2 = v - p, q - v
                l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
                if l1 < 1e-6 or l2 < 1e-6 or float(e1[0] * e2[1] - e1[1] * e2[0]) <= 1e-6 * l1 * l2:
                    continue                                  # not a convex corner (the material is on the left)
                own = [(i, x) for i, R, x in rects if abs(Design._dist_out(v, R)) < 1e-3]
                if not own:
                    continue                                  # the outline's own: the plate rounds those
                u1, u2 = e1 / l1, e2 / l2
                th = math.acos(max(-1.0, min(1.0, float(-u1 @ u2))))
                t = min(CORNER_ROUND_MM / math.tan(th / 2.0), 0.45 * min(l1, l2))
                r = t * math.tan(th / 2.0)
                b = (u2 - u1) / float(np.linalg.norm(u2 - u1))
                c = v + b * r / math.sin(th / 2.0)
                T1, T2 = v - t * u1, v + t * u2
                f1 = math.atan2(*(T1 - c)[::-1])
                d = (math.atan2(*(T2 - c)[::-1]) - f1 + math.pi) % (2.0 * math.pi) - math.pi
                steps = max(4, int(math.ceil(abs(d) / math.radians(5.0))))       # facets of 5 degrees at most
                arc = [c + r * np.array([math.cos(f1 + d * w), math.sin(f1 + d * w)])
                       for w in np.linspace(0.0, 1.0, steps + 1)]
                n1, n2 = np.array([-u1[1], u1[0]]), np.array([-u2[1], u2[0]])      # into the material
                out.append((own[0][0], np.array([T1 - 0.3 * n1, v - 0.5 * b, T2 - 0.3 * n2] + arc[::-1]),
                            max(x for _, x in own)))
        return out

    @staticmethod
    def _fills(outline: np.ndarray, x0: float, walls, voids, lanes) -> List[Piece]:
        """Material where what stands under the face (the wall round the
        edge, housings, pocket walls, ribs: their outlines `walls`) leaves a
        gap narrower than `GAP_FILL_MM` (Martin, 10/30: material, not slots),
        and in every inside corner between them, filleted `INSIDE_ROUND_MM`;
        none in a pocket (`voids`), nor in a case screw's lane (`lanes`) but
        the slits and fillets that rounding alone fills (the screwdriver's
        tunnel goes through those). Each fill reaches `REACH_MM` into what
        it joins: fills that only touched the walls left cracks, which the
        body's rounding opened into slots along them (Martin, 11/04: "thin
        gaps around some of the edges"). From the palm's back face up into
        the plate."""
        import manifold3d as m3

        def cs(P):
            return m3.CrossSection([_ccw(P).tolist()])

        def grow(X, r):
            # (32 segments a circle: 16 left the fillets looking chamfered, and fine ones made the rounding of a palm's
            # body run for a quarter of an hour)
            return X.offset(r, m3.JoinType.Round, 2.0, 32)

        tray = cs(outline)
        W = tray - tray.offset(-RIM_MM, m3.JoinType.Miter)
        for q in walls:
            W = W + (cs(q) ^ tray)
        f, d = INSIDE_ROUND_MM, GAP_FILL_MM / 2.0
        Cf = grow(grow(W, f), -f) ^ tray                  # the slits and corners the fillet alone fills
        # the gaps it leaves that GAP_FILL_MM fills, without the crescents a wider fillet would add in the corners
        gaps = grow(grow(grow(grow(W, d), -d) - Cf, -f / 2.0), f / 2.0)
        K = grow(grow(W + gaps, f), -f) ^ tray            # all that stands solid
        for q in lanes:
            K = K - (cs(q) - Cf)
        # within the plate's outline, as the wall is (library plate(), its corners rounded): a hairline left along the
        # outline, grown, stood out where the plate rounds a corner
        plate = grow(tray.offset(-PLATE_ROUND_MM, m3.JoinType.Miter), PLATE_ROUND_MM)
        F = grow(K - W, REACH_MM) ^ K ^ plate
        for q in voids:
            F = F - cs(q)
        xb, xt = -PLATE_HALF_MM, x0 + REACH_MM
        out: List[Piece] = []
        for comp in F.decompose():
            if comp.area() < 0.05:
                continue
            loops = comp.to_polygons()
            pts = [q for loop in loops for q in loop]
            paths, k = [], 0
            for loop in loops:
                paths.append(list(range(k, k + len(loop))))
                k += len(loop)
            P = "[" + ",".join(f"[{float(y):.3f},{float(z):.3f}]" for y, z in pts) + "]"
            out.append(lambda gg, P=P, paths=str(paths): f"prism_yz({P}, {paths}, {xb}, {xt}, {gg});")
        return out

    @staticmethod
    def _dist_out(p: np.ndarray, poly: np.ndarray) -> float:
        """Signed distance from p to a convex counter-clockwise polygon (> 0 outside)."""
        best = -math.inf
        n = len(poly)
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            e = b - a
            nrm = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-12)
            best = max(best, float((p - a) @ nrm))
        return best

    # ------------------------------------------------------- the palm's back

    def _back(self, part: Part, outline: np.ndarray, x0: float, cuts, lanes, behind,
              drivers) -> Tuple[List[Piece], List[np.ndarray]]:
        """The palm's back (Martin, 11/04): where the board finds room
        (`_board_spot`), its four standoffs; else the board floats on its
        cables (a note). `cuts`: the pockets, the servos' cases and their ways
        in, seen from the face; `behind`: what stands or turns behind the back
        face; `drivers`: the case screws' screwdrivers' ways (boxes in their
        servos' frames), which the standoffs leave clear (`DRIVER_R_MM`). The
        pieces and their outlines (y, z); the screw holes go into
        `part.negative`. No back mount (12/01)."""
        import manifold3d as m3

        xb, xt = -PLATE_HALF_MM, x0 + REACH_MM
        cuts = [_ccw(q) for q in cuts]

        def circle(c, r: float, n: int = 32) -> np.ndarray:
            t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])

        def prism(loops, lo: float) -> Piece:
            pts = [q for loop in loops for q in loop]
            paths, k = [], 0
            for loop in loops:
                paths.append(list(range(k, k + len(loop))))
                k += len(loop)
            P = "[" + ",".join(f"[{float(y):.3f},{float(z):.3f}]" for y, z in pts) + "]"
            return lambda gg, P=P, paths=str(paths): f"prism_yz({P}, {paths}, {lo}, {xt}, {gg});"


        def ways_between(xa: float, xz: float, reach: float = math.inf) -> List[np.ndarray]:
            # the screwdrivers' ways between palm x = xa and xz (the first `reach` mm of each), seen from the face
            out = []
            for S, lo, hi in drivers:
                lo, hi = lo.copy(), hi.copy()
                if lo[0] > 0.0:
                    hi[0] = min(hi[0], lo[0] + reach)
                else:
                    lo[0] = max(lo[0], hi[0] - reach)
                out += self._footprints(S, [(lo, hi)], xa, xz)
            return out

        pieces: List[Piece] = []
        outl: List[np.ndarray] = []
        # (the standoffs leave a screwdriver as much room as a lane does: the checks' 25 mm shaft, and a little)
        ways = ways_between(xb - STANDOFF_MM[1], x0, LANE_MM[0])
        self.board = self._board_spot(outline, cuts + [_ccw(q) for q in lanes + ways], [_ccw(q) for q in behind])
        if self.board is None:
            self.notes.append("the board finds no room on the palm's back: it floats on its cables")
        else:
            r, out = STANDOFF_MM[0] / 2.0, STANDOFF_MM[1]
            d, h = BOARD_PILOT_MM
            for y, z in self.board["holes"]:
                pieces.append(prism([circle((y, z), r)], xb - out))
                outl.append(circle((y, z), r))
                part.negative.append(f"cyl_x_at({y:.3f}, {z:.3f}, {d / 2.0}, {xb - out - 1.0}, {xb - out + h});")
        return pieces, outl

    def _board_spot(self, outline: np.ndarray, cuts, behind) -> Optional[Dict]:
        """Where the board lies on the palm's back (`BOARD_MM`): turned in 15
        degree steps, its centre on a 2 mm grid, its standoffs inside the
        outline and 0.5 mm clear of `cuts`, the board reaching at most
        `BOARD_OVER_MM` past the outline, the board and the room in front of
        its plugs clear of `behind`
        (where a finger turns behind the palm, past its edge too); of those,
        the one nearest the palm's origin. Its centre, angle (the board's x
        from the palm's y), holes (y, z) and the way its USB-C edge faces, or
        None. Seen from the face the board is mirrored (its top faces away).
        The servos stand round the palm's edge, so on most hands there is no
        such place (LOG, 11/04)."""
        O = _ccw(outline)
        E = [(a, nrm / np.linalg.norm(nrm)) for a, _, nrm in _edges(O)]
        lo, hi = O.min(axis=0) - BOARD_OVER_MM, O.max(axis=0) + BOARD_OVER_MM
        gy, gz = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, 2.0), np.arange(lo[1], hi[1] + 1e-9, 2.0))
        C = np.column_stack([gy.ravel(), gz.ravel()])
        mid = np.array(BOARD_MM) / 2.0
        r_s = STANDOFF_MM[0] / 2.0
        rects = [((0.0, 0.0), BOARD_MM)] + list(BOARD_PLUGS)

        def depth(P, Q):
            # signed distance outside a convex ccw polygon Q (a lower bound past its corners), for points P (..., 2)
            return np.max(np.stack([((P - a) @ n) for a, n in [(a, nrm / np.linalg.norm(nrm)) for a, _, nrm in _edges(Q)]]),
                          axis=0)

        best = None
        for ang in range(0, 360, 15):
            t = math.radians(ang)
            M = np.array([[math.cos(t), math.sin(t)], [math.sin(t), -math.cos(t)]])    # board (x, y) to palm (y, z)

            def place(p):
                return C[:, None, :] + ((np.asarray(p, float) - mid) @ M.T)[None, :, :]

            corners = place([(0.0, 0.0), (BOARD_MM[0], 0.0), BOARD_MM, (0.0, BOARD_MM[1])])
            ok = np.max(np.stack([(corners - a) @ n for a, n in E]), axis=0).max(axis=1) <= BOARD_OVER_MM
            holes = place(BOARD_HOLES)
            ok &= np.max(np.stack([(holes - a) @ n for a, n in E]), axis=0).max(axis=1) <= -r_s
            idx = np.flatnonzero(ok)                              # the rest only where these leave room
            for Q in cuts:
                if len(idx):
                    idx = idx[depth(holes[idx], Q).min(axis=1) >= r_s + 0.5]
            for Q in behind:
                for (x0, y0), (x1, y1) in rects:
                    if not len(idx):
                        break
                    R = place([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])[idx]
                    apart = depth(R, Q).min(axis=1) > 0.0                        # Q's edges part them
                    Qb = (Q[None, :, :] - C[idx][:, None, :]) @ M + mid           # Q in the board's frame
                    apart |= ((Qb[:, :, 0].max(axis=1) <= x0) | (Qb[:, :, 0].min(axis=1) >= x1) |
                              (Qb[:, :, 1].max(axis=1) <= y0) | (Qb[:, :, 1].min(axis=1) >= y1))
                    idx = idx[apart]
            if not len(idx):
                continue
            k = int(idx[np.argmin(np.linalg.norm(C[idx], axis=1))])
            dist = float(np.linalg.norm(C[k]))
            if best is None or dist < best[0] - 1e-9:
                usb = -M[:, 0]
                best = (dist, {"centre": [round(float(v), 2) for v in C[k]], "angle_deg": ang,
                               "holes": [[round(float(v), 3) for v in p] for p in holes[k]],
                               "usb_faces": [round(float(v), 3) for v in usb]})
        return best[1] if best else None

    # --------------------------------------------------------------- sweeps

    def _sweeps(self) -> None:
        for sp in self.servos.values():
            child, parent = self.parts[sp.child], self.parts[sp.parent]
            lo, hi = sp.rot_deg
            # the child gives room to the servo case (and plug) it turns against (a link: before its rounding)
            Sc = sp.S_child
            for pc in _case_pieces(np.eye(4), sp.idler_horn):
                (child.relief if child.body[0] == "link" else child.negative).append(
                    f"{mm(Sc)} sweep_x({-hi:.3f}, {-lo:.3f}) {pc('CASE_CLEAR')}")
            # the parent gives room to everything the child carries: its pieces, its horns,
            # the servos it holds (case and plug), swept about this joint
            Sp = sp.S_parent
            to_child = inv(Sc)                      # child frame -> servo frame
            occupants = list(child.pieces) + _horn_pieces(sp)
            for h in child.holds:
                occupants += _case_pieces(h.S_parent, h.idler_horn)
            if sp.parent[0] == "palm" and sp.key[0] == "f":
                # a finger's base turns in its pocket in the palm (`_pocket`); past it the finger stops on
                # the palm, as in the simulator
                occupants = []
            for pc in occupants:
                stmt = f"{mm(Sp)} sweep_x({lo:.3f}, {hi:.3f}) {mm(to_child)} {pc('PART_CLEAR')}"
                if sp.parent[0] == "palm":
                    parent.swept_by.setdefault(sp.key[1] if sp.key[0] == "f" else -1, []).append(stmt)
                else:
                    parent.relief.append(stmt)
            if sp.yoke == "crossing":
                self._crossing_sweeps(sp)

    def _end_stops(self) -> None:
        """A finger's abduction stops (Martin, 12/01: "can we please have it
        on all the fingers so abduction isnt too crazy", of a ridge on one
        finger's base link that the pivoting part "can kind of slide over").
        The pivoting part's face toward the base link sweeps everything near
        the servo's mid-plane over the range, so only its corners reach past
        that, and a ridge left there is a sliver they ride over; and the base
        link's nearest wall stands about 25 mm from the axis and 17.5 either
        side, inside anything's sweep there. So the part after the joint gets
        a tongue toward the part before it, on the mid-plane (`TONGUE_MM`,
        servo frame), and the part before gets a lug either side (`LUG_MM`),
        from the arms of its own U toward the axis: the relief over the range
        (the tongue's sweep, the corners') carves each lug's face, which the
        tongue meets a few degrees past either end of the range."""
        (x0, x1), (y0, y1), hw = TONGUE_MM
        (ly0, ly1), (lz0, lz1) = LUG_MM
        for sp in self.servos.values():
            if not (sp.yoke == "crossing" and sp.parent[0] == "link"
                    and dv.joint_kind(self.hand, *sp.key[1:]) == "abduction"):
                continue
            child, parent = self.parts[sp.child], self.parts[sp.parent]
            S = mm(sp.S_child)
            piece: Piece = lambda g, S=S: (f"{S} box_lh([{x0} - ({g}), {y0} - ({g}), {-hw} - ({g})], "
                                           f"[{x1} + ({g}), {y1} + ({g}), {hw} + ({g})]);")
            child.pieces.append(piece)
            child.stops.append(piece("0"))
            Sp = mm(sp.S_parent)
            for sgn in (1, -1):
                z0, z1 = (lz0, lz1) if sgn > 0 else (-lz1, -lz0)
                # (running LUG_PAST_MM past the tongue both ways along the axis, where only the corners turn, so the
                # face the relief leaves stays joined to the U's arm: 1 mm left it an island on one finger)
                parent.stops.append(f"{Sp} box_lh([{x0 - LUG_PAST_MM}, {ly0}, {z0}], [{x1 + LUG_PAST_MM}, {ly1}, {z1}]);")

    def _crossing_sweeps(self, sp: ServoSpot) -> None:
        """Across a 0 mm link (joints j and j + 1 at one point): the part
        before joint j and link j + 1 turn against each other about both
        joints."""
        _, i, j = sp.key
        nxt = self.servos[("f", i, j + 1)]
        grand, far = self.parts[sp.parent], self.parts[nxt.child]
        lo1, hi1 = sp.rot_deg
        lo2, hi2 = nxt.rot_deg
        # the parent gives room to link j + 1, its horns and what it holds; the palm too, past the pocket it
        # gives the finger (Martin, 12/02: the thumb's second servo turned 90 degrees, "the next link/bracket
        # collides with the palm ... just carve out that area from the palm")
        Tn = inv(sp.S_child) @ nxt.S_parent          # servo j + 1's frame in servo j's
        occupants = list(far.pieces) + _horn_pieces(nxt)
        for h in far.holds:
            occupants += _case_pieces(h.S_parent, h.idler_horn)
        for pc in occupants:
            stmt = (f"{mm(sp.S_parent)} sweep_x2({_mat(Tn)}, {lo1:.3f}, {hi1:.3f}, {lo2:.3f}, "
                    f"{hi2:.3f}) {mm(inv(nxt.S_child))} {pc('PART_CLEAR')}")
            if sp.parent[0] == "palm":
                grand.swept_by.setdefault(i, []).append(stmt)
            else:
                grand.relief.append(stmt)
        # link j + 1 gives room to servo j's case, turning back about both joints: the
        # convex hull of what it takes from each piece, since the case grazes a face
        # in lobes there (Martin, 10/26: a bridge's edge looked bitten); cut before the
        # rounding, so its edges come out round (11/02)
        Tb = inv(nxt.S_parent) @ sp.S_child          # servo j's frame in servo j + 1's
        for pc in _case_pieces(np.eye(4), sp.idler_horn):
            sw = (f"{mm(nxt.S_child)} sweep_x2({_mat(Tb)}, {-hi2:.3f}, {-lo2:.3f}, {-hi1:.3f}, "
                  f"{-lo1:.3f}) {pc('CASE_CLEAR')}")
            far.relief += [f"hull() intersection() {{ {q} {sw} }}" for q in far.positive]

    # --------------------------------------------------------------- output

    def part_list(self) -> List[Part]:
        return list(self.parts.values()) + list(self.extras)
