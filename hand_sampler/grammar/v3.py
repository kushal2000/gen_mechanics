"""The v3 grammar (7 Nov 2026): link geometry only -- no servos -- and a generator that draws hands INSIDE a given v3
MAP-Elites cell (coevolution/evolution/descriptors_v3.py) instead of drawing at random and rejecting.

Geometry (the user's calls, 7 Nov: no real-world servo constraints, "just put link geometry"; links 2 cm wide;
fingers straight; links boxes, the fingertip a capsule):
  * every link a box LINK_WIDTH_MM x LINK_WIDTH_MM in section, from its joint to the next joint; the last link a
    capsule of the same width ending at the fingertip pad; a co-located knuckle's 0 mm link has no solid;
  * at q = 0 a finger is one straight line along its facing (tilted out of the plate where the tilt rule allows);
  * the palm a convex plate PALM_THICKNESS_MM thick: the hull of the finger bases grown by half a link width; the
    root frame (where the wrist attaches) at the palm's centroid;
  * clearance (q = 0): the convex distance (GJK) between every two solids that are not joint neighbours (nor the palm
    with a finger's first two bodies, nor two links across a co-located knuckle).

Rules:
  * 2-6 fingers; every finger 2-4 joints; hinges of two kinds only, flexion and abduction (no roll); after the base
    each joint's kind is flexion or abduction 50 / 50;
  * links of 30 / 40 / 50 mm; a 0 mm link only for a co-located base knuckle (a finger's first two joints a flexion
    and an abduction at the same point, in either order);
  * every finger of a hand has the same base type: 1-DOF, FE->AbAd (flexion first) or AbAd->FE;
  * a finger may tilt out of the plate (0 / 30 / 60 deg, never 90: a finger straight up has no direction in the plate
    and no layout) only on a 1-DOF base whose first joint is an abduction;
  * a finger may ROLL about its own length (ROLLS: the full circle on the 30 deg grid -- the axis direction sets which
    way flexion bends; seeds draw SEED_ROLLS, -90..90, the grasp-side half; 7 Nov, the user's call: opposable
    thumbs -- Wuji's is rolled ~60 deg): every joint axis turns about the link by the roll, so a joint's kind is
    relative to it -- flexion at the roll angle, abduction 90 deg from it (kind_of). The roll lives on v3.Finger and
    in the design dict ("roll"; v3.hand_to_dict / hand_from_dict -- the grammar's own serialiser drops it);
  * facings on the 30 deg grid; bases on a 20 mm grid within BASE_DISTANCE_MAX_MM of the palm centre; a finger may
    point any way in the plate (7 Nov, the user's call: no outward-facing rule -- an opposable thumb points across the
    palm; the clearance check rejects any finger that runs into the palm or another finger). The seed generator still
    draws outward-facing fingers; mutation may turn them inward.

`random_hand_in_cell(rng, cell)` fixes each descriptor where the hand is built: the finger count; per-finger joint
counts whose sum is in the cell's motor bin; the base type; finger facings with exactly the cell's largest angular gap;
bases (radial, or side by side on an edge for clustered facings); link lengths whose straight-finger reach lands in the
cell's reach bin. `build(hand, name, out_dir)` writes the URDF + spec the template scene loads; the seed script
re-checks every built hand's cell from its URDF (descriptors_v3.features), the ground truth.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import hand as gh

LINK_WIDTH_MM = 20.0
TIP_RADIUS_MM = LINK_WIDTH_MM / 2.0
PALM_THICKNESS_MM = 20.0
LINKS_MM = (30, 40, 50)
KNUCKLE_LINK_MM = 0
MIN_JOINTS, MAX_JOINTS = 2, 4
FLEX, ABD = (0, 0), (90, 0)
BASE_TYPES = ("kn1dof", "knFA", "knAF")
BASE_PITCH_MM = 20
BASE_RADII_MM = (20, 40, 60, 80)
EDGE_SPACINGS_MM = (20, 30, 40)
BASE_DISTANCE_MAX_MM = 90
KIND_RANGE_DEG = {"flex": (-30.0, 90.0), "abd": (-30.0, 30.0)}
VARIANT = "v3"


def configure(variant: str) -> None:
    """This process's grammar variant (default v3). "v4" (8 Nov 2026): every joint -30..90 deg, abduction too, so a
    joint's kind is only its axis -- which joints of a finger are parallel, which orthogonal; and each finger's last joint
    is a flexion. With equal ranges, flipping every kind of a finger and adding 90 deg to its roll is the same finger,
    so the last-joint rule drops the duplicate encoding and nothing else; it is the vendor classifier's convention
    (descriptors_v3.joint_kinds: flexion = parallel to the finger's last joint). Specs built under v4 say "V4"."""
    global VARIANT, BASE_PITCH_MM, LINKS_MM, ROLLS, SEED_ROLLS, EDGE_SPACINGS_MM
    if variant not in ("v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10"):
        raise ValueError(f"grammar variant must be v3 - v10, got {variant!r}")
    VARIANT = variant
    # v10 (29 Nov 2026): the finer grids the exact commercial replicas need (see V10_NOTES); v3 - v9 keep theirs
    BASE_PITCH_MM = 5 if variant == "v10" else 20
    EDGE_SPACINGS_MM = (25, 30, 40) if variant == "v10" else (20, 30, 40)
    LINKS_MM = tuple(range(15, 61, 5)) if variant == "v10" else (30, 40, 50)
    ROLLS = tuple(range(-165, 181, 15)) if variant == "v10" else tuple(range(-150, 181, 30))
    SEED_ROLLS = tuple(range(-90, 91, 15)) if variant == "v10" else (-90, -60, -30, 0, 30, 60, 90)
    KIND_RANGE_DEG["abd"] = (-30.0, 90.0) if variant in ("v4", "v5", "v6") else (-30.0, 30.0)
    # v7 (18 Nov 2026), from the replica-fidelity probes (a policy trained on the commercial hands, ~1 goal / episode on
    # them, scored ~0 on their grammar replicas until the replicas had real joint axes, real limits and the vendor
    # palm filtering): abduction back to +-30 deg, a twist ("roll", axis along the finger) joint allowed as a non-knuckle
    # finger's FIRST joint (Allegro's), and the palm filtered against each finger's first TWO links (build).
    if variant in ("v7", "v8", "v9", "v10"):
        KIND_RANGE_DEG["roll"] = (-30.0, 30.0)
    else:
        KIND_RANGE_DEG.pop("roll", None)


# v5 (14 Nov 2026): v4 plus a palm-width rule -- with 3+ fingers the palm outline (the bases' hull grown by half a link
# width) is at least PALM_MIN_WIDTH_MM across at its narrowest. v4's MAP-Elites archive kept every facing-layout cell
# while its bases slid onto a line (36% of gen-48 hands under 40 mm, the policy specialised to slivers); the six
# commercial replicas measure 58-71 mm. Layout cells are labelled by the spread of the facings (360 - the largest gap):
# spread0-120 is the human-like, one-sided layout.
PALM_MIN_WIDTH_MM = 50.0

V10_NOTES = """v10 (29 Nov 2026, the user's call: make the commercial hands expressible). The exact replicas (vendor positions,
lengths and axes in grammar parts, debug_outputs/coevolve/v9/commercial_exact_axes_canon) need what v9 cannot say:
Wuji's 15 mm knuckle links and fanned facings (352/1/8/14 deg), its thumb's skewed CMC axes ((24, 38) and (120, -3) deg
from the roll), LEAP's 19 / 22 / 62 mm thumb links, XHand's -75 deg roll, Tesollo's / Allegro's elevated and twist axes;
and v9's snapped Wuji replica packed four fingers shoulder to shoulder (20 mm links on a 20 mm pitch, abduction blocked
at 1 deg). v10 = v9 plus:
  * facing, tilt and roll on a 15 deg grid (ANGLE_GRID_DEG; 30 before);
  * bases on a 5 mm grid (BASE_PITCH_MM; 20 before) -- with 20 mm links and the 2 mm finger gap below, a 10 mm grid
    leaves Wuji's 22.5 mm pitch only 30 mm; seeds' side-by-side spacings 25 / 30 / 40 mm (20 / 30 / 40 before);
  * links 15-60 mm in 5 mm steps (LINKS_MM; 30 / 40 / 50 before), under 25 mm only as a finger's first link (a base
    stub; all-15 mm fingers drew 22% stubs), the knuckle's 0 mm unchanged;
  * any joint but the last may be SKEWED: its axis anywhere on the 30 deg grid relative to the finger's roll,
    (roll + a, e) with e in -60..60 (kind "skew"; its range that of the nearest of flexion / abduction, kind_near), or a
    twist (roll joint, e = +-90) at any position but the last; the last joint stays a flexion;
  * solids of different fingers at least FINGER_GAP_MM = 2 mm apart at q = 0 (touching was allowed)."""
FINGER_GAP_MM = 2.0
SHORT_LINK_MM = 25           # v10: a link under this only as a finger's FIRST link (a base stub: Wuji 15, Allegro 16, XHand 18)
SKEW_REL_DEG = (30, 60, 120, 150)          # v10 seeds / add_joint: a skew joint's azimuth past the roll (elevation 0)
SKEW_EL_DEG = (-60, -30, 30, 60)           # ... or a flexion / abduction tipped toward the link by this much
P_SKEW_SEED = 0.15                         # v10 seeds: each non-base, non-last joint skewed with this probability


def angle_grid() -> int:
    """The angle grid for facing / tilt / roll: 15 deg under v10, the grammar's 30 before."""
    return 15 if VARIANT == "v10" else gh.GRID_DEG
EDGE_DEPTHS_MM = (0, 20, 40, 60)          # v5: each base of a clustered layout set back by one of these (a curved row)


# v9 (23 Nov 2026): fingers point away from the palm. v5 / v7 archives drifted to fingers pointing sideways / back over
# the palm (outwardness, a finger's direction dotted with its base's direction from the palm centre: seeds 0.92, the
# top evolved designs 0.38 -- cages the co-evolved policy learned to use; v7 top-300: 117 hands with >= 2 such
# fingers). Every commercial hand has all fingers but at most one (the thumb) at >= 0.23. Rule: at most one finger
# below OUTWARD_MIN.
OUTWARD_MIN = 0.0         # pointing back over the palm (the Wuji grid replica has fingers at 0.02 and 0.14)


def outwardness(hand) -> List[float]:
    c = palm_centre_mm(hand)
    out = []
    for f in hand.fingers:
        b = np.array([f.y - c[0], f.z - c[1]], float)
        d = np.array([math.sin(math.radians(f.facing)), math.cos(math.radians(f.facing))])
        out.append(float(d @ b / (np.linalg.norm(b) + 1e-9)))
    return out


PALM_MIN_ASPECT = 0.5    # v9 (23 Nov): palm narrowest width / longest extent, 3+ fingers -- v7's top designs were
                         # rakes (0.36: a long thin plate, fingers along one edge); commercial hands 0.74 (p10 0.6)


def palm_aspect(hand_or_bases) -> float:
    """The palm outline's narrowest width over its longest extent (its diameter)."""
    if isinstance(hand_or_bases, gh.Hand):
        P = palm_outline_mm(hand_or_bases)
    else:
        P = palm_outline_mm(gh.Hand(fingers=tuple(gh.Finger(y=int(y), z=int(z)) for y, z in hand_or_bases)))
    diam = float(np.max(np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)))
    return palm_min_width_mm(hand_or_bases) / max(diam, 1e-9)


def palm_min_width_mm(hand_or_bases) -> float:
    """The palm outline's narrowest width (rotating calipers over its hull edges)."""
    if isinstance(hand_or_bases, gh.Hand):
        P = palm_outline_mm(hand_or_bases)
    else:
        P = palm_outline_mm(gh.Hand(fingers=tuple(gh.Finger(y=int(y), z=int(z)) for y, z in hand_or_bases)))
    best = float("inf")
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        nrm = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)
        d = P @ nrm
        best = min(best, float(d.max() - d.min()))
    return best
ROLLS = tuple(range(-150, 181, 30))             # the full circle: the axis DIRECTION sets which way +q bends
SEED_ROLLS = (-90, -60, -30, 0, 30, 60, 90)     # seeds: the half that bends toward the grasp side


def wrap_roll(r: int) -> int:
    """A roll into (-180, 180]."""
    r = ((int(r) + 180) % 360) - 180
    return 180 if r == -180 else r


@dataclass(frozen=True)
class Finger(gh.Finger):
    """A grammar finger plus its roll about its own length (deg) and (v6) its link width (mm)."""
    roll: int = 0
    width: int = 20
    part: str = ""             # v7 (18 Nov 2026): "<hand>/f<i>" -- this finger's links built from that commercial finger's
                               # real link geometry (debug_outputs/coevolve/v7/parts.json), scaled to each link's length


LINK_WIDTHS_V6 = (20, 30, 40)    # v6 (16 Nov 2026): finger thickness a design choice -- a policy trained on 20 mm fingers
                                 # lost the pen on 30-40 mm ones (the commercial hands' bulk)


def width_of(f) -> int:
    return int(getattr(f, "width", 20))


def part_of(f) -> str:
    return str(getattr(f, "part", "") or "")


PARTS_PATH = Path(__file__).resolve().parents[2] / "debug_outputs/coevolve/v7/parts.json"
_PARTS: dict = {}


def parts_lib() -> dict:
    if not _PARTS:
        import json as _json
        _PARTS.update(_json.loads(PARTS_PATH.read_text()))
    return _PARTS


def part_link(template: str, j: int, n: int) -> dict:
    """The library link a grammar finger's link j (of n) takes from template finger "<hand>/f<i>": the same index when
    the finger has the template's link count, else first -> first, last -> last, the rest -> the template's middles."""
    lib = parts_lib()
    nt = lib[f"{template}/0"]["n_links"]
    if n == nt:
        k = j
    elif j == 0:
        k = 0
    elif j == n - 1:
        k = nt - 1
    else:
        k = min(j, nt - 2) if nt > 2 else nt - 1
    return lib[f"{template}/{k}"]


def part_vertices_mm(f, j: int, L: float):
    """Library part of finger f's link j, scaled to length L (mm), in the LINK frame (x along the link, z the finger's
    rolled flexion axis): a list of (V (k, 3) mm, faces)."""
    pl = part_link(part_of(f), j, len(f.joints))
    sx = L / pl["length_mm"] if pl["length_mm"] > 1e-6 else 1.0
    x = np.array([1.0, 0.0, 0.0]); z = np.asarray(gh.axis_unit(axis_for("flex", roll_of(f))), float)
    z = z - (z @ x) * x; z /= np.linalg.norm(z); y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)                            # canonical (x, y, z) -> link frame
    out = []
    for m in pl["meshes"]:
        V = np.asarray(m["v"], float) * np.array([sx, 1.0, 1.0])
        out.append((V @ R.T, np.asarray(m["f"], int)))
    return out


def roll_of(f) -> int:
    return int(getattr(f, "roll", 0))


def axis_for(kind: str, roll: int) -> Tuple[int, int]:
    """A joint axis (az, el) in the link frame: flexion at the roll angle about the link, abduction 90 deg from it
    (gh.axis_unit: az turns the axis from z toward y about the link)."""
    if kind == "roll":
        return (int(roll), 90)                             # along the link (axis_unit: elevation 90)
    return (int(roll) + (0 if kind == "flex" else 90), 0)


def kind_of(f, jt) -> str:
    """'flex' / 'abd' relative to the finger's roll, or 'bad' (off the two lines, or tipped toward the link). v10: also
    'roll' at elevation -90, and 'skew' for any other axis on the 30 deg grid with |elevation| <= 60."""
    if jt.axis[1] == 90 or (VARIANT == "v10" and jt.axis[1] == -90):
        return "roll"
    if jt.axis[1] != 0:
        if VARIANT == "v10" and int(jt.axis[1]) % 30 == 0 and abs(int(jt.axis[1])) <= 60 and int(jt.axis[0]) % 30 == 0:
            return "skew"
        return "bad"
    rel = (int(jt.axis[0]) - roll_of(f)) % 180
    if VARIANT == "v10" and rel not in (0, 90):
        return "skew" if (int(jt.axis[0]) - roll_of(f)) % 30 == 0 else "bad"
    return "flex" if rel == 0 else ("abd" if rel == 90 else "bad")


def kind_near(f, jt) -> str:
    """v10: a joint's nearest kind -- 'roll' past 45 deg elevation, else 'flex' / 'abd' by the azimuth past the roll
    (ties to flexion). Equal to kind_of for every non-skew joint."""
    k = kind_of(f, jt)
    if k != "skew":
        return k
    if abs(int(jt.axis[1])) > 45:
        return "roll"
    rel = (int(jt.axis[0]) - roll_of(f)) % 180
    return "flex" if min(rel, 180 - rel) <= abs(rel - 90) else "abd"


def range_kind(f, jt) -> str:
    """The KIND_RANGE_DEG key a joint's limits come from: kind_of, or a skew joint's nearest kind (v10)."""
    k = kind_of(f, jt)
    return kind_near(f, jt) if k == "skew" else k


def as_v3(f, roll: Optional[int] = None, width: Optional[int] = None, part: Optional[str] = None) -> Finger:
    return Finger(y=f.y, z=f.z, facing=f.facing, tilt=f.tilt, joints=f.joints,
                  roll=roll_of(f) if roll is None else int(roll), width=width_of(f) if width is None else int(width),
                  part=part_of(f) if part is None else str(part))


def hand_to_dict(hand: gh.Hand) -> dict:
    d = gh.hand_to_dict(hand)
    for fd, f in zip(d["fingers"], hand.fingers):
        fd["roll"] = roll_of(f)
        if width_of(f) != 20:                              # only v6 writes it: older designs keep their exact keys
            fd["width"] = width_of(f)
        if part_of(f):                                     # only v7 writes it
            fd["part"] = part_of(f)
    return d


def hand_from_dict(d: dict) -> gh.Hand:
    h = gh.hand_from_dict(d)
    return gh.Hand(fingers=tuple(as_v3(f, fd.get("roll", 0), fd.get("width", 20), fd.get("part", ""))
                                 for f, fd in zip(h.fingers, d["fingers"])))
MAX_TILT_DEG = 60
MM = 1e-3

# dynamics: the grammar hands' (urdf_export), unchanged
STIFFNESS, DAMPING, ARMATURE = 3.0, 0.0775033248319064, 0.00058
EFFORT, VELOCITY, DENSITY, FRICTION = 0.5, 5.0, 1750.0, 0.5


# ------------------------------------------------------------------ geometry (palm frame: x the normal, y / z the plate)
def finger_frame(f: gh.Finger) -> np.ndarray:
    """3x3, columns (along the finger, abduction axis, flexion axis) in the palm frame at q = 0. +flexion bends
    toward +x (the grasp side); the tilt turns the finger about its flexion axis toward +x."""
    fa, t = math.radians(f.facing), math.radians(f.tilt)
    d = np.array([0.0, math.sin(fa), math.cos(fa)])
    n = np.array([1.0, 0.0, 0.0])
    zf = np.cross(d, n)                                   # flexion axis: in the plate, square to the finger
    d_t = math.cos(t) * d + math.sin(t) * n
    n_t = np.cross(zf, d_t)                               # abduction axis, tilted with the finger
    return np.column_stack([d_t, n_t, zf])


def finger_solids_mm(f: gh.Finger, centre_yz=(0.0, 0.0)) -> List[Optional[Tuple[np.ndarray, float]]]:
    """Each link's solid at q = 0 (palm frame, mm, relative to the palm centre) as (points, radius) for the convex
    distance: a box's 8 corners (radius 0), the fingertip capsule's two segment ends (radius TIP_RADIUS_MM); None for a
    0 mm link."""
    B = finger_frame(f)
    d, a0, z0 = B[:, 0], B[:, 1], B[:, 2]
    rr = math.radians(roll_of(f))
    z = math.cos(rr) * z0 + math.sin(rr) * a0               # the box turns with the roll (as the joint axes do)
    a = math.cos(rr) * a0 - math.sin(rr) * z0
    p = np.array([0.0, f.y - centre_yz[0], f.z - centre_yz[1]])
    w = width_of(f) / 2.0
    out = []
    n = len(f.joints)
    for j, jt in enumerate(f.joints):
        q = p + jt.length * d
        if part_of(f) and jt.length > 0:                  # v7: the real part's vertices (one convex body per link)
            pts = np.concatenate([V for V, _ in part_vertices_mm(f, j, float(jt.length))])
            out.append((p + pts @ B.T, 0.0))
            p = q
            continue
        if jt.length == 0:
            out.append(None)
        elif j == n - 1:
            r = width_of(f) / 2.0
            out.append((np.array([p + min(r, jt.length / 2) * d, q - min(r, jt.length / 2) * d]), r))
        else:
            corners = np.array([e + sa * w * a + sz * w * z for e in (p, q) for sa in (-1, 1) for sz in (-1, 1)])
            out.append((corners, 0.0))
        p = q
    return out


def fingertip_mm(f: gh.Finger, centre_yz=(0.0, 0.0)) -> np.ndarray:
    B = finger_frame(f)
    return np.array([0.0, f.y - centre_yz[0], f.z - centre_yz[1]]) + sum(j.length for j in f.joints) * B[:, 0]


def palm_outline_mm(hand: gh.Hand, n_pts: int = 16) -> np.ndarray:
    """The palm's outline in the plate (y, z): the convex hull of the bases grown by half a link width."""
    from scipy.spatial import ConvexHull
    ang = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    pts = np.concatenate([np.array([f.y, f.z], float) + (width_of(f) / 2.0) * ring for f in hand.fingers])
    return pts[ConvexHull(pts).vertices]


def palm_centre_mm(hand: gh.Hand) -> np.ndarray:
    """The palm outline's area centroid (y, z)."""
    P = palm_outline_mm(hand)
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2.0
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6.0 * A)


CONTACT_TOL_MM = 0.5            # solids exactly touching (e.g. 20 mm links on a 20 mm base grid) are not overlapping


def clear(hand: gh.Hand, gap_mm: float = -CONTACT_TOL_MM) -> bool:
    """No two solids that are not joint neighbours closer than `gap_mm` at q = 0 (negative: overlapping by more than
    that); the palm counts as a solid against every finger body past each finger's first two."""
    from .viability import gjk_distance
    c = palm_centre_mm(hand)
    P = palm_outline_mm(hand) - c
    h = PALM_THICKNESS_MM / 2.0
    palm = np.concatenate([np.column_stack([np.full(len(P), -h), P]), np.column_stack([np.full(len(P), h), P])])
    solids = []                                          # (finger, link index, points, radius)
    for i, f in enumerate(hand.fingers):
        for j, s in enumerate(finger_solids_mm(f, c)):
            if s is not None:
                solids.append((i, j, s[0], s[1]))
    for i, j, pts, r in solids:     # the palm vs every finger body but the first (and the second behind a knuckle)
        f = hand.fingers[i]
        if j == 0 or (j == 1 and f.joints[0].length == 0):
            continue
        if gjk_distance(palm, pts) - r < gap_mm:
            return False
    for a in range(len(solids)):
        for b in range(a + 1, len(solids)):
            ia, ja, pa, ra = solids[a]
            ib, jb, pb, rb = solids[b]
            if ia == ib:
                lo = min(ja, jb)
                if abs(ja - jb) <= 1:
                    continue
                if abs(ja - jb) == 2 and hand.fingers[ia].joints[lo + 1].length == 0:
                    continue                             # neighbours across a co-located knuckle
            g = FINGER_GAP_MM if (VARIANT == "v10" and ia != ib) else gap_mm
            if gjk_distance(pa, pb) - ra - rb < g:
                return False
    return True


# ------------------------------------------------------------------ the v3 rules
def base_type(f: gh.Finger) -> str:
    j = f.joints
    if len(j) >= 2 and j[0].length == KNUCKLE_LINK_MM:
        k0, k1 = (kind_near(f, j[0]), kind_near(f, j[1])) if VARIANT == "v10" else (kind_of(f, j[0]), kind_of(f, j[1]))
        if (k0, k1) == ("flex", "abd"):
            return "knFA"
        if (k0, k1) == ("abd", "flex"):
            return "knAF"
        return "bad"
    return "kn1dof"


MUTANT_SLACK_DEG = 30          # mutants (as v2's mutation rules): a finger may point up to 30 deg past tangential
MUTANT_BASE_DISTANCE_MM = 110  # ... and its base sit up to 110 mm from the palm centre -- the centroid moves with edits


def violations(hand: gh.Hand, slack_deg: float = 0.0, max_base_mm: float = BASE_DISTANCE_MAX_MM) -> List[str]:
    out = []
    if not (2 <= len(hand.fingers) <= 6):
        return [f"{len(hand.fingers)} fingers (2-6)"]
    types, bases = set(), set()
    c = palm_centre_mm(hand)
    for i, f in enumerate(hand.fingers):
        if not (MIN_JOINTS <= len(f.joints) <= MAX_JOINTS):
            out.append(f"finger {i}: {len(f.joints)} joints ({MIN_JOINTS}-{MAX_JOINTS})")
        if f.facing % angle_grid() or f.tilt % angle_grid():
            out.append(f"finger {i}: facing / tilt off the {angle_grid()} deg grid")
        t = base_type(f)
        types.add(t)
        if t == "bad":
            out.append(f"finger {i}: a 0 mm base link that is not a flexion / abduction knuckle")
        if roll_of(f) not in ROLLS:
            out.append(f"finger {i}: roll {roll_of(f)} (one of {ROLLS})")
        if VARIANT in ("v4", "v5", "v6", "v7", "v8", "v9", "v10") and f.joints and kind_of(f, f.joints[-1]) != "flex":
            out.append(f"finger {i}: last joint {kind_of(f, f.joints[-1])} (v4: a flexion)")
        first = (kind_near if VARIANT == "v10" else kind_of)(f, f.joints[0]) if f.joints else None
        if f.tilt != 0 and not (t == "kn1dof" and first == "abd"):
            out.append(f"finger {i}: tilt {f.tilt} on a {t} base (only a 1-DOF base with an abduction first)")
        if not (0 <= f.tilt <= MAX_TILT_DEG):
            out.append(f"finger {i}: tilt {f.tilt} outside 0-{MAX_TILT_DEG}")
        if math.hypot(f.y - c[0], f.z - c[1]) > max_base_mm:
            out.append(f"finger {i}: base {math.hypot(f.y - c[0], f.z - c[1]):.0f} mm from the palm centre")
        if (f.y, f.z) in bases:
            out.append(f"finger {i}: base shared with another finger")
        bases.add((f.y, f.z))
        for j, jt in enumerate(f.joints):
            if kind_of(f, jt) == "roll" and not (VARIANT in ("v7", "v8", "v9") and j == 0 and jt.length != 0) \
                    and not (VARIANT == "v10" and j < len(f.joints) - 1):
                out.append(f"finger {i} joint {j}: a twist joint (v7: only a non-knuckle finger's first joint; "
                           f"v10: any but the last)")
            if jt.type != "hinge" or kind_of(f, jt) == "bad":
                out.append(f"finger {i} joint {j}: {jt.type} {jt.axis} at roll {roll_of(f)} "
                           f"(flexion / abduction hinges only)")
            if jt.length == 0 and not (j == 0 and t in ("knFA", "knAF")):
                out.append(f"finger {i} joint {j}: 0 mm link off the base knuckle")
            elif jt.length != 0 and jt.length not in LINKS_MM:
                out.append(f"finger {i} joint {j}: link {jt.length} mm (one of {LINKS_MM})")
            elif VARIANT == "v10" and 0 < jt.length < SHORT_LINK_MM and j != 0:
                out.append(f"finger {i} joint {j}: link {jt.length} mm (v10: under {SHORT_LINK_MM} mm only as the first)")
    if len(types) > 1:
        out.append(f"mixed base types {sorted(types)}")
    if VARIANT in ("v9", "v10") and len(hand.fingers) >= 3 and palm_aspect(hand) < PALM_MIN_ASPECT - 1e-6:
        out.append(f"palm aspect {palm_aspect(hand):.2f} (v9: >= {PALM_MIN_ASPECT})")
    if VARIANT in ("v9", "v10") and sum(o < OUTWARD_MIN for o in outwardness(hand)) > 1:
        out.append(f"{sum(o < OUTWARD_MIN for o in outwardness(hand))} fingers not pointing away from the palm "
                   f"(v9: at most one, the thumb)")
    if VARIANT in ("v5", "v6", "v7", "v8", "v9", "v10") and len(hand.fingers) >= 3 and palm_min_width_mm(hand) < PALM_MIN_WIDTH_MM - 1e-6:
        out.append(f"palm {palm_min_width_mm(hand):.0f} mm across at its narrowest (v5: >= {PALM_MIN_WIDTH_MM:.0f})")
    return out


def valid(hand: gh.Hand, mutant: bool = False) -> bool:
    """The v3 rules and the clearance; `mutant`: the relaxed priors (MUTANT_SLACK_DEG, MUTANT_BASE_DISTANCE_MM)."""
    v = violations(hand, MUTANT_SLACK_DEG, MUTANT_BASE_DISTANCE_MM) if mutant else violations(hand)
    return not v and clear(hand)


def centred(hand: gh.Hand) -> gh.Hand:
    """The hand moved by whole mm so the palm's centroid is at the origin."""
    c = np.round(palm_centre_mm(hand)).astype(int)
    if not c.any():
        return hand
    return gh.Hand(fingers=tuple(replace(f, y=int(f.y - c[0]), z=int(f.z - c[1])) for f in hand.fingers))  # keeps roll


# ------------------------------------------------------------------ design-level descriptors (fast; the URDF is exact)
def design_gap_deg(hand: gh.Hand) -> float:
    a = np.sort(np.mod([f.facing for f in hand.fingers], 360.0))
    return float(np.diff(np.concatenate([a, a[:1] + 360.0])).max()) if len(a) > 1 else 360.0


def design_reach_mm(hand: gh.Hand) -> float:
    c = palm_centre_mm(hand)
    return float(max(np.linalg.norm(fingertip_mm(f, c)) for f in hand.fingers))


def design_features(hand: gh.Hand) -> dict:
    return {"fingers": len(hand.fingers), "motors": sum(len(x.joints) for x in hand.fingers),
            "gap": design_gap_deg(hand), "reach_mm": design_reach_mm(hand),
            "knuckles_fa": sum(base_type(x) == "knFA" for x in hand.fingers),
            "knuckles_af": sum(base_type(x) == "knAF" for x in hand.fingers),
            "min_joints_per_finger": min(len(x.joints) for x in hand.fingers),
            "max_joints_per_finger": max(len(x.joints) for x in hand.fingers)}


# ------------------------------------------------------------------ the cell-conditioned generator
def parse_cell(cell: str) -> dict:
    """'f5_m18-20_gap240-360_knFA_mid' -> its pieces (descriptors_v3.cell's format)."""
    from coevolution.evolution import descriptors_v3 as d3
    f, m, gap, kn, rc = cell.split("_")
    lo, hi = (int(x) for x in m[1:].split("-"))
    if gap.startswith("spread"):                          # v5 labels: the same bins named by spread = 360 - gap
        li = d3.LAYOUT_SPREAD_NAMES.index(gap)
        g0, g1 = d3.LAYOUT_EDGES[li], d3.LAYOUT_EDGES[li + 1]
    else:
        g0, g1 = (float(x) for x in gap[3:].split("-"))
    ri = d3.REACH_NAMES.index(rc)
    return {"fingers": int(f[1:]), "motors": (lo, hi), "gap": (g0, g1), "base": kn,
            "reach": (d3.REACH_EDGES[ri], d3.REACH_EDGES[ri + 1])}


def _joint_counts(rng, n, lo, hi) -> Optional[List[int]]:
    for _ in range(200):
        js = [int(x) for x in rng.integers(MIN_JOINTS, MAX_JOINTS + 1, size=n)]
        if lo <= sum(js) <= hi:
            return js
    return None


def _facings(rng, n, g0, g1) -> Optional[List[int]]:
    """n facings on the 30 deg grid whose largest neighbouring gap G is in [g0, g1) (all other gaps <= G)."""
    step = angle_grid()
    Gs = [G for G in range(0, 361, step) if g0 <= G < g1 and G * n >= 360]
    if not Gs or n < 2:
        return None
    for _ in range(400):
        G = int(rng.choice(Gs))
        rest = 360 - G
        if rest < 0 or rest > (n - 1) * G:
            continue
        parts = np.zeros(n - 1, int)
        ok_all = True
        for _ in range(rest // step):
            ok = [i for i in range(n - 1) if (parts[i] + 1) * step <= G]
            if not ok:
                ok_all = False
                break
            parts[int(rng.choice(ok))] += 1
        if not ok_all:
            continue
        gaps = [G] + [int(p) * step for p in parts]
        gaps = [gaps[i] for i in rng.permutation(n)]
        a = int(rng.integers(0, 360 // step)) * step
        fac = []
        for g in gaps:
            fac.append(a % 360)
            a += g
        return fac
    return None


def _snap(v: float) -> int:
    return int(round(v / BASE_PITCH_MM) * BASE_PITCH_MM)


def _edge_bases(rng, facings) -> Optional[List[Tuple[int, int]]]:
    """Clustered facings: bases side by side on a line square to the fingers' mean facing, ordered by facing."""
    a = np.radians(np.asarray(facings, float))
    mean = math.atan2(np.sin(a).mean(), np.cos(a).mean())
    r = int(rng.choice(BASE_RADII_MM))
    s = int(rng.choice(EDGE_SPACINGS_MM))
    d = np.array([math.sin(mean), math.cos(mean)])
    t = np.array([d[1], -d[0]])
    rel = [((f - math.degrees(mean) + 180) % 360) - 180 for f in facings]
    pos = [None] * len(facings)
    for k, i in enumerate(np.argsort(rel)):
        q = r * d + (k - (len(facings) - 1) / 2.0) * s * t
        if VARIANT in ("v5", "v6", "v7", "v8", "v9", "v10"):                       # a curved / staggered row, so the palm has width
            q = q - float(rng.choice(EDGE_DEPTHS_MM)) * d
        pos[i] = (_snap(q[0]), _snap(q[1]))
    return pos if len(set(pos)) == len(pos) else None


def _bases(rng, facings) -> Optional[List[Tuple[int, int]]]:
    a = np.sort(np.mod(facings, 360))
    span = 360 - float(np.diff(np.concatenate([a, a[:1] + 360])).max()) if len(a) > 1 else 0.0
    if span <= 180 and rng.random() < 0.5:
        return _edge_bases(rng, facings)
    r = int(rng.choice(BASE_RADII_MM))
    out, used = [], set()
    for fa in facings:
        ang = math.radians(fa)
        y, z = _snap(r * math.sin(ang)), _snap(r * math.cos(ang))
        step = 0
        while (y, z) in used and step < 8:
            step += 1
            sgn = 1 if step % 2 else -1
            y, z = _snap(y + sgn * BASE_PITCH_MM * math.cos(ang)), _snap(z - sgn * BASE_PITCH_MM * math.sin(ang))
        if (y, z) in used:
            return None
        used.add((y, z))
        out.append((y, z))
    return out


def _chain(rng, nj: int, base: str, roll: int = 0) -> List[gh.Joint]:
    if base == "knFA":
        kinds, lens = ["flex", "abd"], [KNUCKLE_LINK_MM]
    elif base == "knAF":
        kinds, lens = ["abd", "flex"], [KNUCKLE_LINK_MM]
    else:
        if VARIANT in ("v7", "v8", "v9", "v10") and rng.random() < 0.25:
            kinds, lens = ["roll"], []
        else:
            kinds, lens = ["flex" if rng.random() < 0.5 else "abd"], []
    while len(kinds) < nj:
        kinds.append("flex" if rng.random() < 0.5 else "abd")   # 50 / 50 after the base
    if VARIANT in ("v4", "v5", "v6", "v7", "v8", "v9", "v10"):
        kinds[-1] = "flex"                                        # v4: the last joint a flexion (a knFA finger: 3+ joints)
    while len(lens) < nj:
        lens.append(int(rng.choice(LINKS_MM)))
    axes = [axis_for(k, roll) for k in kinds]
    if VARIANT == "v10":                                          # v10: some middle joints skewed (never the base pair / last)
        start = 2 if base in ("knFA", "knAF") else 1
        for j in range(start, nj - 1):
            if rng.random() < P_SKEW_SEED:
                axes[j] = skew_axis(rng, kinds[j], roll)
    return [gh.Joint("hinge", ax, L) for ax, L in zip(axes, lens)]


def skew_axis(rng, kind: str, roll: int) -> Tuple[int, int]:
    """v10: a skew axis near `kind` -- the azimuth turned past the roll (SKEW_REL_DEG) or the axis tipped toward the link
    (SKEW_EL_DEG), half and half."""
    if rng.random() < 0.5:
        return (int(roll) + int(rng.choice(SKEW_REL_DEG)), 0)
    return (axis_for(kind, roll)[0], int(rng.choice(SKEW_EL_DEG)))


def _tilt(rng, base: str, first_kind: str) -> int:
    """0 unless the base is 1-DOF with an abduction first; then 0 / 30 / 60."""
    if base != "kn1dof" or first_kind != "abd":
        return 0
    return int(rng.choice(range(0, MAX_TILT_DEG + 1, angle_grid())))


def _centred_bases(bases) -> np.ndarray:
    """The bases (y, z) moved so the palm outline's centroid (which depends on the bases only) is at the origin."""
    hand = gh.Hand(fingers=tuple(gh.Finger(y=int(y), z=int(z)) for y, z in bases))
    c = np.round(palm_centre_mm(hand)).astype(int)
    return np.asarray(bases, float) - c


def _bases_ok(B: np.ndarray, facings, width: float = LINK_WIDTH_MM) -> bool:
    """Base-level rules, before any chain is drawn: distinct, within BASE_DISTANCE_MAX_MM of the palm centre, facing
    outward, and neighbouring bases at least a link width apart."""
    if len({(int(y), int(z)) for y, z in B}) < len(B):
        return False
    for (y, z), fa in zip(B, facings):
        if math.hypot(y, z) > BASE_DISTANCE_MAX_MM:
            return False
        a = math.radians(fa)
        if math.sin(a) * y + math.cos(a) * z < -0.5:
            return False
    d = np.linalg.norm(B[:, None, :] - B[None, :, :], axis=-1)
    np.fill_diagonal(d, 1e9)
    if VARIANT in ("v5", "v6", "v7", "v8", "v9", "v10") and len(B) >= 3 and palm_min_width_mm(B) < PALM_MIN_WIDTH_MM - 1e-6:
        return False                                      # v5's palm rule depends on the bases only: checked here
    if VARIANT in ("v9", "v10") and len(B) >= 3 and palm_aspect(B) < PALM_MIN_ASPECT - 1e-6:
        return False                                      # v9: no rakes (bases only, so here too)
    return bool(d.min() >= width)


def _length_range(b: np.ndarray, fa: float, tilt: float, r_hi: float) -> float:
    """The longest straight finger from base b (palm frame, relative to the centre) at facing fa / tilt whose tip stays
    closer than r_hi to the centre: |b + L u|^2 < r_hi^2, u the unit finger direction (monotone in L when outward)."""
    a, t = math.radians(fa), math.radians(tilt)
    u = np.array([0.0, math.cos(t) * math.sin(a), math.cos(t) * math.cos(a)])
    bb = np.array([0.0, b[0], b[1]])
    p = float(bb @ u)
    disc = p * p - (bb @ bb - r_hi * r_hi)
    return -p + math.sqrt(disc) if disc > 0 else -1.0


def _tip_dist(b, fa, tilt, L) -> float:
    a, t = math.radians(fa), math.radians(tilt)
    u = np.array([0.0, math.cos(t) * math.sin(a), math.cos(t) * math.cos(a)])
    return float(np.linalg.norm(np.array([0.0, b[0], b[1]]) + L * u))


def _totals(n_links: int, short_first: bool = True) -> List[int]:
    """Every total length n_links links of LINKS_MM can make (on the 10 mm grid; v10: 5 mm, and only the first link
    may be short -- `short_first` False when the first link follows a 0 mm knuckle)."""
    if VARIANT == "v10":
        if not n_links:
            return [0]
        lo = (min(LINKS_MM) if short_first else SHORT_LINK_MM) + SHORT_LINK_MM * (n_links - 1)
        return list(range(lo, max(LINKS_MM) * n_links + 1, 5))
    return list(range(min(LINKS_MM) * n_links, max(LINKS_MM) * n_links + 1, 10)) if n_links else [0]


def _split(rng, total: int, n_links: int, short_first: bool = True) -> List[int]:
    """n_links links of LINKS_MM summing to `total`, uniformly among the ordered splits (v10: only the first may be
    short, and only with `short_first`)."""
    splits = _splits(total, n_links)
    if VARIANT == "v10":
        splits = [c for c in splits if all(L >= SHORT_LINK_MM for L in c[(1 if short_first else 0):])]
    return list(splits[int(rng.integers(len(splits)))])


_SPLITS: dict = {}


def _splits(total: int, n_links: int) -> list:
    """Every ordered n_links-tuple of LINKS_MM summing to total (cached per grid: v10 has 10 lengths)."""
    key = (LINKS_MM, total, n_links)
    if key not in _SPLITS:
        _SPLITS[key] = [c for c in __import__("itertools").product(LINKS_MM, repeat=n_links) if sum(c) == total]
    return _SPLITS[key]


def random_hand_in_cell(rng: np.random.Generator, cell: str, attempts: int = 200) -> Optional[gh.Hand]:
    """A v3-valid hand in `cell`, or None. Solved where it can be, retried only where it cannot:
      1. joint counts summing into the motor bin, skipping any whose shortest fingers already overshoot the reach bin;
      2. facings with exactly the cell's largest gap (constructed);
      3. bases, centred on the palm's centroid and checked (distinct, in range, outward, a link width apart) before
         any chain -- only the bases are redrawn on failure;
      4. chain kinds and tilts; then each finger's total length SOLVED from the reach bin (the tip distance is monotone
         in the length for an outward finger): every tip short of the bin's top, at least one at its bottom or past it,
         each total one the link grid can make; the totals split into links;
      5. the full rules and the clearance check (the only rejection left that the construction does not rule out)."""
    from coevolution.evolution import descriptors_v3 as d3
    c = parse_cell(cell)
    n, (mlo, mhi), (g0, g1), base, (r0, r1) = c["fingers"], c["motors"], c["gap"], c["base"], c["reach"]
    nlinks = (lambda nj: nj - 1) if base in ("knFA", "knAF") else (lambda nj: nj)
    jmin = 3 if (VARIANT in ("v4", "v5", "v6", "v7", "v8", "v9", "v10") and base == "knFA") else MIN_JOINTS    # v4: F, A, ..., F
    comps = [js for js in __import__("itertools").product(range(jmin, MAX_JOINTS + 1), repeat=n)
             if mlo <= sum(js) <= mhi]
    if not comps:
        return None
    W = int(rng.choice(LINK_WIDTHS_V6)) if VARIANT == "v6" else int(LINK_WIDTH_MM)   # once per call: no bias to 20
    for _ in range(attempts):
        js = list(comps[int(rng.integers(len(comps)))])
        fac = _facings(rng, n, g0, g1)
        if fac is None:
            return None
        B = None
        for _ in range(30):
            raw = _bases(rng, fac)
            if raw is None:
                continue
            Bc = _centred_bases(raw)
            if _bases_ok(Bc, fac, W):
                B = Bc
                break
        if B is None:
            continue
        rolls = [int(rng.choice(SEED_ROLLS)) for _ in js]
        chains = [_chain(rng, nj, base, r_) for nj, r_ in zip(js, rolls)]
        tilts = [_tilt(rng, base, "flex" if (ch[0].axis[0] - r_) % 180 == 0 else "abd") for ch, r_ in zip(chains, rolls)]
        # 4. lengths: each finger's allowed totals (tip < r1), at least one finger with its tip >= r0
        allowed = []
        for (y, z), fa, t, nj in zip(B, fac, tilts, js):
            Lmax = _length_range(np.array([y, z]), fa, t, r1)
            allowed.append([T for T in _totals(nlinks(nj), base not in ("knFA", "knAF")) if T <= Lmax - 1e-6
                            and (T > 0 or nlinks(nj) == 0)])
        if any(not a for a in allowed):
            continue
        reachers = [i for i, ((y, z), fa, t, a) in enumerate(zip(B, fac, tilts, allowed))
                    if _tip_dist((y, z), fa, t, max(a)) >= r0]
        if not reachers:
            continue
        k = int(rng.choice(reachers))
        totals = []
        for i, ((y, z), fa, t, a) in enumerate(zip(B, fac, tilts, allowed)):
            opts = [T for T in a if _tip_dist((y, z), fa, t, T) >= r0] if i == k else a
            totals.append(int(rng.choice(opts)))
        fingers = []
        for (y, z), fa, t, ch, T, nj, r_ in zip(B, fac, tilts, chains, totals, js, rolls):
            links = _split(rng, T, nlinks(nj), base not in ("knFA", "knAF"))
            lens = ([KNUCKLE_LINK_MM] if base in ("knFA", "knAF") else []) + links
            joints = tuple(replace(jt, length=L) for jt, L in zip(ch, lens))
            fingers.append(Finger(y=int(y), z=int(z), facing=int(fa), tilt=int(t), joints=joints, roll=int(r_), width=W))
        hand = gh.Hand(fingers=tuple(fingers))
        if valid(hand) and d3.cell(design_features(hand)) == cell:
            return hand
    return None


# ------------------------------------------------------------------ URDF + spec (the template scene's format)
def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in v)


def _rpy(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_euler("xyz")


def _inertial(link, m, com, I):
    el = ET.SubElement(link, "inertial")
    ET.SubElement(el, "origin", xyz=_fmt(com), rpy="0 0 0")
    ET.SubElement(el, "mass", value=f"{m:.9g}")
    ET.SubElement(el, "inertia", ixx=f"{I[0]:.9g}", ixy="0", ixz="0", iyy=f"{I[1]:.9g}", iyz="0", izz=f"{I[2]:.9g}")


def _shape(link, geom: Tuple[str, dict], xyz, rpy, rgba: str):
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))
        g = ET.SubElement(el, "geometry")
        ET.SubElement(g, geom[0], **{k: (v if isinstance(v, str) else (_fmt(v) if np.ndim(v) else f"{float(v):.9g}"))
                                     for k, v in geom[1].items()})
        if tag == "visual":
            mat = ET.SubElement(el, "material", name=rgba.replace(" ", "_"))
            ET.SubElement(mat, "color", rgba=rgba)


FLEX_RGBA, ABD_RGBA, PALM_RGBA = "0.16 0.42 0.85 1", "0.86 0.20 0.18 1", "0.62 0.62 0.64 1"


JITTER = {"length": 0.15, "axis_deg": 10.0, "offset_mm": 3.0}   # v8 (22 Nov 2026)


def _jitter_rng(hand: gh.Hand) -> np.random.Generator:
    """v8: one deterministic generator per design (its JSON), so a design always builds the same hand."""
    import hashlib, json as _json
    h = hashlib.sha256(_json.dumps(hand_to_dict(hand), sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _tilt_axis(a: np.ndarray, rng, max_deg: float) -> np.ndarray:
    """a turned by an angle up to max_deg about a random axis square to it."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    r = rng.normal(size=3); r -= (r @ a) * a; r /= np.linalg.norm(r) + 1e-12
    th = math.radians(rng.uniform(0.0, max_deg))
    return math.cos(th) * a + math.sin(th) * r


def build(hand: gh.Hand, name: str, out_dir: Path, rules_name: Optional[str] = None) -> dict:
    """Write the hand's URDF (palm plate, a box per link, a capsule fingertip), spec and design under `out_dir`; the
    root frame at the palm's centroid (where the wrist attaches)."""
    import trimesh
    from hand_sampler import REPO_ROOT as REPO
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = palm_centre_mm(hand)
    root = ET.Element("robot", name=name)
    P = (palm_outline_mm(hand) - c) * MM
    h = PALM_THICKNESS_MM / 2.0 * MM
    pts = np.concatenate([np.column_stack([np.full(len(P), -h), P]), np.column_stack([np.full(len(P), h), P])])
    mesh = trimesh.convex.convex_hull(pts)
    mesh.export(out_dir / "palm.obj")
    palm = ET.SubElement(root, "link", name="palm")
    _shape(palm, ("mesh", {"filename": "palm.obj"}), [0, 0, 0], [0, 0, 0], PALM_RGBA)
    mesh.density = DENSITY
    _inertial(palm, float(mesh.mass), mesh.center_mass, np.diag(mesh.moment_inertia))
    joints, limits, adj = [], {}, {"palm": set()}
    jr = _jitter_rng(hand) if VARIANT == "v8" else None    # v8: this design's continuous kinematic jitter
    tip_len = []
    for i, f in enumerate(hand.fingers):
        w = width_of(f) * MM                               # v6: each finger its own thickness (20 mm before)
        r = w / 2.0
        B = finger_frame(f)
        base = np.array([0.0, f.y - c[0], f.z - c[1]]) * MM
        parent, n = "palm", len(f.joints)
        if jr is not None:
            Ljit = [float(jt.length) * jr.uniform(1 - JITTER["length"], 1 + JITTER["length"]) for jt in f.joints]
            offs = [jr.uniform(-JITTER["offset_mm"], JITTER["offset_mm"], 2) for _ in f.joints]
        else:
            Ljit, offs = [float(jt.length) for jt in f.joints], [np.zeros(2) for _ in f.joints]
        tip_len.append(Ljit[-1])
        for j, jt in enumerate(f.joints):
            body = f"f{i}_link{j}"
            link = ET.SubElement(root, "link", name=body)
            L = Ljit[j] * MM
            kd = range_kind(f, jt)                         # kind_of, or a v10 skew joint's nearest kind
            rgba = FLEX_RGBA if kd == "flex" else ABD_RGBA
            if L <= 0:
                _inertial(link, 1e-4, [0, 0, 0], [1e-9, 1e-9, 1e-9])
            elif part_of(f):                               # v7: the real link geometry, scaled to L, one mesh per primitive
                import trimesh
                pd = out_dir / "parts"
                pd.mkdir(parents=True, exist_ok=True)
                allv = []
                for k, (V, F_) in enumerate(part_vertices_mm(f, j, Ljit[j])):
                    mesh = trimesh.Trimesh(V * MM, F_, process=False)
                    fn = f"{body}_{k}.obj"
                    mesh.export(pd / fn)
                    _shape(link, ("mesh", {"filename": f"parts/{fn}"}), [0, 0, 0], [0, 0, 0], rgba)
                    allv.append(V * MM)
                hull = trimesh.Trimesh(np.concatenate(allv)).convex_hull
                hull.density = DENSITY
                _inertial(link, float(hull.mass), hull.center_mass, np.maximum(np.diag(hull.moment_inertia), 1e-9))
            elif j == n - 1:                               # the fingertip: a capsule (cylinder + the importer's caps)
                cyl = max(L - 2 * r, 1e-4) if L > 2 * r else 1e-4
                _shape(link, ("cylinder", {"radius": r, "length": cyl}), [L / 2, 0, 0], [0, math.pi / 2, 0], rgba)
                m = DENSITY * (math.pi * r * r * cyl + 4.0 / 3.0 * math.pi * r ** 3)
                _inertial(link, m, [L / 2, 0, 0], [0.5 * m * r * r, m * (3 * r * r + L * L) / 12, m * (3 * r * r + L * L) / 12])
            else:                                          # a box from this joint to the next
                _shape(link, ("box", {"size": [L, w, w]}), [L / 2, 0, 0], [math.radians(roll_of(f)), 0, 0], rgba)
                m = DENSITY * L * w * w
                _inertial(link, m, [L / 2, 0, 0], [m * (2 * w * w) / 12, m * (L * L + w * w) / 12, m * (L * L + w * w) / 12])
            jn = f"f{i}_j{j}"
            el = ET.SubElement(root, "joint", name=jn, type="revolute")
            ET.SubElement(el, "parent", link=parent)
            ET.SubElement(el, "child", link=body)
            if j == 0:
                ET.SubElement(el, "origin", xyz=_fmt(base), rpy=_fmt(_rpy(B)))
            else:
                ET.SubElement(el, "origin", xyz=_fmt([Ljit[j - 1] * MM, offs[j][0] * MM, offs[j][1] * MM]), rpy="0 0 0")
            ax_u = gh.axis_unit(tuple(jt.axis))
            if jr is not None:
                ax_u = _tilt_axis(ax_u, jr, JITTER["axis_deg"])
            ET.SubElement(el, "axis", xyz=_fmt(ax_u))
            lo, hi = (math.radians(v) for v in KIND_RANGE_DEG.get(kd, KIND_RANGE_DEG["flex"]))   # an exact axis: "bad" kind
            if jr is not None:                             # v8: each joint its own range
                if kd == "flex":
                    lo, hi = math.radians(-jr.uniform(10, 35)), math.radians(jr.uniform(70, 110))
                else:
                    lo = math.radians(-jr.uniform(15, 40)); hi = -lo
            ET.SubElement(el, "limit", effort=f"{EFFORT:g}", lower=f"{lo:.9g}", upper=f"{hi:.9g}",
                          velocity=f"{VELOCITY:g}")
            ET.SubElement(el, "dynamics", damping=f"{DAMPING:.6g}", friction="0")
            joints.append(jn)
            limits[jn] = [lo, hi]
            adj.setdefault(body, set()).add(parent)
            adj.setdefault(parent, set()).add(body)
            if j == 0 or (j == 1 and (f.joints[0].length == 0 or VARIANT in ("v7", "v8", "v9", "v10"))):   # palm + first body (+ 2nd: knuckle / v7)
                adj["palm"].add(body)
                adj[body].add("palm")
            if j >= 2 and f.joints[j - 1].length == 0:     # neighbours across a co-located knuckle
                adj[body].add(f"f{i}_link{j - 2}")
                adj[f"f{i}_link{j - 2}"].add(body)
            parent = body
    tree = ET.ElementTree(root)
    ET.indent(tree)
    urdf = out_dir / f"{name}.urdf"
    tree.write(urdf, encoding="unicode", xml_declaration=False)
    lo_yz, hi_yz = P.min(0), P.max(0)
    spec = {
        "hand": name, "side": "left", "urdf": str(urdf.relative_to(REPO)) if urdf.is_relative_to(REPO) else str(urdf),
        "palm_body": "palm", "hand_joint_names": joints, "joint_limits": limits,
        "hand_default_joint_pos": {j: 0.0 for j in joints},
        "fingertip_body_names": [f"f{i}_link{len(f.joints) - 1}" for i, f in enumerate(hand.fingers)],
        "fingertip_offsets": [[tip_len[i] * MM, 0.0, 0.0] for i, f in enumerate(hand.fingers)],
        "palm_frame": np.eye(3).tolist(), "palm_frame_det": 1.0,
        "palm_centre_in_palm_body": [0.0, 0.0, 0.0],
        "palm_extents_ours": [PALM_THICKNESS_MM * MM, *(hi_yz - lo_yz).tolist()],
        "palm_centre_ours": [0.0, 0.0, 0.0],
        "adjacent_links": {b: sorted(v) for b, v in adj.items()},
        "stiffness": STIFFNESS, "damping": DAMPING, "armature": ARMATURE,
        "effort_limit": EFFORT, "velocity_limit": VELOCITY, "link_density_kg_m3": DENSITY, "friction": FRICTION,
        "replace_cylinders_with_capsules": True, "rules": rules_name or VARIANT.upper(), "design": hand_to_dict(hand),
        "mount_in_root_m": [0.0, 0.0, 0.0],
        "geometry": {"link_width_mm": [width_of(f) for f in hand.fingers], "tip_radius_mm": [width_of(f) / 2 for f in hand.fingers],
                     "palm_thickness_mm": PALM_THICKNESS_MM},
    }
    (out_dir / f"{name}.spec.json").write_text(json.dumps(spec, indent=1))
    (out_dir / f"{name}.design.json").write_text(json.dumps(hand_to_dict(hand), indent=1))
    return {"name": name, "spec": spec["urdf"].replace(".urdf", ".spec.json"), "fingers": len(hand.fingers),
            "joints": len(joints), "joints_per_finger": [len(f.joints) for f in hand.fingers]}


__all__ = ["FINGER_GAP_MM", "V10_NOTES", "angle_grid", "kind_near", "range_kind", "skew_axis", "Finger", "LINK_WIDTH_MM", "PALM_THICKNESS_MM", "ROLLS", "TIP_RADIUS_MM", "axis_for", "build", "clear",
           "design_features", "hand_from_dict", "hand_to_dict", "kind_of", "parse_cell", "random_hand_in_cell",
           "roll_of", "valid", "violations"]
