"""pen_insert's round peg and its hole, built as mjfit builds them (17 Dec 2026; https://github.com/younghyopark/mjfit,
MIT, docs/pegs.md and src/mjfit/{shapes,_polygon,_peg}.py -- the rules below are re-implemented, not imported).

  hole  a regular n-gon CIRCUMSCRIBING the hole circle (radius r_h = peg radius + clearance): its flats touch the circle,
        its corners stick out by at most max_error. n is mjfit's rule (shapes._sides): the fewest sides with
        r_h / cos(pi / n) - r_h <= max_error, at least 6.
  plate the square [-half, half]^2 minus the hole, cut into ONE CONVEX WEDGE PER HOLE EDGE (_polygon.radial_wedges):
        the edge, the rays from the hole's centre through its two ends, and the plate border between them (plate
        corners included); each extruded into a prism. A floor slab closes the bottom. No chamfer.
  peg   the hole offset INWARD by the clearance with mitred corners (_polygon.offset_inward): same n, flats parallel to
        the hole's, every flat exactly `clearance` from its hole flat. One convex prism in mjfit; here cut into a few
        fan sectors about its centre (each convex, at most ``max_edges`` rim edges), because PhysX's GPU convex hulls
        take at most 64 vertices (and 32 per face) and the whole n-gon prism has 2n.

Pure numpy: scene.py (authoring), the task (the peg's end points) and the viewers share it."""
from __future__ import annotations

import math

import numpy as np

TOL = 1e-12


def sides(radius: float, max_error: float, minimum: int = 6) -> int:
    """Fewest sides whose circumscribed polygon stays within max_error of the circle (mjfit shapes._sides)."""
    if not max_error > 0:
        raise ValueError(f"max_error must be positive, got {max_error!r}")
    return max(minimum, math.ceil(math.pi / math.acos(radius / (radius + max_error))))


def circle(radius: float, n: int) -> np.ndarray:
    """(n, 2) CCW regular n-gon circumscribing a circle of ``radius``, first vertex on +x (mjfit shapes.circle)."""
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    r = radius / math.cos(math.pi / n)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def offset_inward(poly: np.ndarray, distance: float) -> np.ndarray:
    """Every edge of a CCW polygon moved ``distance`` inward along its normal, corners mitred (mjfit
    _polygon.offset_inward): same vertex count, every new edge exactly ``distance`` from its old one."""
    edges = np.roll(poly, -1, axis=0) - poly
    dirs = edges / np.linalg.norm(edges, axis=1, keepdims=True)
    inward = np.column_stack([-dirs[:, 1], dirs[:, 0]])
    out = np.zeros_like(poly)
    for i in range(len(poly)):
        d_prev, d_curr = dirs[i - 1], dirs[i]
        a = np.column_stack([d_prev, -d_curr])
        b = distance * (inward[i] - inward[i - 1])
        if abs(np.linalg.det(a)) < TOL:
            out[i] = poly[i] + distance * inward[i - 1]
        else:
            t, _ = np.linalg.solve(a, b)
            out[i] = poly[i] + distance * inward[i - 1] + t * d_prev
    return out


def _ray_to_square(origin: np.ndarray, direction: np.ndarray, half: float) -> np.ndarray:
    """Where the ray origin + t * direction (t > 0) leaves the square [-half, half]^2."""
    t_best, best = math.inf, None
    for axis in range(2):
        d = direction[axis]
        if abs(d) < TOL:
            continue
        for bound in (-half, half):
            t = (bound - origin[axis]) / d
            if t <= 1e-9:
                continue
            pt = origin + t * direction
            if -half - 1e-9 <= pt[1 - axis] <= half + 1e-9 and t < t_best:
                t_best, best = t, pt
    return best


def radial_wedges(hole: np.ndarray, half: float) -> list[np.ndarray]:
    """The square plate [-half, half]^2 minus a star-shaped hole, one convex CCW wedge per hole edge (mjfit
    _polygon.radial_wedges)."""
    center = hole.mean(axis=0)
    corners = np.array([[half, half], [-half, half], [-half, -half], [half, -half]])

    def angle(p):
        return math.atan2(p[1] - center[1], p[0] - center[0])

    wedges = []
    n = len(hole)
    for i in range(n):
        v0, v1 = hole[i], hole[(i + 1) % n]
        a0 = angle(v0)
        span = (angle(v1) - a0) % (2 * math.pi)
        between = sorted(((angle(c) - a0) % (2 * math.pi), tuple(c)) for c in corners
                         if 1e-9 < (angle(c) - a0) % (2 * math.pi) < span - 1e-9)
        verts = [_ray_to_square(center, v0 - center, half)] + [np.array(c) for _, c in between]
        verts += [_ray_to_square(center, v1 - center, half), v1, v0]
        wedges.append(np.asarray(verts))
    return wedges


def fan_sectors(poly: np.ndarray, max_edges: int = 8) -> list[np.ndarray]:
    """A convex CCW polygon cut into fan sectors about its vertex mean, each at most ``max_edges`` rim edges: convex
    pieces whose union is the polygon (the cuts are interior, never on the surface)."""
    n, c = len(poly), poly.mean(axis=0)
    k = math.ceil(n / max_edges)
    bounds = np.linspace(0, n, k + 1).round().astype(int)
    return [np.vstack([c[None], poly[[j % n for j in range(bounds[i], bounds[i + 1] + 1)]]]) for i in range(k)]


def prism(poly: np.ndarray, z0: float, z1: float) -> tuple[np.ndarray, list[int], list[int]]:
    """A CCW polygon extruded from z0 to z1: (points (2m, 3), faceVertexCounts, faceVertexIndices), outward faces."""
    m = len(poly)
    pts = np.vstack([np.column_stack([poly, np.full(m, z0)]), np.column_stack([poly, np.full(m, z1)])])
    counts, idx = [m, m], list(range(m))[::-1] + list(range(m, 2 * m))         # bottom (faces -z), top (+z)
    for i in range(m):
        j = (i + 1) % m
        counts.append(4)
        idx += [i, j, m + j, m + i]
    return pts, counts, idx


def round_geometry(pen_diameter: float, peg_diameter: float, clearance: float, wall: float,
                   max_error: float | None = None, max_edges: int = 8) -> dict:
    """Everything pen_insert's round peg and socket need, in the socket's / peg's own 2D frame (hole centre at 0):
    n, the hole polygon, the peg polygon, the plate wedges (half-width: the square socket's, pen half-section +
    clearance + wall, so the footprint is unchanged), the peg's fan sectors, and the fit checks."""
    r_peg = peg_diameter / 2
    r_h = r_peg + clearance
    err = max_error if max_error else clearance / 10
    n = sides(r_h, err)
    hole = circle(r_h, n)
    peg = offset_inward(hole, clearance)
    half = pen_diameter / 2 + clearance + wall
    corner_peg = float(np.linalg.norm(peg, axis=1).max())
    return {"n": n, "r_hole": r_h, "r_peg": r_peg, "max_error": err, "hole": hole, "peg": peg, "half": half,
            "wedges": radial_wedges(hole, half), "peg_sectors": fan_sectors(peg, max_edges),
            "hole_corner_error": r_h / math.cos(math.pi / n) - r_h,
            # the peg's corners against the hole's flats (its inscribed circle, r_h): below -> it fits at any roll
            "peg_corner_radius": corner_peg, "any_roll_fits": corner_peg <= r_h,
            "flat_gap": float(r_h - r_peg)}
