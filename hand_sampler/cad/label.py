"""Each printed part's name engraved on it, so parts that look alike can be
told apart once printed (Martin, 12/03: "a lot of the parts are hard to
tell which one is which since many look the same but could be different
lengths, any way to inscribe the part number?").

The name is the part's file name (`f0_l1`, `palm`), 0.5 mm deep, on the
flat face that takes it largest, of those that print without support with
the part laid as `package.print_up` lays it (upright walls and faces
looking up; the face on the bed last; a gently curved face, such as a
fingertip's cylinder, where no flat one takes it at full size), off every
face that bears on a servo case or a horn, and only where at least 1 mm of
the wall is left under it.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from .servo import HL3915

LABEL_DEPTH_MM = 0.5
LABEL_SIZES = (5.0, 4.0, 3.5, 3.0)  # OpenSCAD text sizes tried, largest first (5: capitals about 3.6 mm tall)
LABEL_MARGIN_MM = 1.0               # flat face kept round the text
LABEL_WALL_MM = 1.0                 # wall left under the text
LABEL_FONT = "Liberation Sans Narrow:style=Bold"   # narrow: LEAP's thumb tip takes 3.5, every other part 5
PIXEL_MM = 0.2                      # the grid a face is tested on
SOFT_DEG = 15.0                     # a curved face takes the text where its normal stays this near the text's
SOFT_DROP_MM = 0.4                  # and where it falls away no further under the text (cut that much deeper)

_TEXT_SCAD = ('name = "x";\nlinear_extrude(height = 1) text(name, size = 10, font = "{font}", '
              'halign = "center", valign = "center");\n')


def _text(name: str, work: Path):
    """`name` as a solid, OpenSCAD's text at size 10, 1 mm tall, its box
    centred on the origin in x-y and z from 0 to 1."""
    from . import render

    work.mkdir(parents=True, exist_ok=True)
    src, out = work / "label.scad", work / f"{name}.off"
    src.write_text(_TEXT_SCAD.format(font=LABEL_FONT))
    subprocess.run([render.openscad(), "-o", str(out), *render.backend_flags(), "-D", f'name="{name}"', str(src)],
                   capture_output=True, text=True, timeout=120, check=True, cwd=str(work))
    tm, man = render.load(out)
    lo, hi = tm.bounds
    return man.translate([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, 0.0]), hi[:2] - lo[:2]


def _bears(part, P: np.ndarray, g: float = 0.5) -> np.ndarray:
    """Which points (the part's frame, mm) lie within g of a servo case the
    part holds or a horn it carries: a face bears on it there."""
    s = HL3915
    out = np.zeros(len(P), dtype=bool)
    for sp in part.holds:
        p = (P - sp.S_parent[:3, 3]) @ sp.S_parent[:3, :3]
        out |= np.all((p >= np.array([s.case_x[0], s.case_y[0], s.case_z[0]]) - g)
                      & (p <= np.array([s.case_x[1], s.case_y[1], s.case_z[1]]) + g), axis=1)
    for sp in part.carries:
        p = (P - sp.S_child[:3, 3]) @ sp.S_child[:3, :3]
        on = np.zeros(len(P), dtype=bool)
        for x0, x1 in (s.driven_horn_x, s.idler_horn_x):
            on |= (p[:, 0] >= x0 - g) & (p[:, 0] <= x1 + g)
        out |= on & (np.hypot(p[:, 1], p[:, 2]) <= s.horn_r + g)
    return out


def _room(mask: np.ndarray, w: float, h: float):
    """Where in a face (`mask`, its pixels on a PIXEL_MM grid) a w x h box
    fits LABEL_MARGIN_MM inside it: (the pixel with the most room, that
    room in mm), or None."""
    from scipy import ndimage

    nu, nv = (int(np.ceil((d + 2 * LABEL_MARGIN_MM) / PIXEL_MM)) | 1 for d in (w, h))
    if nu > mask.shape[0] or nv > mask.shape[1]:
        return None
    fit = ndimage.minimum_filter(mask.astype(np.uint8), size=(nu, nv), mode="constant", cval=0).astype(bool)
    if not fit.any():
        return None
    dist = ndimage.distance_transform_edt(fit)
    i, j = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return (i, j), float(dist[i, j]) * PIXEL_MM


def _face(P2: np.ndarray):
    """A face's triangles (in its own 2D frame, mm) drawn on a PIXEL_MM
    grid, a pixel in from their edges: (the mask [u, v], the grid's corner)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    lo = P2.reshape(-1, 2).min(axis=0) - PIXEL_MM
    size = np.ceil((P2.reshape(-1, 2).max(axis=0) + PIXEL_MM - lo) / PIXEL_MM).astype(int) + 1
    img = Image.new("1", (int(size[0]), int(size[1])), 0)
    draw = ImageDraw.Draw(img)
    for t in P2:
        draw.polygon([tuple(p) for p in (t - lo) / PIXEL_MM], fill=1, outline=1)
    return ndimage.binary_erosion(np.asarray(img, dtype=bool).T), lo


def _frame(a, b, n, o) -> np.ndarray:
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = a, b, n, o
    return T


def _spots(P: np.ndarray, n: np.ndarray, up: np.ndarray, part, box: np.ndarray, key: tuple, soft: bool):
    """The places for the text on a face (its triangles P, its normal n):
    for each way along it and each size that fits, (rank, its frame at the
    face's mean height, size, the triangles' heights if `soft`)."""
    if abs(float(n @ up)) < 0.9:
        e1 = np.cross(up, n)                                                # reads level on an upright wall
    else:
        Q = P.reshape(-1, 3) - P.reshape(-1, 3).mean(axis=0)
        e1 = np.linalg.svd(Q - np.outer(Q @ n, n), full_matrices=False)[2][0]   # along the face's length
    e1 = e1 / np.linalg.norm(e1)
    p0 = P.reshape(-1, 3).mean(axis=0)
    out = []
    for turn in (0, 1):                                                     # along e1, or up e2
        a = e1 if turn == 0 else np.cross(n, e1)
        b = np.cross(n, a)
        mask, lo = _face(np.stack([(P - p0) @ a, (P - p0) @ b], axis=-1))
        ij = np.argwhere(mask)
        uv = lo + ij * PIXEL_MM
        mask[tuple(ij[_bears(part, p0 + uv[:, :1] * a + uv[:, 1:] * b + 0.3 * n)].T)] = False
        for s in LABEL_SIZES:
            got = _room(mask, *(box * s / 10.0))
            if got is not None:
                u, v = lo + np.array(got[0]) * PIXEL_MM
                out.append(((-s, soft) + key + (turn, -got[1]), _frame(a, b, n, p0 + u * a + v * b), s,
                            (P - p0) @ n if soft else None))
    return out


def place(mesh, up: np.ndarray, part, box: np.ndarray, solid=None):
    """Where the text goes on `mesh` (a trimesh, `part`'s frame; `up` the
    way up on the printer; `box` the text's size at size 10): the 4 x 4
    frame of the text (x along it, z out of the face, at the face's top),
    its size and how far the face falls away under it (a curved face), or
    None. With `solid` (manifold3d), a place is taken only where
    LABEL_WALL_MM is left under the text.

    Flat faces first; where none takes the largest size, also faces that
    curve gently (`SOFT_DEG`: a fingertip's cylinder, the text along its
    axis; a twist's fingertip has no other face that bears on nothing)."""
    import manifold3d as m3

    up = np.asarray(up, dtype=float) / np.linalg.norm(up)
    V, F = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)
    bed = float((V @ up).min())
    least = box.prod() * (LABEL_SIZES[-1] / 10.0) ** 2
    cands = []
    for k, faces in enumerate(mesh.facets):
        n = np.asarray(mesh.facets_normal[k], dtype=float)
        c = float(n @ up)
        on_bed = c < -0.99 and abs(float(V[F[faces[0], 0]] @ up) - bed) < 0.05
        if (c < -0.05 and not on_bed) or mesh.area_faces[faces].sum() < least:
            continue                                                        # it would print on support
        cands += _spots(V[F[faces]], n, up, part, box, (on_bed,), False)

    def first():
        for _, T, s, heights in sorted(cands, key=lambda c: c[0]):
            if solid is None:
                return T, s, 0.0
            w, h = box * s / 10.0
            drop = 0.0
            if heights is not None:                                         # a curved face: its top under the text,
                loc = solid.transform(np.linalg.inv(T)[:3, :])              # and how far it falls to the text's edges
                lo, hi = float(heights.min()) - 1.0, float(heights.max()) + 1.0

                def top(x0, x1, y0, y1):
                    c = loc ^ m3.Manifold.cube([x1 - x0, y1 - y0, hi - lo]).translate([x0, y0, lo])
                    return None if c.is_empty() else c.bounding_box()[5]

                e = 0.5
                tops = [top(-w / 2, w / 2, -h / 2, h / 2), top(-w / 2, w / 2, h / 2 - e, h / 2),
                        top(-w / 2, w / 2, -h / 2, -h / 2 + e), top(-w / 2, -w / 2 + e, -h / 2, h / 2),
                        top(w / 2 - e, w / 2, -h / 2, h / 2)]
                if any(z is None for z in tops) or tops[0] - min(tops[1:]) > SOFT_DROP_MM:
                    continue
                drop = tops[0] - min(tops[1:])
                T = T.copy()
                T[:3, 3] += T[:3, 2] * tops[0]
            d = LABEL_DEPTH_MM + LABEL_WALL_MM
            under = m3.Manifold.cube([w, h, d]).translate([-w / 2.0, -h / 2.0, -d - drop - 0.02]).transform(T[:3, :])
            if (solid ^ under).volume() >= 0.98 * under.volume():
                return T, s, drop
        return None

    got = first()
    if got is not None and got[1] == LABEL_SIZES[0]:
        return got
    N = np.asarray(mesh.face_normals, dtype=float)
    h1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    h1 /= np.linalg.norm(h1)
    h2 = np.cross(up, h1)
    for n in [up] + [math.cos(t) * h1 + math.sin(t) * h2 for t in np.radians(np.arange(0, 360, 30))]:
        sel = N @ n >= math.cos(math.radians(SOFT_DEG))
        if mesh.area_faces[sel].sum() >= least:
            cands += _spots(V[F[sel]], n, up, part, box, (False,), True)
    return first()


def engrave(off: Path, stl: Path, name: str, part, up: np.ndarray, work: Path) -> Optional[float]:
    """Engrave `name` on the rendered part (its OFF and STL, rewritten),
    `up` the way it prints. Returns the text size, or None where no face
    takes it."""
    import trimesh

    from . import render

    tm, man = render.load(off)
    mesh = trimesh.Trimesh(tm.vertices, tm.faces, process=False)
    text, box = _text(name, work)
    got = place(mesh, up, part, box, man)
    if got is None:
        return None
    T, s, drop = got
    k = s / 10.0
    S = np.diag([k, k, LABEL_DEPTH_MM + drop + 0.3, 1.0])
    S[2, 3] = -LABEL_DEPTH_MM - drop
    out = (man - text.transform((T @ S)[:3, :])).to_mesh()
    m = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=False)
    m.export(str(off), file_type="off")
    m.export(str(stl), file_type="stl")
    return s
