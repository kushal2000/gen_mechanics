"""A design's kit: print-ready STLs, the OpenSCAD source, the parts list,
the assembly steps, the check report, all in one folder and a zip.

    outputs/designs/<id>/
        hand.json                 the genotype
        scad/hand.scad            the parametric source (and the library)
        stl/<part>.stl            what to print: each part once, on the bed the way up it prints (`print_up`),
                                  its name engraved on it (`label.py`)
        step/<part>.step          each part as a solid for CAD (`step.py`: its mesh, flat faces merged)
        BOM.md  ASSEMBLY.md  checks.md  report.json
        parts/<part>.stl, .off    each part in its own frame: the checks', the STEP files' and the viewer's
                                  working meshes, left out of the zip (Martin, 12/01: the folder of STLs
                                  should hold nothing but what to print)
    outputs/designs/<id>.zip
"""


from __future__ import annotations

import hashlib
import re
import json
import math
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from hand_sampler.grammar import derive as dv
from hand_sampler.grammar import motor as mt
from hand_sampler.grammar.hand import Hand, finger_section, hand_to_json

from . import checks, label, render, scad, step
from .design import ARM_MM, ARM_X0, TIP_COVER_MM, Design, Part, ServoSpot
from .servo import HL3915

DESIGNS_DIR = Path("outputs/designs")
PARTS_DIR = "parts"     # the working meshes, each part in its own frame
PRINT_DIR = "stl"       # what to print
PRINT_BED_MM = 256.0
PETG_G_CM3 = 1.27
INFILL_SHARE = 0.5            # filament as a share of the solid volume (walls and 30-40% infill)


def design_id(hand: Hand) -> str:
    return hashlib.sha1(hand_to_json(hand).encode()).hexdigest()[:10]


def kit_name(name: Optional[str], hand: Hand) -> str:
    """The kit's folder name: `name` (Martin, 11/30: "name the designs
    instead of it being a random string of characters") made safe for a
    path, or the hand's hash when no name is given."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._")
    return safe or design_id(hand)


@dataclass
class Kit:
    """A hand's kit. `build_parts` fills in what drawing it needs (the
    design, every part's STL); `finish` adds the checks, the print layout,
    the pictures, the parts list and the steps, and the zip."""
    folder: Path
    zip_path: Optional[Path]
    report: Optional[checks.Report]
    parts: List[str]
    seconds: float
    design: Optional[Design] = None
    rendered: Dict = field(default_factory=dict, repr=False)   # part name -> render.Rendered
    scad_path: Optional[Path] = None
    started: float = 0.0
    ups: Dict = field(default_factory=dict, repr=False)        # part name -> the way up it prints (its label's)
    labels: Dict = field(default_factory=dict, repr=False)     # part name -> its label's text size, None if none

    @property
    def ready(self) -> bool:
        return self.zip_path is not None

    def part_frames(self) -> Dict[str, tuple]:
        """Each printed part's STL: (its rigid body, its frame in that body,
        mm). Palm parts are in the palm's frame; the bay and the mount in
        the bay's frame, fixed to the main palm."""
        out = {}
        for p in self.design.parts.values():
            out[p.name] = (p.body, np.eye(4))
        for p in self.design.extras:
            out[p.name] = (("palm", -1), p.frame)
        return out


def generate(hand: Hand, out_root: Path = DESIGNS_DIR, progress: Optional[Callable[[str], None]] = None,
             name: Optional[str] = None, tpu_tips: bool = False) -> Kit:
    """Design, render, check and package `hand` into the folder `name`
    (`kit_name`; `tpu_tips`: fingertip cores under TPU covers, the kit's
    name ending `_tpu`)."""
    return finish(build_parts(hand, out_root, progress, name, tpu_tips), progress)


def build_parts(hand: Hand, out_root: Path = DESIGNS_DIR, progress: Optional[Callable[[str], None]] = None,
                name: Optional[str] = None, tpu_tips: bool = False) -> Kit:
    """What drawing the parts needs: the design and every part rendered
    (a link that came out in pieces is joined again), its name engraved
    (`label.py`). `finish` does the rest."""
    say = progress or (lambda s: None)
    t0 = time.time()
    did = kit_name(name, hand) + ("_tpu" if tpu_tips else "")
    folder = Path(out_root) / did
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "scad").mkdir(parents=True)
    (folder / "hand.json").write_text(hand_to_json(hand))
    say("designing the parts")
    d = Design(hand, tpu_tips=tpu_tips)
    path = scad.write(d, folder / "scad")
    names = scad.printed_names(d)
    say(f"rendering {len(names)} parts with OpenSCAD")
    res = render.render_all(path, names, folder / PARTS_DIR)
    # a link that came out in pieces (something turns through its tube) gets tubes to its cradle's
    # other faces; the design is rebuilt so its neighbours give way to them, and rendered again
    split = {k for k, p in d.parts.items() if k[0] == "link" and res.get(p.name) is not None
             and res[p.name].ok and _pieces(res[p.name].stl) > 1}
    if split:
        say(f"joining {len(split)} links again")
        d = Design(hand, more_tubes=split, tpu_tips=tpu_tips)
        path = scad.write(d, folder / "scad")
        res = render.render_all(path, names, folder / PARTS_DIR)
    say("engraving the part names")
    ups, labels = label_parts(d, res, folder / PARTS_DIR)
    return Kit(folder, None, None, names, time.time() - t0, d, res, path, t0, ups, labels)


def finish(kit: Kit, progress: Optional[Callable[[str], None]] = None) -> Kit:
    """The rest of the kit, after `build_parts`: the checks, the parts laid
    out for printing, the STEP files, the assembly pictures, the parts list
    and the steps, the report and the zip."""
    say = progress or (lambda s: None)
    folder, d, res, names, path = kit.folder, kit.design, kit.rendered, kit.parts, kit.scad_path
    did = folder.name
    failed = [n for n, r in res.items() if not r.ok]
    say("checking the parts")
    rep = checks.check(d, folder / PARTS_DIR)
    for n in failed:
        rep.parts.setdefault(n, {"ok": False, "problems": []})
        rep.parts[n]["ok"] = False
        rep.parts[n]["problems"].append("OpenSCAD failed: " + res[n].log.strip().splitlines()[-1][:200]
                                        if res[n].log.strip() else "OpenSCAD failed")
    say("laying the parts out for printing")
    (folder / PRINT_DIR).mkdir()
    by_name = {p.name: p for p in d.part_list()}
    for n in names:
        if res[n].ok:
            ext, info = lay_for_print(folder / PARTS_DIR / f"{n}.stl", folder / PRINT_DIR / f"{n}.stl", d, by_name[n],
                                      kit.ups.get(n))
            rep.parts[n]["print_extent_mm"] = ext
            rep.parts[n].update(info)
            if kit.labels.get(n) is None:
                rep.warnings.append(f"{n}: no flat face takes its name, it is not engraved")
            if max(ext[:2]) > PRINT_BED_MM:
                rep.warnings.append(f"{n} is {max(ext[:2]):.0f} mm across: larger than a {PRINT_BED_MM:.0f} mm bed")
    say("writing the STEP files")
    (folder / "step").mkdir()
    for n in names:
        if res[n].ok:
            try:
                step.write_part(folder / PARTS_DIR / f"{n}.off", folder / "step" / f"{n}.step", n)
            except (ValueError, KeyError, ZeroDivisionError, FloatingPointError) as e:
                rep.warnings.append(f"{n}: no STEP file ({type(e).__name__}: {e})")
    say("drawing the assembly steps")
    steps = step_pictures(d, path, folder / "steps")
    (folder / "BOM.md").write_text(bom(d, rep))
    (folder / "ASSEMBLY.md").write_text(assembly(d, rep.orders, steps))
    (folder / "checks.md").write_text("# Checks\n\n```\n" + rep.summary() + "\n```\n")
    (folder / "report.json").write_text(json.dumps({"id": did, "ok": rep.ok, "parts": rep.parts,
                                                    "clashes": rep.clashes, "warnings": rep.warnings}, indent=1))
    say("zipping")
    zpath = folder.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.relative_to(folder).parts[0] != PARTS_DIR:     # the working meshes stay out
                z.write(f, f"hand_{did}/{f.relative_to(folder)}")
    kit.report, kit.zip_path, kit.seconds = rep, zpath, time.time() - kit.started
    return kit


def label_parts(d: Design, res: Dict, parts: Path):
    """Engrave each rendered part's name on it (`label.engrave`), on a face
    that prints without support the way `print_up` lays the part. Returns
    (part name -> that way up, part name -> the text size or None)."""
    import trimesh

    by_name = {p.name: p for p in d.part_list()}
    ups, sizes = {}, {}
    with tempfile.TemporaryDirectory() as work:
        for n, r in res.items():
            if not r.ok:
                continue
            off = parts / f"{n}.off"
            ups[n], _ = print_up(d, by_name[n], trimesh.Trimesh(*step.opened(*step.part_mesh(off)), process=False))
            sizes[n] = label.engrave(off, parts / f"{n}.stl", n, by_name[n], ups[n], Path(work))
    return ups, sizes


def _pieces(stl: Path) -> int:
    _, man = render.load(stl)
    return sum(1 for q in man.decompose() if q.volume() > 1.0)


# --------------------------------------------------------------------------
# printing
# --------------------------------------------------------------------------


OVERHANG_DEG = 45.0
"""A face turned down further than this from upright needs support."""
FIT_ZONE_MM = 1.0
"""A link's faces within this of a servo case it holds (its socket's walls)
or over a horn on a yoke arm (the arm's faces there, its screw holes) are fit
surfaces: support printed against one leaves plastic where a servo or a horn
has to go (Martin, 12/01: on the U's inner faces it "leaves behind material
that thickens the walls effectively making the screw not go in")."""
FIT_TIE_MM2 = 20.0
"""Ways up whose fit surfaces need this little more support count alike."""


def fit_faces(part: Part, centres: np.ndarray) -> np.ndarray:
    """Which of `part`'s faces (their centres in its frame, mm) are fit
    surfaces (`FIT_ZONE_MM`)."""
    g, s = FIT_ZONE_MM, HL3915
    out = np.zeros(len(centres), dtype=bool)
    for sp in part.holds:
        p = (centres - sp.S_parent[:3, 3]) @ sp.S_parent[:3, :3]
        out |= ((p[:, 0] >= s.case_x[0] - g) & (p[:, 0] <= s.case_x[1] + g) & (p[:, 1] >= s.case_y[0] - g)
                & (p[:, 1] <= s.case_y[1] + g) & (p[:, 2] >= s.case_z[0] - g) & (p[:, 2] <= s.case_z[1] + g))
    for sp in part.carries:
        p = (centres - sp.S_child[:3, 3]) @ sp.S_child[:3, :3]
        ax, r = np.abs(p[:, 0]), np.hypot(p[:, 1], p[:, 2])
        out |= (ax >= ARM_X0 - g) & (ax <= ARM_X0 + ARM_MM + g) & (r <= HL3915.horn_r + g)   # the horn's disc, not the arm's rim
    return out


def print_up(d: Design, part: Part, mesh, up: Optional[np.ndarray] = None) -> tuple:
    """The direction in `part`'s frame that points up on the printer, and
    how much support that leaves (cm2: all of it, and on fit surfaces).

    Fit first (Martin, 12/01): of the ways up tried (the link's axes, the
    axes of every servo it holds or carries, and for each yoke the way that
    lays its U flat on the bed, square to the joint's axis and to the
    finger), those leaving the least support on fit surfaces
    (`fit_faces`); of those, the one that lays the link's length within its
    layers (strength: a printed part is weakest across them; Martin, 11/06),
    then the one needing the least support. A U lies flat where nothing
    else it holds says otherwise: both arms and the bridge stand as walls,
    nothing inside the U needs support. A palm part lies on its face, on
    whichever side has more of it flat on the bed. `up` given (the way its
    label was placed for), that way."""
    fixed = part.print_up if up is None else up
    V = np.asarray(mesh.vertices, dtype=float)
    N = np.asarray(mesh.face_normals, dtype=float)
    C = np.asarray(mesh.triangles_center, dtype=float)
    A = np.asarray(mesh.area_faces, dtype=float)
    link = part.body[0] == "link" and fixed is None
    dirs = [np.eye(3)[0]] if fixed is None else [np.asarray(fixed, dtype=float)]
    if link:
        dirs = [np.eye(3)[k] for k in range(3)]
        for sp in part.holds:
            dirs += [sp.S_parent[:3, k] for k in range(3)]
        for sp in part.carries:
            dirs += [sp.S_child[:3, k] for k in range(3)]
            flat = np.cross(sp.S_child[:3, 0], [1.0, 0.0, 0.0])          # links run along +x
            if np.linalg.norm(flat) > 0.5:
                dirs.append(flat)
    cands: List[np.ndarray] = []
    for u in dirs:
        u = np.asarray(u, dtype=float) / np.linalg.norm(u)
        for v in (u, -u):
            if all(float(v @ w) < 0.999 for w in cands):
                cands.append(v)
    fit = fit_faces(part, C) if part.body[0] == "link" else np.zeros(len(C), dtype=bool)
    cos_o = math.cos(math.radians(OVERHANG_DEG))
    rows = []
    for u in cands:
        z, z0 = C @ u, float((V @ u).min())
        down = (N @ u < -cos_o) & (z > z0 + 0.3)
        foot = (N @ u < -0.99) & (z < z0 + 0.2)
        rows.append((u, float(A[down & fit].sum()), float(A[down].sum()), float(A[foot].sum())))
    if fixed is not None:
        u, f, sup, _ = rows[0]
    elif link:
        least = min(r[1] for r in rows)
        u, f, sup, _ = min((r for r in rows if r[1] <= least + FIT_TIE_MM2),
                           key=lambda r: (round(abs(float(r[0][0])), 3), r[2]))
    else:
        u, f, sup, _ = max(rows, key=lambda r: r[3])
    return u, {"print_up": [round(float(v), 3) for v in u], "support_cm2": round(sup / 100.0, 1),
               "fit_support_cm2": round(f / 100.0, 2)}


def lay_for_print(src: Path, dst: Path, d: Design, part: Part, up: Optional[np.ndarray] = None) -> tuple:
    """The part with `print_up` pointing up, turned on the bed to its
    smallest rectangle, at z = 0, centred, its mesh the STEP file's (a
    slicer, joining its vertices, reads one closed solid: `step.opened`).
    Returns its extent (mm) and `print_up`'s numbers."""
    import trimesh

    m = trimesh.Trimesh(*step.opened(*step.part_mesh(src)), process=False)
    up, info = print_up(d, part, m, up)
    m.apply_transform(trimesh.geometry.align_vectors(up, [0.0, 0.0, 1.0]))
    T2, _ = trimesh.bounds.oriented_bounds_2D(m.vertices[:, :2])      # turned on the bed to its smallest rectangle
    R = np.eye(4)
    R[:2, :2], R[:2, 3] = T2[:2, :2], T2[:2, 2]
    m.apply_transform(R)
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    m.export(str(dst))
    return [round(float(x), 1) for x in (hi - lo)], info


# --------------------------------------------------------------------------
# the parts list
# --------------------------------------------------------------------------


def _count_screws(d: Design) -> Dict[str, int]:
    out = {"box": 0, "M2x4": 0}
    for sp in d.servos.values():
        out["box"] += 4                           # the case: its far holes, or its idler face's four (a flange cup)
        out["M2x4"] += 4                          # the driven arm (or the crossing plate)
        if sp.yoke == "u":
            out["M2x4"] += 4                      # the idler arm (3 mm, as the driven one, each head counterbored)
    return out


def bom(d: Design, rep: checks.Report) -> str:
    n_servo = len(d.servos)
    sc = _count_screws(d)
    grams = {n: round(info.get("volume_cm3", 0.0) * PETG_G_CM3 * INFILL_SHARE, 1) for n, info in rep.parts.items()}
    lines = ["# Parts list", "",
             f"Hand `{design_id(d.hand)}`: {len(d.hand.fingers)} fingers, {n_servo} servos"
             + (", a hinged palm" if d.hand.palm_joints else "") + ".", "",
             "## Bought", "",
             "| Item | Count | Notes |", "|---|---|---|",
             f"| {HL3915.name} (or HL-2915-C001) | {n_servo} | each comes with 8 M2 x 3.5 screws; "
             f"{sc['box']} of them are used here"
             + (f"; buy {sc['box'] - 8 * n_servo} more M2 x 3.5 pan heads" if sc['box'] > 8 * n_servo else "") + " |",
             f"| M2 x 4 pan head | {sc['M2x4']} | 4 on each arm of a yoke (or a crossing's plate), each head down in its counterbore |",
             f"| 3-pin 1.25 mm (PicoBlade) servo cable | {n_servo} | one per servo, chained along each finger |",
             "| Palm Hub rev B.2 | 1 | the board: "
             + ("screwed to the palm's back |" if d.board else "no room on the palm's back: it floats on its cables |")]
    if d.tpu_tips:
        lines.append(f"| TPU filament (95A, or 85A for more grip) | about {4 * len(d.hand.fingers)} g | the fingertip "
                     f"covers (`f<i>_cover`) over their {2 * (mt.TIP_RADIUS_MM - TIP_COVER_MM):.1f} mm cores; or a "
                     f"silicone gel finger cot, size L (MasterMo), stretched over each core (step 4) |")
    if d.board:
        lines.append("| M2 x 8 pan head | 4 | the board, into the 1.8 mm holes in its standoffs |")
    lines += ["",
             "## Printed (PETG; the covers TPU)" if d.tpu_tips else "## Printed (PETG)", "",
              "| Part | Grams (about) | Size as printed (mm) |", "|---|---|---|"]
    for n, info in rep.parts.items():
        ext = info.get("print_extent_mm", info.get("extent_mm", []))
        tpu = " (TPU)" if n.endswith("_cover") else ""
        lines.append(f"| `{n}`{tpu} | {grams.get(n, 0)} | {' x '.join(str(x) for x in ext)} |")
    lines += ["", f"About {sum(grams.values()):.0f} g of filament in all.", "",
              f"{len(rep.parts)} parts, one file each in `stl/`: print every file once. No part is printed twice; "
              "parts that look alike (links of one length on different fingers) are separate files, each fitted "
              "to its own place, and each has its file's name engraved on it.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# the assembly
# --------------------------------------------------------------------------


def servo_id(sp: ServoSpot) -> int:
    if sp.key == ("hinge",):
        return 1
    _, i, j = sp.key
    return 10 * (i + 1) + j


def wiring(d: Design) -> Dict[int, str]:
    """The board's port (CH1-CH6) for each finger's chain; the hinge servo
    joins the chain of the first finger on the main palm."""
    out = {}
    for i in range(len(d.hand.fingers)):
        out[i] = f"CH{i + 1}"
    return out


def step_pictures(d: Design, scad_path: Path, out: Path) -> Dict[tuple, str]:
    """One picture per joint (`step_<servo>` in hand.scad), looking at the
    servo's driven horn from in front: {servo key: file name}."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    out.mkdir(parents=True, exist_ok=True)

    def one(sp):
        tag = "_".join(str(k) for k in sp.key)
        S = sp.S_parent
        c = S[:3, 3]
        dirn = S[:3, 0] - 0.8 * S[:3, 1] + 0.5 * S[:3, 2]
        eye = c + 250.0 * dirn / np.linalg.norm(dirn)
        png = out / f"step_{tag}.png"
        cam = ",".join(f"{v:.2f}" for v in (*eye, *c))
        cmd = [render.openscad(), "-o", str(png.resolve()), "--render", "--imgsize=900,700", "--viewall",
               "--autocenter", "--projection=p", f"--camera={cam}", "--colorscheme=Tomorrow", *render.backend_flags(),
               "-D", f'part="step_{tag}"', str(Path(scad_path).resolve())]
        try:
            subprocess.run(cmd, capture_output=True, timeout=300, cwd=str(Path(scad_path).parent))
        except Exception:
            return sp.key, None
        return sp.key, (png.name if png.exists() else None)

    with ThreadPoolExecutor(max_workers=8) as ex:
        return {k: v for k, v in ex.map(one, list(d.servos.values())) if v}



def _fingertip_steps(d: Design) -> List[str]:
    """The fingertips' last step: hard plastic as printed, or (`tpu_tips`) a
    TPU cover, or a gel cot, over each core."""
    if not d.tpu_tips:
        return ["Last, the fingertips: printed whole in hard plastic, the simulator's 28 mm, nothing to fit (a TPU "
              "cover over a smaller core is an option: the viewer's Build folder, or `--tpu-tips`).", ""]
    return [
        "Last, the TPU covers (`f<i>_cover`): print each open end down in TPU (95A "
        "prints easily; 85A grips more), 100% infill and no supports (the inside of its dome closes over itself "
        "layer by layer; support there could never come out), and push it over the core to the dome; its "
        "outside is the simulator's fingertip, as the cot's is. If it turns or slides, a few drops of "
        "cyanoacrylate under its open end hold it: TPU and PLA both take it, no primer. `COVER_FIT` in hand.scad sets its fit.", "",
        "A silicone gel finger cot (size L) fits the same core instead: roll it on, stretched to the dome, "
        "and cut it off where the fingertip narrows to its yoke. **Keeping a cot on.** Almost nothing sticks "
        "to cured silicone (its surface energy is very low), and "
        "PLA is not much better. The stretch (about 54% round the core) already grips the core; a bond only "
        "has to stop the cot rolling back or twisting when a grasp drags along the tip, so bond a band under "
        "the cuff (the cot's open end) and leave the dome free for feel.", "",
        "1. Prepare both surfaces: sand the core's cylinder lightly (220-400 grit) and wipe it with isopropyl "
        "alcohol; wipe the inside of the cot with alcohol too (cots come dusted or with release agent) and let "
        "both dry.",
        "2. Try first, removable: a 5-8 mm band of 3M 9731 round the core's cylinder just above where the cot "
        "will end, its acrylic side on the PLA and its silicone side facing out, then roll the cot over it and "
        "press the cuff down for 30 s. Its silicone adhesive is made for silicone rubber; it peels at about "
        "3.7 N/cm (3M's figure on ABS), so it holds against sliding, not a hard pull.",
        "3. If the cot still creeps, permanent: Loctite SF 770 primer on the band of the core and the inside "
        "of the cuff, 1 minute to flash off, then a thin line of Loctite 406 under the cuff only, held 30 s. "
        "Cyanoacrylate cures hard, so keep it to the cuff where the cot does not flex. Henkel sells this kit "
        "for low-surface-energy plastics and elastomers; its hold on these cots is untested, so try it on a "
        "spare cot over a scrap print first. A cot glued this way is cut off to replace.",
        "4. Either way, a few tight turns of thread tied over the cuff, on the cylinder (not on the flare, "
        "where it narrows and a wrap slides off), squeeze it onto the core.", ""]


def assembly(d: Design, orders: Optional[Dict] = None, steps: Optional[Dict] = None) -> str:
    hand = d.hand
    ports = wiring(d)
    L = ["# Assembly", "",
         f"Hand `{design_id(hand)}`. Parts are named `f<finger>_l<link>` (the link after joint <link>), "
         "`f<finger>_tip`, `palm` (and `palm_beyond` past the cut); each part has its name engraved on a flat "
         "face.", "",
         "## Printing", "",
         "Print every file in `stl/` once, as it lies. Each part lies the way that keeps support off its fit "
         "surfaces, the arms of a U where they sit on the horns and the servo sockets (support there leaves "
         "plastic behind, and the U no longer goes over the horns or a servo into its socket): where it can, a U "
         "lies flat on the bed, both arms and the bridge standing as walls. Of the ways that do, the one with the "
         "link's length within its layers, for strength. The palm lies on its face. Supports go only under "
         "outside overhangs such as a fingertip's round side: keep them out of the U and the sockets.", "",
         "## 1. Servos", "",
         "Set each servo's ID and move it to its centre (position 2048) before fitting anything to its horns "
         "(Feetech's FD software, or the board).", "",
         "| Servo | ID | Joint | Held by | Horns in | Arms | Order | Board port |", "|---|---|---|---|---|---|---|---|"]
    names = {k: p.name for k, p in d.parts.items()}
    main_finger = next((i for i in range(len(hand.fingers)) if finger_section(hand, i) < 0), 0)
    for sp in sorted(d.servos.values(), key=servo_id):
        if sp.key == ("hinge",):
            joint, port = "palm hinge", ports[main_finger]
        else:
            _, i, j = sp.key
            kind = "bend" if abs(sp.S_child[2, 0]) > 0.99 else ("twist" if abs(sp.S_child[0, 0]) > 0.99 else "spread/oblique")
            how = ", turned" if sp.turned else (", flipped" if sp.flipped else "")
            joint, port = f"finger {i} joint {j} ({kind}{how})", ports[i]
        arms = {"u": "two (driven + idler)", "single": "one on the driven horn (idler horn off; flange cup)",
                "crossing": "plate on the driven horn"}[sp.yoke]
        held = names[sp.parent]
        order = (orders or {}).get(sp.key) or "servo first"
        L.append(f"| {'/'.join(map(str, sp.key))} | {servo_id(sp)} | {joint} | {held} | {names[sp.child]} | "
                 f"{arms} | {order} | {port} |")
    L += ["",
          "Servos marked 'one on the driven horn' (a twist): unscrew the idler horn's centre screw and pull the "
          "horn off. The bare stub goes through the plate of a flange cup on the part before the joint: slide the "
          "case into the cup along its axis and screw its idler face to the plate (4 box screws, near and far "
          "holes). Do this before that part goes onto the previous servo's horns: the screwdriver reaches the "
          "screws through the holes in that part's bridge.", "",
          "## 2. Fitting a link to a servo's horns (every joint)", "",
          "1. Take out both horns' centre screws.",
          "2. Slide the link's yoke over the horns from the servo's front, its arms flat on the horns, with the "
          "joint at its zero pose (the finger straight, the link on the line of the one before).",
          "3. Put the centre screws back through the arms' holes.",
          "4. Each arm: 4 x M2 x 4 into its horn, each head down in its counterbore.", "",
          "## 3. Palm", "",
          "The palm is a tray: a plate whose face stands 3.5 mm over the base servos' tops, one wall round its "
          "edge and a grid of ribs under the face, open at the back. Each base servo screws straight into its "
          "housing under the face; each finger's base turns in a walled pocket, open where the finger leaves "
          "the palm. Every finger is built off the hand on its base servo (step 4) and slotted into the palm "
          "whole, so no screwdriver needs a way through the palm to an arm.", "",
          "1. A finger whose base servo lies at the palm's edge slides in from the edge, the servo's back end "
          "into its housing; one rising out of the face drops in through its window; a crossing's goes in from "
          "the palm's open back, the finger up through its pocket.",
          "2. Screw the base servo's case to its housing: the screwdriver reaches the case screws along the "
          "servo's axis under the face, or from outside through the holes in the palm's wall. Two screws on "
          "one side are enough where the other side is closed in.",
          "3. The cables leave through the side walls' windows and out at the palm's open back.", ""]
    if hand.palm_joints:
        L += ["3. The hinge servo sits in a housing of the main palm; `palm_beyond` is fitted to its horns as in "
              "step 2.", ""]
    if steps:
        L += ["## Pictures", "",
              "Each joint: the part holding the servo, the servo (horns, centre screws, case screws in gold) and "
              "the next link pulled off the way it slides on, with its arm screws.", ""]
        for sp in sorted(d.servos.values(), key=servo_id):
            if sp.key in steps:
                L += [f"**Servo {'/'.join(map(str, sp.key))}** (ID {servo_id(sp)}, "
                      f"{(orders or {}).get(sp.key) or 'servo first'}): `{names[sp.parent]}` holds it, "
                      f"`{names[sp.child]}` goes on its horns.", "", f"![servo {sp.key}](steps/{steps[sp.key]})", ""]
    L += ["## 4. Fingers, built off the hand", "",
          "Each finger from its base servo out, on the bench, then into the palm (step 3). For each joint, in "
          "the order the table gives:", "",
          "- **servo first:** slide the servo into its housing from the front (its horns pass through the "
          "slots), push it to the back wall and screw the case to the side plates (4 of the servo's box screws, "
          "through the far holes). Then fit the part the table's 'Horns in' names to its horns (step 2).",
          "- **link first:** fit that part to the servo's horns on the bench (step 2), then slide the "
          "servo, part and all, into its housing from the front and screw the case to the side plates.", "",
          "A flipped servo lies along the link after its joint: that link holds its case, and the link before "
          "it carries its horns (so that link has a yoke at each end). A turned one stands on the finger's back.", "",
          *_fingertip_steps(d),
          "## 5. Cables", "",
          "Each finger's servos are daisy-chained: board port -> base servo -> next servo, each servo's two "
          "sockets taking the cable in and the cable on (a finger's last servo leaves one free). Every socket "
          "has room for its plug and a way out for its wire; where a link's connector covers a socket, a slot "
          "through the connector leads to the finger's back. Plug in before a servo's link goes on where the "
          "link closes over the socket. Leave about 25 mm of slack across each joint and tie the cable to the "
          "links. The palm's cables run in its open back.", "",
          "| Finger | Board port |", "|---|---|"]
    for i in range(len(hand.fingers)):
        L.append(f"| {i} | {ports[i]} |")
    L += ["", "## 6. Board", ""]
    if d.board:
        y, z = d.board["centre"]
        uy, uz = d.board["usb_faces"]
        L += ["", f"The board lies on the palm's back, its parts facing out, screwed to the four standoffs "
              f"with M2 x 8 pan heads (its centre at y {y:.0f}, z {z:.0f} mm in the palm's frame, its USB-C "
              f"and 12 V edge facing ({uy:.2f}, {uz:.2f}) in y, z). Fit it last: it covers part of the palm's "
              "open back, where the cables run under it."]
    else:
        L += ["", "The palm's back has no room for the board: it floats on its cables (tie it where it suits)."]
    L += ["",
          "## 7. Calibration", "",
          "The horns' 8 holes every 45 degrees and the 25-tooth spline put each link within about a degree of "
          "its zero pose; set each servo's zero offset so that position 2048 is the finger straight. A "
          "joint's positive direction in the grammar may be either way round on the servo: check each one "
          "with a small move before running the hand.", ""]
    return "\n".join(L)
