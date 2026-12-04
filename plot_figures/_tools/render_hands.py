"""Photoreal stills of robot-hand URDFs (grammar designs or vendor hands), built on blender_look.py (4 Dec 2026).

Every hand is shot the same way: the palm frame is fixed to the world (palm normal up on the side the fingers curl
toward, mean finger direction +Y), the fingers are lightly curled (flexion joints at --curl = 0.3 of their positive range), and a
camera at fixed elevation / azimuth auto-frames it inside a circle (insets) or a square.

Looks (--look):
  product  transparent PNG, soft studio HDRI + warm key light, a shadow catcher for the contact shadow (insets, paper)
  table    the hand resting on a black anodised T-slot table, warm HDRI, shallow depth of field (website, gallery)
  white    the hand on a seamless white paper sweep (opaque white background)
Colours (--colours): jointkind (grammar: flexion blue, abduction red, roll green links, anodised palm, dark axles at
every joint) or vendor (URDF / .mtl / .dae colours).

    python plot_figures/_tools/render_hands.py URDF_OR_FOLDER [...] --out DIR [--look product] [--res 2000]
        [--preset still|fast|preview] [--curl 0.22] [--elev 50] [--azim -35] [--fit circle|square] [--list CSV]
    python plot_figures/_tools/render_hands.py --sheet SHEET.png --out DIR [--captions CSV] [--cols 6]
A folder argument renders every *.urdf in it or in its subfolders (make_frontier.py's urdfs/<id>/<id>.urdf layout);
--list takes a CSV with a `urdf` column (paths relative to the CSV's folder or its parent). Output: DIR/<stem>.png.
Re-executes itself under experiments/04dec_hand_renders/.venv_bpy (bpy 4.2) when bpy is not importable.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = next(p for p in HERE.parents if (p / ".git").exists())
VENV_PY = R / "experiments/04dec_hand_renders/.venv_bpy/bin/python"
sys.path.insert(0, str(HERE))


def hand_world_pose(kin, flip=False):
    """Root -> world rotation putting the palm normal (finger-curl side) on +Z and the fingers along +Y."""
    up, fw = kin.palm_frame()
    if flip:
        up = -up
    side = np.cross(fw, up); T = np.eye(4); T[:3, :3] = np.stack([side, fw, up]); return T


LOOKS = dict(
    product=dict(background="transparent", table="shadow", hdri="studio_small_09", hdri_strength=0.9, key_power=0.9,
                 look="AgX - Punchy", world_diffuse=False, top_power=1.0, rim_power=0.5),
    table=dict(background="hdri_blur", table="tslot", hdri="brown_photostudio_02", hdri_strength=0.55, key_power=1.1,
               bg_colour="#2A2622"),
    white=dict(background="colour", table="studio", hdri="studio_small_09", hdri_strength=1.0, key_power=0.8,
               bg_colour="#F4F2EE"))


def render_one(urdf, dst, a):
    import blender_look as bl
    kin = bl.Hand(urdf); q = kin.pose("curl" if a.curl > 0 else "rest", a.curl); B = hand_world_pose(kin, a.palm_down)
    W, _ = kin.fk(q, B); P = kin.vis_points(W, list(kin.links))
    zmin = float(P[:, 2].min()); ctr = (P.min(0) + P.max(0)) / 2; size = float(np.linalg.norm(P.max(0) - P.min(0)))
    bl.setup_scene(preset=a.preset, resolution=(a.res, a.res if a.fit == "circle" else int(a.res * a.aspect)),
                   table_z=zmin - 0.0004, light_scale=max(size, 0.08) / 0.25, light_target=ctr, exposure=a.exposure,
                   samples=a.samples, **dict(LOOKS[a.look], **{k: v for k, v in dict(
                       hdri=a.hdri, hdri_strength=a.hdri_strength, key_power=a.key_power, look=a.tone).items() if v is not None},
                       **{k: eval(v) for k, v in (kv.split("=") for kv in a.extra.split(",") if kv)}))
    rob = bl.add_urdf(urdf, colours=a.colours, q=q, base_pose=B, axles=a.axles)
    pts = bl.robot_points(rob)
    fstop = a.fstop if a.fstop > 0 else (4.0 if a.look == "table" else None)
    bl.frame_points(pts, a.elev, a.azim, lens=a.lens, margin=a.margin, fit=a.fit, fstop=fstop,
                    aspect=1.0 if a.fit == "circle" else 1 / a.aspect)
    if fstop:                                                       # focus on the hand's centre
        import bpy
        cam = bpy.context.scene.camera
        cam.data.dof.focus_distance = float(np.linalg.norm(np.array(cam.matrix_world.translation) - ctr))
    bl.render(dst)
    kinds = "".join({"flex": "F", "abd": "A", "roll": "R"}[kin.kind[n]] for f in kin.fingers for n in f["joints"])
    return f"{len(kin.fingers)} fingers, {len(kin.kind)} joints ({kinds})"


def contact_sheet(a):
    from PIL import Image, ImageDraw, ImageFont
    src = Path(a.out); caps = {}
    if a.captions:
        with open(a.captions) as f:
            for r in csv.DictReader(f):
                caps[r["name"]] = r["caption"]
    names = list(caps) if caps else sorted(p.stem for p in src.glob("*.png"))
    ims = [(n, src / f"{n}.png") for n in names if (src / f"{n}.png").exists()]
    cols = a.cols; rows = math.ceil(len(ims) / cols); cell = a.cell; cap_h = int(cell * 0.17) if caps else 0
    sheet = Image.new("RGB", (cols * cell, rows * (cell + cap_h)), "white"); dr = ImageDraw.Draw(sheet); font = None
    for fp in ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
               "/usr/share/fonts/dejavu/DejaVuSerif.ttf"):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, max(12, cell // 17)); break
    for k, (n, p) in enumerate(ims):
        im = Image.open(p).convert("RGBA"); im.thumbnail((cell, cell), Image.LANCZOS)
        x, y = (k % cols) * cell, (k // cols) * (cell + cap_h)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2), im)
        for j, line in enumerate(caps.get(n, "").split("|")):
            dr.text((x + cell // 2, y + cell + j * (cap_h // 2)), line, fill=(45, 45, 45), font=font, anchor="ma")
    sheet.save(a.sheet, dpi=(300, 300)); print("->", a.sheet)


def gather(paths, list_csv=None, col="urdf"):
    out = []
    if list_csv:
        base = Path(list_csv).resolve().parent
        with open(list_csv) as f:
            for r in csv.DictReader(f):
                p = Path(r[col]); out.append(p if p.is_absolute() else (base / p if (base / p).exists() else base.parent / p))
    for p in map(Path, paths):
        out += (sorted(p.glob("*.urdf")) + sorted(p.glob("*/*.urdf"))) if p.is_dir() else [p]
    seen, res = set(), []
    for p in out:
        if str(p.resolve()) not in seen:
            seen.add(str(p.resolve())); res.append(p.resolve())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*"); ap.add_argument("--out", required=True)
    ap.add_argument("--list"); ap.add_argument("--list-col", default="urdf")
    ap.add_argument("--look", choices=list(LOOKS), default="product")
    ap.add_argument("--colours", choices=["jointkind", "vendor", "single"], default="jointkind")
    ap.add_argument("--preset", choices=["still", "fast", "preview"], default="still")
    ap.add_argument("--res", type=int, default=2000); ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--aspect", type=float, default=1.0, help="height / width for --fit square")
    ap.add_argument("--curl", type=float, default=0.3); ap.add_argument("--palm-down", action="store_true")
    ap.add_argument("--elev", type=float, default=50); ap.add_argument("--azim", type=float, default=-35)
    ap.add_argument("--lens", type=float, default=70); ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--fit", choices=["circle", "square"], default="circle")
    ap.add_argument("--fstop", type=float, default=0.0, help="depth of field (0 = look default: f/4 on table)")
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--hdri", default=None, help="override the look's HDRI ('none' = uniform white world)")
    ap.add_argument("--hdri-strength", type=float, default=None); ap.add_argument("--key-power", type=float, default=None)
    ap.add_argument("--extra", default="", help="extra setup_scene kwargs as k=v,k=v (python literals)")
    ap.add_argument("--tone", default=None, help="AgX look, e.g. 'AgX - Punchy' (default: AgX - Medium High Contrast)")
    ap.add_argument("--axles", dest="axles", action="store_true", default=None)
    ap.add_argument("--no-axles", dest="axles", action="store_false")
    ap.add_argument("--suffix", default=""); ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sheet"); ap.add_argument("--captions"); ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--cell", type=int, default=420)
    a = ap.parse_args()
    if a.hdri == "none":
        a.hdri = ""
    if a.sheet:
        return contact_sheet(a)
    urdfs = gather(a.inputs, a.list, a.list_col)
    if not urdfs:
        sys.exit("no URDFs found")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(urdfs):
        dst = out / f"{u.stem}{a.suffix}.png"
        if dst.exists() and not a.overwrite:
            print(f"[{i + 1}/{len(urdfs)}] skip {dst.name}", flush=True); continue
        t0 = time.time(); info = render_one(u, dst, a)
        print(f"[{i + 1}/{len(urdfs)}] {u.stem}: {info}, {time.time() - t0:.1f}s -> {dst}", flush=True)


if __name__ == "__main__":
    if "--sheet" not in sys.argv:
        try:
            import bpy  # noqa: F401
        except ImportError:
            if VENV_PY.exists() and Path(sys.prefix).resolve() != VENV_PY.parent.parent.resolve():
                os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])
            raise
    main()
