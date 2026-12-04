"""Vendor-colour check (4 Dec 2026): per hand, one Blender frame of a recorded zero-shot episode (the render URDF,
render_urdfs/<hand>.urdf, posed from Isaac) next to the traced VENDOR URDF alone at q = 0 with blender_look's own
vendor colours (URDF rgba, then .mtl, then .dae), same look and preset. Matching colours = the mapping is right.

    experiments/04dec_hand_renders/.venv_bpy/bin/python experiments/04dec_zero_shot_videos/colour_check.py [hand ...]
Writes plot_figures/01_splash/zero_shot/videos/colour_check/<hand>_colour_check.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "plot_figures/_tools")); sys.path.insert(0, str(HERE))
import blender_look as bl  # noqa: E402
from replay_blender import Replay, PEN_HEX, GOAL_HEX, box_obj  # noqa: E402
from vendor_colours import VENDOR_URDF  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

VNAME = {"wuji": "wuji2", "sharpa": "sharpa"}
DISPLAY = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "tesollo": "Tesollo DG-5F",
           "dex3": "Dex3-1", "shadow": "Shadow", "sharpa": "SHARPA"}
OUT = REPO / "plot_figures/01_splash/zero_shot/videos/colour_check"
TMP = HERE / "tests/colour_check"


def ours(h: str) -> Path:
    npz = sorted((HERE / "replays" / f"{h}_gen23").glob("*.npz"))[0]
    rp = Replay(npz); Z = rp.Z
    T = len(Z["t"]); s = T // 3
    top = float(Z["table_top"])
    bl.setup_scene(preset="fast", resolution=(1000, 1000), table="matte", table_z=top, light_target=(0, 0, top + 0.08))
    rob = bl.add_urdf(rp.urdf, colours="vendor"); rob.set_link_poses(rp.link_poses(s))
    L, D = float(Z["pen_length"]), float(Z["pen_diameter"])
    pen = box_obj("pen", (L, D, D), PEN_HEX); bl.set_pose(pen, bl.pose_matrix(Z["pen_pos"][s], Z["pen_quat"][s]))
    bl.frame_points(bl.robot_points(rob), 22, -40, lens=60, margin=0.12, fit="square")
    return bl.render(TMP / f"{h}_ours.png")


def vendor(h: str) -> Path:
    urdf = next(u for u in VENDOR_URDF[VNAME.get(h, h)] if u.exists())
    bl.setup_scene(preset="fast", resolution=(1000, 1000), table="matte", table_z=0.0, light_target=(0, 0, 0.1))
    kin = bl.Hand(urdf)
    up, fw = kin.palm_frame()
    Rw = np.eye(4); Rw[:3, :3] = np.stack([np.cross(-up, fw), fw, -up]); Rw[:3, 3] = [0, 0, 0.16]
    rob = bl.add_urdf(urdf, colours="vendor", base_pose=Rw)
    keep = [l for l in rob.objects if h != "sharpa" or l.startswith("left_")]
    for l, obs in rob.objects.items():
        if l not in keep:
            for ob in obs:
                ob.hide_render = True
    bl._bpy().context.view_layer.update()
    import mathutils
    P = np.array([ob.matrix_world @ mathutils.Vector(c) for l in keep for ob in rob.objects[l] for c in ob.bound_box])
    bl.frame_points(P, 22, -40, lens=60, margin=0.12, fit="square")
    return bl.render(TMP / f"{h}_vendor.png"), urdf


def main() -> None:
    hands = sys.argv[1:] or list(DISPLAY)
    OUT.mkdir(parents=True, exist_ok=True)
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    for h in hands:
        a = ours(h); b, urdf = vendor(h)
        im = Image.new("RGB", (2020, 1110), "white"); d = ImageDraw.Draw(im)
        im.paste(Image.open(a).convert("RGB"), (0, 110)); im.paste(Image.open(b).convert("RGB"), (1020, 110))
        d.text((10, 8), f"{DISPLAY[h]}: vendor-colour check", font=fb, fill=(20, 20, 20))
        d.text((10, 62), "zero-shot replay (render_urdfs/" + h + ".urdf, Isaac poses)", font=f, fill=(60, 60, 60))
        d.text((1030, 62), f"vendor URDF alone, q = 0 ({urdf.parent.name}/{urdf.name})", font=f, fill=(60, 60, 60))
        im.save(OUT / f"{h}_colour_check.png")
        print(h, "->", OUT / f"{h}_colour_check.png", flush=True)


if __name__ == "__main__":
    main()
