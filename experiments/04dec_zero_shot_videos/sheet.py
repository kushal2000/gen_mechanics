"""Tile camera-candidate stills (contact_sheet.sh) into one contact sheet: rows = hands, columns = angles.

    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/sheet.py [--gen 23]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DISPLAY = {"wuji": "Wuji", "allegro": "Allegro", "leap": "LEAP", "xhand": "XHand", "tesollo": "Tesollo DG-5F",
           "dex3": "Dex3-1", "shadow": "Shadow", "sharpa": "SHARPA"}
ANG = {"A": "A: 3/4 front, thumb side, 20 deg", "B": "B: 3/4 front, pinky side, 20 deg",
       "C": "C: 3/4 front, thumb side, 12 deg (low)"}

ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, default=23); a = ap.parse_args()
d = HERE / f"tests/cams_gen{a.gen}"
hands = [h for h in DISPLAY if any((d / f"{h}_{k}.png").exists() for k in ANG)]
tw, th, lw, top = 640, 360, 190, 50
im = Image.new("RGB", (lw + 3 * tw + 2 * 6, top + len(hands) * (th + 6)), "white"); dr = ImageDraw.Draw(im)
fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
for j, (k, lab) in enumerate(ANG.items()):
    dr.text((lw + j * (tw + 6) + 8, 14), lab, font=fb, fill=(25, 25, 25))
for i, h in enumerate(hands):
    y = top + i * (th + 6)
    dr.text((8, y + th // 2 - 12), DISPLAY[h], font=fb, fill=(25, 25, 25))
    for j, k in enumerate(ANG):
        p = d / f"{h}_{k}.png"
        if p.exists():
            im.paste(Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS), (lw + j * (tw + 6), y))
out = REPO / "plot_figures/01_splash/zero_shot/videos/colour_check/camera_contact_sheet.png"
out.parent.mkdir(parents=True, exist_ok=True); im.save(out); print(out)
