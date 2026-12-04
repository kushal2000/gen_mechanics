"""colour_check/fig1_angle_match.png: a 4 x 2 grid of the Blender stills (full 16:9 frames, the final camera / table)
for all 8 hands, and below them the current Fig. 1 tiles (Wuji, Allegro, LEAP, SHARPA) for comparison."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
fig = Image.open(REPO / "CoEvolve_Overleaf/figures/fig1_panels.png").convert("RGB")
s = 2999 / 2576
boxes = {"Wuji": (1918, 142, 2230, 450), "Allegro": (2247, 142, 2558, 450), "LEAP": (1918, 470, 2230, 778),
         "SHARPA": (2247, 470, 2558, 778)}
picks = json.loads((HERE / "picks.json").read_text())
order = ["wuji", "allegro", "leap", "sharpa", "shadow", "tesollo", "xhand", "dex3"]
disp = {p["hand"]: (p["display"], p["gen"]) for p in picks}
tw, th, g = 720, 405, 8
fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
T = 300
W = 4 * tw + 3 * g; H = 50 + 2 * (th + 40) + 50 + T + 10
out = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(out)
d.text((8, 12), "Blender replay (final camera): one WORLD-frame direction for all hands (Fig. 1's 0.30, -0.30, 0.14), "
       "EMA-0.08 target, distance fitted per hand so hand + pen never leave the frame; table at the sim's height and size",
       font=f, fill=(25, 25, 25))
for k, h in enumerate(order):
    x = (k % 4) * (tw + g); y = 50 + (k // 4) * (th + 40)
    p = HERE / f"tests/match/{h}.png"
    if p.exists():
        out.paste(Image.open(p).convert("RGB").resize((tw, th), Image.LANCZOS), (x, y + 32))
    d.text((x + 4, y + 4), f"{disp[h][0]} (gen {disp[h][1]})", font=fb, fill=(25, 25, 25))
y0 = 50 + 2 * (th + 40) + 10
d.text((8, y0), "current Fig. 1 tiles (Isaac render, per-finger colours):", font=fb, fill=(25, 25, 25))
for k, (n, b) in enumerate(boxes.items()):
    out.paste(fig.crop(tuple(int(v * s) for v in b)).resize((T, T), Image.LANCZOS), (k * (T + g), y0 + 36))
p = REPO / "plot_figures/01_splash/zero_shot/videos/colour_check/fig1_angle_match.png"; out.save(p); print(p)
