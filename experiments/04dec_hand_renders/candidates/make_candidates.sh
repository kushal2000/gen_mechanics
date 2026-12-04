#!/bin/bash
# Candidate looks, side by side (4 Dec): rows = product / table / white looks on three gen-25 corners (joint-kind
# colours), and the table look on three vendor hands (vendor colours). Writes candidates.png (+ .pdf).
set -euo pipefail
cd /share/portal/kk837/gen_mechanics
C=experiments/04dec_hand_renders/candidates; U=plot_figures/01_splash/pareto_frontier_insets/urdfs
V=assets/urdf/unified_dynamics_commercial_hands
IDS="g0025r05_053266 g0025r05_042580 g0021r05_096886"
for look in product table white; do
  python3 plot_figures/_tools/render_hands.py $(for i in $IDS; do echo $U/$i; done) --out $C/$look --look $look --res 800 --samples 128
done
python3 plot_figures/_tools/render_hands.py $V/wuji2/wuji2_left_canoncmount.urdf $V/allegro/allegro_left_canoncmount.urdf \
  $V/leap/leap_left_canoncmount_abd30.urdf --out $C/vendor_table --look table --colours vendor --res 800 --samples 128
experiments/04dec_hand_renders/.venv_bpy/bin/python - <<'PY'
from PIL import Image, ImageDraw, ImageFont
C = "experiments/04dec_hand_renders/candidates"
rows = [("product", "A  product (transparent, studio + contact shadow)", "g0025r05_053266 g0025r05_042580 g0021r05_096886"),
        ("table", "B  T-slot table, warm HDRI, f/4 depth of field", "g0025r05_053266 g0025r05_042580 g0021r05_096886"),
        ("white", "C  seamless white sweep", "g0025r05_053266 g0025r05_042580 g0021r05_096886"),
        ("vendor_table", "D  look B with vendor colours (Wuji, Allegro, LEAP)", "wuji2_left_canoncmount allegro_left_canoncmount leap_left_canoncmount_abd30")]
S, H = 520, 40
sheet = Image.new("RGB", (3 * S, len(rows) * (S + H)), "white"); d = ImageDraw.Draw(sheet)
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22) if __import__("os").path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") else None
for i, (k, title, ids) in enumerate(rows):
    d.text((12, i * (S + H) + 8), title, fill=(30, 30, 30), font=f)
    for j, n in enumerate(ids.split()):
        im = Image.open(f"{C}/{k}/{n}.png").convert("RGBA").resize((S, S), Image.LANCZOS)
        sheet.paste(im, (j * S, i * (S + H) + H), im)
sheet.save(f"{C}/candidates.png", dpi=(300, 300)); sheet.save(f"{C}/candidates.pdf", dpi=(300, 300)); print(f"{C}/candidates.png")
PY
