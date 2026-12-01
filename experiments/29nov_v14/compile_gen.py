"""Compilations for one generation of v14 renders (30 Nov 2026): videos/gen<G>/compilation_own_designs.mp4 (best own
design per finger count, f<n>_* folders) and compilation_zero_shot.mp4 (vendor hands + replicas): per hand a title card
with its filmed base rate, then its first successful episode (or, with none, its first failure, said so).

    .venv_isaacsim/bin/python experiments/29nov_v14/compile_gen.py --gen 10
"""
import argparse, json
from pathlib import Path
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, required=True); ap.add_argument("--mode", default="colour"); a = ap.parse_args()
V = Path(__file__).resolve().parents[2] / "debug_outputs/coevolve/v14/videos" / f"gen{a.gen:02d}"
try:
    big, mid = ImageFont.truetype("DejaVuSans-Bold.ttf", 26), ImageFont.truetype("DejaVuSans.ttf", 18)
except OSError:
    big = mid = ImageFont.load_default()
W, H, fps = 640, 480, 30
def card(lines):
    im = Image.new("RGB", (W, H), (20, 20, 20)); d = ImageDraw.Draw(im); y = 120
    for txt, f, col in lines:
        d.text((26, y), txt, font=f, fill=col); y += 42 if f is big else 30
    return np.asarray(im)
def build(dirs, title, sub, name):
    frames = [card([(title, big, (255, 255, 255))] + [(t, mid, (200, 200, 200)) for t in sub])] * (fps * 3)
    for d in dirs:
        sj = d / a.mode / "summary.json"
        if not sj.exists(): continue
        s = json.loads(sj.read_text()); n, k = len(s["episodes"]), s["episodes_with_goal"]
        clips = sorted((d / a.mode).glob("ep*_[1-9]*goals.mp4")) or sorted((d / a.mode).glob("ep*.mp4"))
        if not clips: continue
        frames += [card([(s["label"], big, (255, 255, 255)),
                         (f"{k} of {n} filmed episodes reached a goal ({s['goals_per_episode']:.2f} goals/ep)", mid, (255, 210, 120)),
                         (f"next: {clips[0].stem.replace('_', ', ')}" + ("" if k else " (a typical failure)"), mid, (200, 200, 200))])] * (fps * 2)
        frames += [f[:, :, :3] for f in imageio.mimread(clips[0], memtest=False)]
    if len(frames) > fps * 3:
        imageio.mimwrite(V / name, frames, fps=fps, quality=8, macro_block_size=None); print(V / name, round(len(frames) / fps), "s")
own = sorted(p for p in V.iterdir() if p.is_dir() and p.name[:1] == "f" and p.name[1:2].isdigit())
zs = sorted(p for p in V.iterdir() if p.is_dir() and p not in own)
build(own, f"v14 gen {a.gen}: best own design per finger count", ["trained on; sampled actions, as in training",
      "thumb orange (vendor) / fingers coloured in order; pen red, goal green"], "compilation_own_designs.mp4")
build(zs, f"v14 gen {a.gen}: zero-shot, never trained on these", ["calibrated = grammar joint signs + palm-centre origin",
      "sampled actions, as every eval; pen red, goal green"], "compilation_zero_shot.mp4")
