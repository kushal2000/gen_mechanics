"""Deliverables from the Blender frame folders (replay_blender.py output), 4 Dec 2026.

    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/compose.py [--picks experiments/04dec_zero_shot_videos/picks.json]

picks.json: [{"hand": "wuji", "display": "Wuji", "gen": 23, "frames": <frame dir of one full episode>,
              optional "start" / "end" (s, the trimmed clip), "still_t" (s)}]   (one entry per hand, grid order)
Writes into plot_figures/01_splash/zero_shot/videos/:
  <hand>_gen<G>_<N>goals.mp4              trimmed clip, clean (N = goals reached inside the clip)
  captioned/<hand>_gen<G>_<N>goals.mp4    the same with a small caption (hand, "zero-shot", running goal count)
  <hand>_gen<G>_still.png                 one full-resolution frame (pen on its goal ghost)
  extended/<hand>_gen<G>_ep<E>_<goals>goals_full.mp4    the whole episode, clean
  extended/<hand>_gen<G>_ep<E>_<goals>goals_filmstrip.png   8 evenly spaced frames + a goal timeline
  all8_grid.mp4                           2 x 4 montage of the trimmed clips (square crops), hand names + goals
  picks_resolved.json                     what was cut where (the README's table)
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
ENC = dict(codec="libx264", quality=None, macro_block_size=None, pixelformat="yuv420p",
           output_params=["-crf", "17", "-preset", "slow", "-movflags", "+faststart"])


def trim(goals, pen_z, fps, pick):
    """(start, end, still) frame indices: start 1.0 s before the pen first leaves the table; end 1.0 s after the last
    goal inside a 15 s window (>= 5 s); still 2 frames before the middle goal of the clip (pen on the ghost), or at
    the highest lift if the clip has no goal. --picks start / end / still_t override."""
    n = len(goals); z = np.asarray(pen_z); g = np.asarray(goals)
    up = np.nonzero(z > float(np.median(z[:10])) + 0.02)[0]
    s = max(0, int(up[0]) - fps) if len(up) else 0
    if "start" in pick:
        s = int(pick["start"] * fps)
    ev = [i for i in range(1, n) if g[i] > g[i - 1]]
    win = [i for i in ev if s <= i <= s + 14 * fps]
    e = min(n, win[-1] + fps) if win else min(n, s + 10 * fps)
    if e - s < 5 * fps:
        e = min(n, s + 5 * fps); s = max(0, e - 5 * fps)
    if "end" in pick:
        e = min(n, int(pick["end"] * fps))
    win = [i for i in ev if s <= i < e]
    if "still_t" in pick:
        st = int(pick["still_t"] * fps)
    elif win:
        st = max(s, win[(len(win) - 1) // 2] - 2)
    else:
        st = s + int(np.argmax(z[s:e]))
    return s, e, st, ev


def pill(d, xy, text, font, fg=(30, 30, 30), bg=(255, 255, 255, 215), pad=(16, 8), anchor="lt"):
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    x -= w if anchor[0] == "r" else 0
    y -= h if anchor[1] == "b" else 0
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg)
    d.text((x + pad[0] - l, y + pad[1] - t), text, font=font, fill=fg)


def caption(img: Image.Image, display: str, goals: int, scale: float = 1.0) -> Image.Image:
    im = img.convert("RGBA"); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    W, H = im.size; m = int(28 * scale)
    pill(d, (m, H - m), display, ImageFont.truetype(FONT_B, int(24 * scale)), anchor="lb",
         pad=(int(15 * scale), int(7 * scale)))
    pill(d, (W - m, H - m), f"goals  {goals}", ImageFont.truetype(FONT, int(24 * scale)), anchor="rb",
         pad=(int(15 * scale), int(7 * scale)))
    return Image.alpha_composite(im, ov).convert("RGB")


def frame(d: Path, k: int) -> np.ndarray:
    return np.asarray(Image.open(d / f"{k:05d}.png").convert("RGB"))


def filmstrip(d: Path, goals, fps, out: Path, title: str, n=8):
    T = len(goals); idx = np.linspace(0, T - 1, n).round().astype(int)
    ev = [i for i in range(1, T) if goals[i] > goals[i - 1]]
    tw, th, gap = 480, 270, 8
    W = n * tw + (n - 1) * gap; H = 64 + th + 120
    im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
    fb, f = ImageFont.truetype(FONT_B, 26), ImageFont.truetype(FONT, 20)
    dr.text((0, 14), title, font=fb, fill=(25, 25, 25))
    for j, k in enumerate(idx):
        x = j * (tw + gap)
        im.paste(Image.fromarray(frame(d, k)).resize((tw, th), Image.LANCZOS), (x, 64))
        near = any(abs(k - e) <= fps // 3 for e in ev)
        if near:                                            # a goal reached within 1/3 s of this frame
            dr.rectangle([x, 64, x + tw - 1, 64 + th - 1], outline=(26, 170, 60), width=6)
        dr.text((x + 6, 64 + th + 8), f"t = {k / fps:.1f} s   goals {goals[k]}" + ("   (goal)" if near else ""),
                font=f, fill=(26, 140, 50) if near else (60, 60, 60))
    # timeline: the episode, a tick per goal reached, a dot per filmstrip frame
    y = 64 + th + 70; x0, x1 = 10, W - 10
    dr.line([x0, y, x1, y], fill=(150, 150, 150), width=3)
    X = lambda k: x0 + (x1 - x0) * k / max(T - 1, 1)  # noqa: E731
    for e in ev:
        dr.line([X(e), y - 14, X(e), y + 14], fill=(26, 170, 60), width=4)
    for j, k in enumerate(idx):
        dr.ellipse([X(k) - 6, y - 6, X(k) + 6, y + 6], fill=(40, 40, 40))
    dr.text((x0, y + 18), f"0 s", font=f, fill=(90, 90, 90))
    dr.text((x1 - 70, y + 18), f"{(T - 1) / fps:.1f} s", font=f, fill=(90, 90, 90))
    dr.text((W // 2 - 260, y + 18), f"green ticks: goal reached ({len(ev)} goals)", font=f, fill=(26, 140, 50))
    im.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", default=str(HERE / "picks.json"))
    ap.add_argument("--out", default=str(REPO / "plot_figures/01_splash/zero_shot/videos"))
    ap.add_argument("--tile", type=int, default=540); ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--final", action="store_true",
                    help="final layout: clean/ captioned/ stills/ extended/; picks carry clip_frames (a separate render "
                         "of the clip window, camera fitted to it) + frames (the whole episode, fitted to it)")
    ap.add_argument("--hands", nargs="*", help="only these hands (picks_resolved.json is merged, not replaced)")
    ap.add_argument("--what", default="clip,full", help="clip and/or full")
    ap.add_argument("--grid", default="", help="grid file name (any number of picks, 4 per row); default all8_grid.mp4 "
                                                 "for exactly 8")
    a = ap.parse_args()
    out = Path(a.out)
    CL, ST = (out / "clean", out / "stills") if a.final else (out, out)
    for x in (CL, ST, out / "captioned", out / "extended"):
        x.mkdir(parents=True, exist_ok=True)
    picks = json.loads(Path(a.picks).read_text())
    rpath = out / "picks_resolved.json"
    old = {r["hand"]: r for r in json.loads(rpath.read_text())} if (a.hands and rpath.exists()) else {}
    resolved, grid = [], []
    for p in picks:
        if a.hands and p["hand"] not in a.hands:
            if p["hand"] in old:
                resolved.append(old[p["hand"]])
            continue
        r = dict(old.get(p["hand"], {}))
        r.update({"hand": p["hand"], "display": p["display"], "gen": p["gen"]})
        if "clip" in a.what:
            if "clip_frames" in p:                          # the clip window is its own render: use all of it
                d = REPO / p["clip_frames"]; log = json.loads((d / "render_log.json").read_text())
                Z = np.load(REPO / log["npz"]); fps, goals = log["fps"], log["goals"]
                k0 = round((p["clip_start_s"] + 0.5 / fps) * fps)
                g0 = int(Z["goals"][2 * k0 - 1]) if k0 > 0 else 0
                q = {"start": 0, "end": 1e9}
                s, e, st, ev = trim(goals, log["pen_z"], fps, q)
                st = max(0, ev[(len(ev) - 1) // 2] - 2) if ev else int(np.argmax(log["pen_z"]))
                t0 = k0 / fps
            else:
                d = REPO / p["frames"]; log = json.loads((d / "render_log.json").read_text())
                fps, goals = log["fps"], log["goals"]
                s, e, st, ev = trim(goals, log["pen_z"], fps, p)
                g0 = goals[s - 1] if s > 0 else 0; t0 = 0.0
            n_goals = goals[e - 1] - g0
            base = f"{p['hand']}_gen{p['gen']}_{n_goals}goals"
            w1 = imageio.get_writer(CL / f"{base}.mp4", fps=fps, **ENC)
            w2 = imageio.get_writer(out / "captioned" / f"{base}.mp4", fps=fps, **ENC)
            for k in range(s, e):
                f = frame(d, k); w1.append_data(f)
                w2.append_data(np.asarray(caption(Image.fromarray(f), p.get("caption", f"{p['display']}  ·  zero-shot"),
                                                     goals[k] - g0)))
            w1.close(); w2.close()
            Image.fromarray(frame(d, st)).save(ST / f"{p['hand']}_gen{p['gen']}_still.png")
            r.update({"clip": f"{CL.relative_to(out)}/{base}.mp4".lstrip("./"), "clip_goals": int(n_goals),
                      "clip_start_s": round(t0 + s / fps, 2), "clip_end_s": round(t0 + e / fps, 2),
                      "still": f"{ST.relative_to(out)}/{p['hand']}_gen{p['gen']}_still.png".lstrip("./"),
                      "still_t_s": round(t0 + st / fps, 2), "clip_frames": str(d.relative_to(REPO)),
                      "s_per_frame_clip": log["s_per_frame_mean"]})
            grid.append((p, d, s, e, goals, g0))
            print(f"{base}: {r['clip_start_s']}-{r['clip_end_s']} s", flush=True)
        if "full" in a.what:
            d = REPO / p["frames"]; log = json.loads((d / "render_log.json").read_text())
            meta = json.loads(str(np.load(REPO / log["npz"])["meta"]))
            fps, goals = log["fps"], log["goals"]; n = log["n_frames"]
            full = f"{p['hand']}_gen{p['gen']}_ep{meta['id']:03d}_{meta['goals']}goals_full"
            if not a.skip_full:
                w = imageio.get_writer(out / "extended" / f"{full}.mp4", fps=fps, **ENC)
                for k in range(n):
                    w.append_data(frame(d, k))
                w.close()
            filmstrip(d, goals, fps, out / "extended" / f"{full.replace('_full', '')}_filmstrip.png",
                      f"{p['display']} ({p.get('context', 'zero-shot')}, gen {p['gen']} policy, episode {meta['id']}): {meta['goals']} goals "
                      f"in {(n - 1) / fps:.1f} s, ended: {meta['ended']}")
            r.update({"episode": meta["id"], "goals_in_episode": meta["goals"], "episode_s": round(n / fps, 1),
                      "ended": meta["ended"], "full": f"extended/{full}.mp4", "npz": log["npz"],
                      "frames": p["frames"], "s_per_frame": log["s_per_frame_mean"]})
            print(f"{full}: {n} frames", flush=True)
        resolved.append(r)
    rpath.write_text(json.dumps(resolved, indent=1))
    for m in out.rglob("*.mp4"):                            # keep every file under 50 MB
        if m.stat().st_size > 49e6:
            print(f"WARNING {m} is {m.stat().st_size / 1e6:.0f} MB", flush=True)
    if len(grid) == 8 or (a.grid and len(grid) > 1):
        T, G = a.tile, a.gap
        L = max(e - s for _, _, s, e, _, _ in grid)
        nr = (len(grid) + 3) // 4; nc = min(4, len(grid))
        if a.grid and len(grid) % 4:              # e.g. 9 designs: rows of 5 + 4 -> use 5 columns
            nc = (len(grid) + 1) // 2 if len(grid) <= 10 else 4; nr = (len(grid) + nc - 1) // nc
        W, H = nc * T + (nc - 1) * G, nr * T + (nr - 1) * G
        fb, f = ImageFont.truetype(FONT_B, 24), ImageFont.truetype(FONT, 20)
        w = imageio.get_writer(out / (a.grid or "all8_grid.mp4"), fps=30, **ENC)
        for t in range(L):
            im = Image.new("RGB", (W, H), (255, 255, 255))
            for k, (p, d, s, e, goals, g0) in enumerate(grid):
                j = min(s + t, e - 1)                       # a shorter clip holds its last frame
                fr = frame(d, j); h_, w_ = fr.shape[:2]; c = (w_ - h_) // 2
                tile = Image.fromarray(fr[:, c:c + h_]).resize((T, T), Image.LANCZOS).convert("RGBA")
                ov = Image.new("RGBA", tile.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
                pill(dr, (12, 12), p.get("grid_label", p["display"]), fb, pad=(14, 7))
                pill(dr, (T - 12, T - 12), f"goals {goals[j] - g0}", f, anchor="rb", pad=(14, 7))
                im.paste(Image.alpha_composite(tile, ov).convert("RGB"), ((k % nc) * (T + G), (k // nc) * (T + G)))
            w.append_data(np.asarray(im))
        w.close()
        print(f"{a.grid or 'all8_grid.mp4'}: {L} frames, {nr} x {nc}", flush=True)


if __name__ == "__main__":
    main()
