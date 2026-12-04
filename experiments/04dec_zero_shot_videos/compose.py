"""Deliverables for Fig. 1's zero-shot panel / the website from render_zs.py's raw clips (4 Dec 2026).

    .venv_isaacsim/bin/python experiments/04dec_zero_shot_videos/compose.py [--picks experiments/04dec_zero_shot_videos/picks.json]

picks.json: a list of {"hand": "wuji", "display": "Wuji", "gen": 23, "clip": <raw mp4 from render_zs.py>,
"grid": true (the clip used in the montage and for the still), optional "start" / "end" / "still_t" (s, raw clip time)}.
Per pick: a trimmed clip <hand>_gen<G>_<N>goals.mp4 (N = goals reached inside the trimmed clip); per hand: one still
<hand>_gen<G>_still.png; all8_grid.mp4 (2 x 4, hand-name labels, a running goal counter); picks_resolved.json (what
was cut where, for the README).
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


def trim(meta: list, fps: int, pick: dict) -> tuple[int, int, int]:
    """(start, end) frame indices and the still frame. Start 1.5 s before the pen first leaves the table; end 1 s after
    the last goal inside a 15 s window (>= 5 s); the still 2 frames before the middle goal (pen on the ghost), or at
    the highest pen lift if there is no goal."""
    n = len(meta)
    z = np.array([m["pen_z"] for m in meta]); g = np.array([m["goals"] for m in meta])
    rest = float(np.median(z[:10]))
    up = np.nonzero(z > rest + 0.02)[0]
    s = max(0, int(up[0]) - int(1.5 * fps)) if len(up) else 0
    if "start" in pick:
        s = int(pick["start"] * fps)
    ev = [i for i in range(1, n) if g[i] > g[i - 1]]
    in_win = [i for i in ev if s <= i <= s + int(14 * fps)]
    e = min(n, in_win[-1] + int(1.0 * fps)) if in_win else min(n, s + int(10 * fps))
    if e - s < 5 * fps:
        e = min(n, s + 5 * fps)
        s = max(0, e - 5 * fps)
    if "end" in pick:
        e = int(pick["end"] * fps)
    win = [i for i in ev if s <= i < e]
    if "still_t" in pick:
        st = int(pick["still_t"] * fps)
    elif win:
        st = max(s, win[(len(win) - 1) // 2] - 2)
    else:
        st = s + int(np.argmax(z[s:e]))
    return s, e, st


def pill(d: ImageDraw.ImageDraw, xy, text, font, fg=(25, 25, 25), bg=(255, 255, 255, 235), pad=(14, 6), anchor="lt"):
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    if anchor[0] == "r":
        x -= w
    if anchor[1] == "b":
        y -= h
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg)
    d.text((x + pad[0] - l, y + pad[1] - t), text, font=font, fill=fg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", default=str(HERE / "picks.json"))
    ap.add_argument("--out", default=str(REPO / "plot_figures/01_splash/zero_shot/videos"))
    ap.add_argument("--tile", type=int, default=540)
    ap.add_argument("--gap", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    picks = json.loads(Path(a.picks).read_text())
    resolved, grid = [], []
    for p in picks:
        clip = REPO / p["clip"]
        meta = json.loads(clip.with_suffix(".json").read_text())
        fps = meta["fps"]
        s, e, st = trim(meta["frames"], fps, p)
        g = [m["goals"] for m in meta["frames"]]
        n_goals = g[e - 1] - (g[s] if s > 0 else 0)
        name = f"{p['hand']}_gen{p['gen']}_{n_goals}goals"
        if any(r["file"] == f"{name}.mp4" for r in resolved):
            name += "_b"
        w = imageio.get_writer(out / f"{name}.mp4", fps=fps, **ENC)
        for i, f in enumerate(imageio.get_reader(clip)):       # streamed: 1080^2 clips do not fit in memory comfortably
            if s <= i < e:
                w.append_data(f)
            if i == st:
                still = f
            if i >= max(e, st):
                break
        w.close()
        r = {"file": f"{name}.mp4", "hand": p["hand"], "display": p["display"], "gen": p["gen"],
             "episode": meta["id"], "goals_in_episode": meta["goals"], "goals_in_clip": int(n_goals),
             "ended": meta["ended"], "raw_clip": p["clip"], "start_s": round(s / fps, 2), "end_s": round(e / fps, 2),
             "seconds": round((e - s) / fps, 1)}
        if p.get("grid"):
            Image.fromarray(still).save(out / f"{p['hand']}_gen{p['gen']}_still.png")
            r["still"] = f"{p['hand']}_gen{p['gen']}_still.png"; r["still_s"] = round(st / fps, 2)
            grid.append((p, out / f"{name}.mp4", g[s:e], g[s] if s > 0 else 0))
        resolved.append(r)
        print(f"{name}: {r['seconds']} s from {r['start_s']} s of episode {meta['id']} ({meta['goals']} goals)", flush=True)
    (out / "picks_resolved.json").write_text(json.dumps(resolved, indent=1))

    if len(grid) == 8:                                     # the montage, 2 x 4
        T, G = a.tile, a.gap
        L = max(len(gs) for _, _, gs, _ in grid)
        big, small = ImageFont.truetype(FONT_B, 26), ImageFont.truetype(FONT, 20)
        W, H = 4 * T + 3 * G, 2 * T + G
        readers = [imageio.get_reader(f) for _, f, _, _ in grid]
        last = [None] * 8
        w = imageio.get_writer(out / "all8_grid.mp4", fps=30, **ENC)
        for t in range(L):
            im = Image.new("RGB", (W, H), (255, 255, 255))
            for k, (p, _, gs, g0) in enumerate(grid):
                if t < len(gs):                            # a shorter clip holds its last frame
                    try:
                        last[k] = Image.fromarray(readers[k].get_next_data()).resize((T, T), Image.LANCZOS)
                    except (IndexError, StopIteration):
                        pass
                j = min(t, len(gs) - 1)
                x, y = (k % 4) * (T + G), (k // 4) * (T + G)
                tile = last[k].convert("RGBA")
                ov = Image.new("RGBA", tile.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
                pill(d, (14, 14), p["display"], big)
                pill(d, (T - 14, T - 14), f"goals {gs[j] - g0}", small, anchor="rb")
                im.paste(Image.alpha_composite(tile, ov).convert("RGB"), (x, y))
            w.append_data(np.asarray(im))
        w.close()
        print(f"all8_grid.mp4: {L} frames", flush=True)


if __name__ == "__main__":
    main()
