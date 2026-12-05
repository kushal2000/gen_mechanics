"""picks_final.json for the final renders (4 Dec 2026): per hand, the clip window (compose.trim's rule: 1 s before the pen
leaves the table -> 1 s after the last goal within 15 s, >= 5 s), computed from the npz at the render stride, so the
CLIP render (frames_clip/, camera distance fitted to the clip window) and the FULL render (frames/, distance fitted to
the whole episode) can run separately. Prints one line per hand: hand npz start_s end_s."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); from compose import trim  # noqa: E402
FPS = 30
out = []
for p in json.loads((HERE / "picks.json").read_text()):
    Z = np.load(REPO / p["npz"]); meta = json.loads(str(Z["meta"])); stride = round(1 / (FPS * meta["dt"]))
    st = list(range(0, len(Z["t"]), stride))
    goals = [int(Z["goals"][s]) for s in st]; pen_z = [float(Z["pen_pos"][s, 2]) - float(Z["table_top"]) for s in st]
    s, e, _, _ = trim(goals, pen_z, FPS, {})
    q = dict(p); stem = Path(p["npz"]).stem
    q["frames"] = f"experiments/04dec_zero_shot_videos/frames/{stem}"
    q["clip_frames"] = f"experiments/04dec_zero_shot_videos/frames_clip/{stem}"
    q["clip_start_s"] = round(s / FPS - 0.5 / FPS, 4); q["clip_end_s"] = round(e / FPS - 0.5 / FPS, 4)
    out.append(q)
    print(p["hand"], p["npz"], q["clip_start_s"], q["clip_end_s"])
(HERE / "picks_final.json").write_text(json.dumps(out, indent=1))
