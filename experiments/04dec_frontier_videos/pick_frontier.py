"""Picks for the frontier videos (4 Dec 2026): per corner (corners.py), the best recorded episode (most goals, then the
longest; record_zs.py --first-only, 128 envs, deterministic), its clip window (compose.trim's rule), and the frame
folders of the four renders (clip / whole episode, with / without the goal ghost). Writes picks_gen<G>.json (simple ->
complex: by motor count) and prints one line per corner: id npz clip_start clip_end shown.

    python3 experiments/04dec_frontier_videos/pick_frontier.py --gen 25
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
ZS = REPO / "experiments/04dec_zero_shot_videos"
sys.path[:0] = [str(HERE), str(ZS)]
from corners import corners  # noqa: E402
from compose import trim  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, required=True); a = ap.parse_args()
FPS, out = 30, []
for c in corners(a.gen):
    sj = ZS / "replays_frontier" / f"{c['id']}_gen{a.gen}" / "summary.json"
    if not sj.exists():
        print(f"# {c['id']}: not recorded yet", file=sys.stderr); continue
    S = json.loads(sj.read_text()); best = S["chosen"][0]
    npz = sj.parent / best["npz"]; Z = np.load(npz); meta = json.loads(str(Z["meta"]))
    stride = round(1 / (FPS * meta["dt"])); st = list(range(0, len(Z["t"]), stride))
    s, e, _, _ = trim([int(Z["goals"][k]) for k in st], [float(Z["pen_pos"][k, 2]) - float(Z["table_top"]) for k in st],
                      FPS, {})
    stem = npz.stem; rel = lambda p: str(p.relative_to(REPO))  # noqa: E731
    lab = f"{c['fingers']} fingers · {c['motors']} motors"
    out.append({"hand": c["id"], "display": lab, "grid_label": lab,
                "caption": f"{lab} · {c['label']:.1f} goals/ep", "context": "in-distribution, trained design",
                "gen": a.gen, "motors": c["motors"], "fingers": c["fingers"], "label": c["label"], "shown": c["shown"],
                "npz": rel(npz), "spec": c["spec"],
                "frames": rel(ZS / "frames_frontier" / stem), "clip_frames": rel(ZS / "frames_frontier_clip" / stem),
                "clip_start_s": round(s / FPS - 0.5 / FPS, 4), "clip_end_s": round(e / FPS - 0.5 / FPS, 4),
                "base_rate": {k: S[k] for k in ("episodes", "goals_per_episode", "share_with_goal", "goal_histogram")}})
    print(c["id"], rel(npz), out[-1]["clip_start_s"], out[-1]["clip_end_s"], c["shown"])
(HERE / f"picks_gen{a.gen}.json").write_text(json.dumps(out, indent=1))
ng = [dict(p, frames=p["frames"].replace("/frames_frontier/", "/frames_frontier_nogoal/"),
           clip_frames=p["clip_frames"].replace("/frames_frontier_clip/", "/frames_frontier_clip_nogoal/")) for p in out]
(HERE / f"picks_gen{a.gen}_nogoal.json").write_text(json.dumps(ng, indent=1))
