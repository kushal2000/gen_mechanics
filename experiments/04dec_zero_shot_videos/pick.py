"""Pick one episode per hand from the deterministic recordings (no rendering needed), 4 Dec 2026.

Per hand, over generations 23 and 25: the episode with the most goals (ties: the longer one, then gen 23); Dex3, which
rarely reaches a goal, by most goals then the highest sustained pen lift (record_zs.py --rank lift). Writes picks.json
(compose.py's input) and prints the npz list for render.sub.

    python3 experiments/04dec_zero_shot_videos/pick.py [--gens 23 25]
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = [("wuji", "Wuji"), ("shadow", "Shadow"), ("sharpa", "SHARPA"), ("allegro", "Allegro"),
         ("tesollo", "Tesollo DG-5F"), ("leap", "LEAP"), ("xhand", "XHand"), ("dex3", "Dex3-1")]   # gen-23 score order

ap = argparse.ArgumentParser(); ap.add_argument("--gens", type=int, nargs="+", default=[23, 25]); a = ap.parse_args()
picks, npzs = [], []
for h, disp in ORDER:
    cands = []
    for g in a.gens:
        f = HERE / "replays" / f"{h}_gen{g}" / "summary.json"
        if f.exists():
            S = json.loads(f.read_text())
            for c in S["chosen"]:
                cands.append((c["goals"], c["pen_lift_m"] if h == "dex3" else c["seconds"], -g, g, c, S))
    if not cands:
        continue
    goals, _, _, g, c, S = max(cands, key=lambda x: x[:3])
    npz = f"experiments/04dec_zero_shot_videos/replays/{h}_gen{g}/{c['npz']}"
    picks.append({"hand": h, "display": disp, "gen": g, "npz": npz,
                  "frames": f"experiments/04dec_zero_shot_videos/frames/{Path(c['npz']).stem}",
                  "base_rate": {"episodes": S["episodes"], "goals_per_episode": S["goals_per_episode"],
                                "share_with_goal": S["share_with_goal"], "histogram": S["goal_histogram"]}})
    npzs.append(npz)
    print(f"{disp:14s} gen {g}: ep {c['id']} {c['goals']} goals in {c['seconds']} s ({c['ended']}); gen-{g} deterministic "
          f"base rate {S['goals_per_episode']} goals/ep, {S['share_with_goal']:.0%} >= 1 over {S['episodes']} episodes")
(HERE / "picks.json").write_text(json.dumps(picks, indent=1))
print(" ".join(npzs))
