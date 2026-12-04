"""Print every Tesollo repair result: file, spec, policy, goals/ep, % >= 1, tip-to-pen, goal-dist, lifted share.
    python summ.py [r1.json ...]  (default: all r*/c*.json in the output folder)"""
import json, sys
from pathlib import Path
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/tesollo"
for f in (sys.argv[1:] or sorted(O.glob("[rc]*.json"))):
    for k, v in json.loads(Path(f).read_text()).items():
        for p, r in v.get("policies", {}).items():
            print(f"{Path(f).name:8s} {Path(k).name.replace('.spec.json',''):28s} {p:24s} {r['goals_per_episode']:.2f} ({r['share_with_goal']:.0%})  tip-pen {r['tip_to_pen_min_mm']:.0f}  goal-dist {r['goal_dist_min_mm']:.0f}  lift2cm {r['share_lifted_2cm']:.0%}  timeout {r['done_timeout']:.0%} n={r['envs']}")
