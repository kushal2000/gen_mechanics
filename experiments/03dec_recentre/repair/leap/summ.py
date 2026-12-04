"""Summarise repair results files: goals/ep, % >= 1, closest goal distance, lift, timeouts.   python summ.py r1.json ..."""
import json, sys
from pathlib import Path
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/leap"
for f in sys.argv[1:]:
    d = json.loads((Path(f) if Path(f).is_absolute() else O / f).read_text()); print(f"== {f}")
    for k, v in d.items():
        for p, x in v["policies"].items():
            print(f"  {Path(k).name.replace('.spec.json',''):26s} {p:24s} {x['goals_per_episode']:.2f} ({x['share_with_goal']*100:3.0f}%)  goal_min {x['goal_dist_min_mm']:4.0f} mm  lift2cm {x['share_lifted_2cm']:.2f}  timeout {x['done_timeout']:.2f}  dropped {x['done_dropped']:.2f}  n {x['envs']}")
