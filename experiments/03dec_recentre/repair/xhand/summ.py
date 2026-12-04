"""XHand repair: table of every eval (r*.json screens, c*.json confirms): goals/ep (% >= 1, done_dropped) per policy.
    python summ.py"""
import json, glob
from pathlib import Path
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/xhand"
for f in sorted(glob.glob(str(O / "[rc]*.json"))):
    print(f"== {Path(f).name}")
    for sp, r in json.load(open(f)).items():
        row = "  ".join(f"{p.split('/')[0]}: {v['goals_per_episode']:.2f} ({v['share_with_goal']:.0%}, drop {v['done_dropped']:.2f}, n={v['envs']})" for p, v in r["policies"].items())
        print(f"  {Path(sp).name.replace('.spec.json', ''):24s} {row}")
