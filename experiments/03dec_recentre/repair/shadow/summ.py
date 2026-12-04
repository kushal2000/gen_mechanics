"""Shadow repair: print every result json (goals/ep, % >= 1, sem) per variant and policy.   python summ.py [r1.json ...]"""
import json, sys
from pathlib import Path
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/shadow"
for f in (sys.argv[1:] or sorted(O.glob("[rc][0-9]*.json"))):
    f = Path(f); f = f if f.is_absolute() else O / f; print("==", f.name)
    for k, v in json.loads(f.read_text()).items():
        print(f"  {Path(k).name.replace('.spec.json', ''):24s}", "  ".join(f"{p.split('/')[0]} {x['goals_per_episode']:.2f}±{x['goals_sem']:.2f} ({100 * x['share_with_goal']:.0f}%, {x['envs']})" for p, x in v["policies"].items()))
