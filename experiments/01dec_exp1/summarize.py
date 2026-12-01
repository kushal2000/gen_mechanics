"""Exp 1 table: per generation, HoD (search from scratch with the frozen gen-G policy) vs EvoDex top-10 peaks."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "debug_outputs/coevolve/v15"
print("gen | HoD search: top-10 pred max | HoD peak (100 eps) | HoD trained-set best label | its 100-ep | EvoDex train best | EvoDex peak (100 eps)")
for g in range(5):
    row = [str(g)]
    try:
        t = json.load(open(R / f"exp1_hod_search/g{g}/top10.json")); e = json.load(open(R / f"exp1_hod_search/g{g}/eval.json"))
        s = [e[r["id"]]["goals_per_episode"] for r in t["top10"] if r["id"] in e]
        tr = [e[r["id"]]["goals_per_episode"] for r in t["trained_top10"] if r["id"] in e]
        row += [f"{max(r['pred'] for r in t['top10']):.3f}", f"{max(s):.3f}", f"{max(r['label'] for r in t['trained_top10']):.3f}", f"{max(tr):.3f}"]
        row += [f"(searched new: {sum(r['label'] is None for r in t['top10'])}/10)"]
    except Exception as x:
        row += ["pending"] * 4 + [""]
    d = json.load(open(R / f"exp1_evodex/eval_g{g}.json"))
    row += [f"{max(v['fitness'] for v in d.values()):.3f}", f"{max(v['goals_per_episode'] for v in d.values()):.3f}"]
    print(" | ".join(row))
