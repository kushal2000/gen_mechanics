"""Tables of the zero-shot sweep (zero_shot/sweep/c<clearance>_t<tolerance>.json) -> sweep/summary.md + summary.json."""
import csv, json
from pathlib import Path
D = Path(__file__).resolve().parents[2] / "debug_outputs/17dec_pen_insertion/zero_shot/sweep"
rows = {r["id"]: r for r in csv.DictReader(open(D.parents[1] / "designs/designs.csv"))}
CL, TOL = ("0.5", "1", "2", "3", "5", "10"), ("30", "10", "5")
md, summ = ["# v16 gen 49 zero-shot on pen_insert: clearance x pre-insert tolerance",
            "30 designs x 64 envs, first episode each, sampled actions, default PhysX, plain env (all-fingers gate off).",
            "insert = episodes reaching goal B; pre = reaching goal A; closest = median over envs of the closest approach "
            "to B (max keypoint distance) in the insert phase.", ""], {}
for t in TOL:
    md += [f"## pre-insert tolerance {t} mm" + (" (the env's first-goal tolerance, as before)" if t == "30" else ""), "",
           "| clearance mm | pre-insert % | insert % | goals/ep | closest to B mm | timeout % | dropped % | inserted (max_successes) % | top-5 designs' insert % |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c in CL:
        f = D / f"c{c}_t{t}.json"
        if not f.exists():
            md.append(f"| {c} | (missing) |||||||"); continue
        r = json.loads(f.read_text()); o = r["overall"]
        per = sorted(((v["insert_rate"], next(i for i in rows if i in k)) for k, v in r["per_design"].items()), reverse=True)[:5]
        top = ", ".join(f"{i.rsplit('_', 1)[-1]} ({rows[i]['fingers']}f/{rows[i]['motors']}m) {100 * x:.0f}" for x, i in per)
        cb = o.get("closest_to_B_median_mm")
        md.append(f"| {c} | {100 * o['pre_insert_rate']:.1f} | {100 * o['insert_rate']:.1f} | {o['goals_per_episode']:.2f} | "
                  f"{'-' if cb is None else f'{cb:.0f}'} | {100 * o['done_timeout']:.0f} | {100 * o['done_dropped']:.0f} | "
                  f"{100 * o['done_max_successes']:.1f} | {top} |")
        summ[f"c{c}_t{t}"] = {**o, "top5": [(i, x) for x, i in per]}
    md.append("")
(D / "summary.md").write_text("\n".join(md))
(D / "summary.json").write_text(json.dumps(summ, indent=1))
print("\n".join(md))
