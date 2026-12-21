"""Round peg vs square slot, v16 gen 49 zero-shot (axis keypoints, pre-insert tolerance 10 mm): zero_shot/round/c*_t10
next to zero_shot/sweep/c*_t10 (square) -> zero_shot/round/summary.md."""
import csv, json
from pathlib import Path
Z = Path(__file__).resolve().parents[2] / "debug_outputs/17dec_pen_insertion/zero_shot"
rows = {r["id"]: r for r in csv.DictReader(open(Z.parent / "designs/designs.csv"))}
key = lambda lab: next(i for i in rows if i in lab)
md = ["# v16 gen 49 zero-shot: round peg (mjfit hole) vs square slot",
      "30 designs x 64 envs, first episode, sampled actions, default PhysX, axis keypoints (as trained), pre-insert "
      "tolerance 10 mm. Round: 20 mm x 30 mm peg on the pen's tip end, 30 mm deep circumscribed n-gon hole "
      "(n 33 at 0.5 mm, 18 at 2 mm), peg/socket contact offset 0.1 mm.", "",
      "| clearance mm | insert | pre-insert % | insert % | goals/ep | closest to B mm | timeout % | dropped % | top-5 designs' insert % |",
      "|---|---|---|---|---|---|---|---|---|"]
for c in ("0.5", "2"):
    for kind, f in (("square slot", Z / f"sweep/c{c}_t10.json"), ("round peg", Z / f"round/c{c}_t10.json")):
        if not f.exists():
            continue
        r = json.loads(f.read_text()); o = r["overall"]
        per = sorted(((v["insert_rate"], key(k)) for k, v in r["per_design"].items()), reverse=True)[:5]
        top = ", ".join(f"{i.rsplit('_', 1)[-1]} ({rows[i]['fingers']}f/{rows[i]['motors']}m) {100 * x:.0f}" for x, i in per)
        cb = o.get("closest_to_B_median_mm")
        md.append(f"| {c} | {kind} | {100 * o['pre_insert_rate']:.1f} | {100 * o['insert_rate']:.1f} | {o['goals_per_episode']:.2f} | "
                  f"{'-' if cb is None else f'{cb:.0f}'} | {100 * o['done_timeout']:.0f} | {100 * o['done_dropped']:.0f} | {top} |")
(Z / "round").mkdir(exist_ok=True)
(Z / "round/summary.md").write_text("\n".join(md))
print("\n".join(md))
