"""Axis vs corner keypoints (obs / success; the split row: axis observations, corner reward and success), v16 gen 49 zero-shot (17 Dec 2026): pen_insert at pre-insert tolerance 10 mm (axis:
zero_shot/sweep/c*_t10; corners: zero_shot/corners/c*_t10) and pen_repose (axis: zero_shot/g49_repose_reference;
corners: zero_shot/corners/repose) -> zero_shot/corners/summary.md."""
import csv, json
from pathlib import Path
Z = Path(__file__).resolve().parents[2] / "debug_outputs/17dec_pen_insertion/zero_shot"
rows = {r["id"]: r for r in csv.DictReader(open(Z.parent / "designs/designs.csv"))}
key = lambda lab: next(i for i in rows if i in lab)
md = ["# v16 gen 49 zero-shot: axis vs corner keypoints", "30 designs x 64 envs, first episode, sampled actions, default PhysX.", "",
      "## pen_insert, pre-insert tolerance 10 mm", "",
      "| clearance mm | keypoints obs / success | pre-insert % | insert % | goals/ep | closest to B mm | timeout % | dropped % | top-5 designs' insert % |",
      "|---|---|---|---|---|---|---|---|---|"]
for c in ("0.5", "5", "10"):
    for kp, f in (("axis / axis", Z / f"sweep/c{c}_t10.json"), ("axis / corners", Z / f"corners/split_c{c}_t10.json"),
                  ("corners / corners", Z / f"corners/c{c}_t10.json")):
        if kp == "axis / corners" and not f.exists():
            continue
        if not f.exists():
            md.append(f"| {c} | {kp} | (missing) |||||||"); continue
        r = json.loads(f.read_text()); o = r["overall"]
        per = sorted(((v["insert_rate"], key(k)) for k, v in r["per_design"].items()), reverse=True)[:5]
        top = ", ".join(f"{i.rsplit('_', 1)[-1]} ({rows[i]['fingers']}f/{rows[i]['motors']}m) {100 * x:.0f}" for x, i in per)
        cb = o.get("closest_to_B_median_mm")
        md.append(f"| {c} | {kp} | {100 * o['pre_insert_rate']:.1f} | {100 * o['insert_rate']:.1f} | {o['goals_per_episode']:.2f} | "
                  f"{'-' if cb is None else f'{cb:.0f}'} | {100 * o['done_timeout']:.0f} | {100 * o['done_dropped']:.0f} | {top} |")
md += ["", "## pen_repose (uniform SO(3) goals; with corners the goal's roll counts: full 6D)", "",
       "| keypoints obs / success | goals/ep (all 30) | frontier 14 | random 16 | max_successes % | timeout % | dropped % |", "|---|---|---|---|---|---|---|"]
per_d = {}
for kp, f in (("axis", Z / "g49_repose_reference.json"), ("split", Z / "corners/split_repose.json"),
              ("corners", Z / "corners/repose.json")):
    if not f.exists():
        md.append(f"| {kp} | (missing) ||||||"); continue
    r = json.loads(f.read_text()); o = r["overall"]
    pd = {key(k): v["goals_per_episode"] for k, v in r["per_design"].items()}; per_d[kp] = pd
    fr = [v for i, v in pd.items() if rows[i]["set"] == "frontier"]; ra = [v for i, v in pd.items() if rows[i]["set"] != "frontier"]
    lab = {"axis": "axis / axis", "split": "axis / corners", "corners": "corners / corners"}[kp]
    md.append(f"| {lab} | {o['goals_per_episode']:.2f} | {sum(fr) / len(fr):.2f} | {sum(ra) / len(ra):.2f} | "
              f"{100 * o['done_max_successes']:.0f} | {100 * o['done_timeout']:.0f} | {100 * o['done_dropped']:.0f} |")
if len(per_d) >= 2:
    ks = [k for k in ("axis", "split", "corners") if k in per_d]
    md += ["", "per design (frontier first): id fingers/motors, goals/ep " + " -> ".join(
        {"axis": "axis/axis", "split": "axis/corners", "corners": "corners/corners"}[k] for k in ks), ""]
    md += [f"- {i.rsplit('_', 1)[-1]} {rows[i]['fingers']}f/{rows[i]['motors']}m ({rows[i]['set']}): "
           + " -> ".join(f"{per_d[k][i]:.1f}" for k in ks) for i in rows if i in per_d["axis"]]
(Z / "corners").mkdir(exist_ok=True)
(Z / "corners/summary.md").write_text("\n".join(md))
print("\n".join(md))
