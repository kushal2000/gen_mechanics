"""The fixed design set for pen-insertion quick signals (17 Dec 2026): v16 gen 49's Pareto frontier (best training goals /
episode at <= M motors, each design that raises it) plus RANDOM random elites from gen 49's trained 4,096, one
multi:template manifest (the training grid).
    .venv_isaacsim/bin/python experiments/17dec_pen_insertion/select_designs.py [--gen 49] [--random 16] [--seed 0]
Writes debug_outputs/17dec_pen_insertion/designs/{manifest.json, designs.csv}."""
import argparse, csv, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "debug_outputs/coevolve/v16/evo_shell_motor"
ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, default=49); ap.add_argument("--random", type=int, default=16)
ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
gd = RUN / f"gen_{a.gen:04d}"
man = json.loads((gd / "manifest.json").read_text()); lab = json.loads((gd / "labels.json").read_text())
rows = []
for h in man["hands"]:
    if h["id"] not in lab:
        continue
    s = json.loads((REPO / h["spec"]).read_text())
    rows.append(dict(id=h["id"], spec=h["spec"], cell=h.get("cell", h["niche"]), motors=len(s["hand_joint_names"]),
                     fingers=len(s["fingertip_body_names"]), repose_goals_train=round(lab[h["id"]][0], 3)))
rows.sort(key=lambda r: (r["motors"], -r["repose_goals_train"]))
front, best = [], -1.0
for r in rows:                                   # rows by motors, best first within each count
    if r["repose_goals_train"] > best:
        best = r["repose_goals_train"]; front.append({**r, "set": "frontier"})
fid = {r["id"] for r in front}
rng = np.random.default_rng(a.seed)
rest = [r for r in rows if r["id"] not in fid]
pick = [{**rest[i], "set": "random"} for i in sorted(rng.choice(len(rest), a.random, replace=False))]
sel = front + pick
out = REPO / "debug_outputs/17dec_pen_insertion/designs"; out.mkdir(parents=True, exist_ok=True)
(out / "manifest.json").write_text(json.dumps({"generation": a.gen, "grid": man["grid"], "hands": [
    {"id": r["id"], "spec": r["spec"], "niche": r["set"], "cell": r["cell"]} for r in sel]}, indent=1))
with open(out / "designs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
print(f"{len(front)} frontier + {len(pick)} random = {len(sel)} designs -> {out}")
for r in sel:
    print(r["set"], r["id"], r["motors"], r["fingers"], r["repose_goals_train"], r["cell"])
