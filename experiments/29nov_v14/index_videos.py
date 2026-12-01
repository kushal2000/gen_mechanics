"""Readable index of the v14 episode renders (30 Nov 2026): every render_episodes.py output (summary.json) gets a
descriptively named folder of symlinks under debug_outputs/coevolve/v14/videos/index/ --
gen<G>_<label slug>_<sampled|mean>[_plain] -- and one row in index/INDEX.md (hand, policy, action mode, base rate, clips).
Re-run any time; it rebuilds the index from what is on disk."""
import json, re, shutil
from pathlib import Path
R = Path(__file__).resolve().parents[2]
V = R / "debug_outputs/coevolve/v14/videos"
I = V / "index"
shutil.rmtree(I, ignore_errors=True); I.mkdir()
rows = []
for sj in sorted(V.glob("gen*/*/*/summary.json")):
    s = json.loads(sj.read_text()); d = sj.parent
    gen = int(re.search(r"/gen(\d+)/", str(d)).group(1))
    mode = ("mean" if d.name.endswith("_mean") else "sampled") + ("_plain" if d.name.startswith("plain") else "")
    slug = re.sub(r"[^a-z0-9]+", "-", s["label"].lower()).strip("-")
    name = f"gen{gen:02d}_{slug}_{mode}"
    out = I / name; out.mkdir(exist_ok=True)
    clips = sorted(p.name for p in d.glob("ep*.mp4"))
    for f in clips + ["summary.json"]:
        (out / f).symlink_to(d / f)
    n, k = len(s["episodes"]), s["episodes_with_goal"]
    rows.append((gen, s["label"], mode, k, n, s["goals_per_episode"], name, d.relative_to(V), clips))
lines = ["# v14 episode renders\n", "Zero-shot unless the label says the design was trained on. *sampled* = actions drawn from "
         "the policy (as training and every eval); *mean* = the policy's mean action. Each render films whole episodes "
         "back to back and keeps every successful one plus the first failure.\n",
         "| gen | hand | actions | episodes with a goal | goals/ep | folder | clips |", "|---|---|---|---|---|---|---|"]
for gen, label, mode, k, n, gpe, name, src, clips in sorted(rows, key=lambda r: (-r[0], r[1], r[2])):
    lines.append(f"| {gen} | {label} | {mode} | {k} of {n} | {gpe:.2f} | `{name}/` | {', '.join(clips)} |")
(I / "INDEX.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[3:]))
