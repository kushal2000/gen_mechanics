"""All SHARPA repair screens (100 envs, v16/evo_shell_motor:18) as one horizontal bar chart, Wuji / fbf reference lines.
    .venv_isaacsim/bin/python plot_screens.py  -> debug_outputs/recentre_03dec/repair/sharpa/screens.png"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/sharpa"
rows = {}
for f in sorted(O.glob("r*.json")):
    for spec, v in json.loads(f.read_text()).items():
        p = v["policies"].get("v16/evo_shell_motor:18")
        if p: rows.setdefault(Path(spec).name.replace(".spec.json", "").replace("sharpa_", ""), []).append((p["goals_per_episode"], p["goals_sem"]))
names = sorted(rows, key=lambda k: sum(g for g, _ in rows[k]) / len(rows[k]))
fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(names) + 1.2))
for i, n in enumerate(names):
    for j, (g, s) in enumerate(rows[n]):
        ax.errorbar(g, i + 0.15 * j, xerr=s, fmt="o", color="#2C7BB6" if j == 0 else "#9ecae1", ms=4, capsize=2)
ax.axvline(0.51, color="0.4", ls="--", lw=1); ax.text(0.51, len(names) - 0.3, " fbf baseline (300 envs)", fontsize=7, color="0.3")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7); ax.set_xlabel("goals / episode (100 envs, v16 g18; ± s.e.m.)")
ax.set_title("SHARPA representation variants (Wuji = 3.03)", fontsize=9); ax.set_xlim(0, 1.0)
fig.tight_layout(); fig.savefig(O / "screens.png", dpi=150); print("->", O / "screens.png")
