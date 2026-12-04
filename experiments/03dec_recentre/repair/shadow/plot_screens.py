"""All Shadow repair evals in one figure: goals/ep per variant, dots per run (100-env screens small, 300-env confirms big),
v16:18 and v15:19 panels; cal2 gkc2 baseline (2.73 / 1.91) and Wuji (2.81 / 3.41) as lines.
    python plot_screens.py out.png"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/shadow"
rows = []
for f in sorted(O.glob("[rc][0-9].json")):
    if not f.exists(): continue
    for k, v in json.loads(f.read_text()).items():
        for p, x in v["policies"].items(): rows.append((Path(k).name.replace("shadow_", "").replace(".spec.json", ""), p.split(":")[0].split("/")[0], x["goals_per_episode"], x["envs"]))  # wuji2_gkc2 rows = same-call Wuji
names = list(dict.fromkeys(r[0] for r in rows))
fig, ax = plt.subplots(1, 2, figsize=(12, 0.35 * len(names) + 1.5), sharey=True)
for a, pol, base, wuji in ((ax[0], "v16", 2.73, 2.81), (ax[1], "v15", 1.91, 3.41)):
    for n, p, g, e in rows:
        if p == pol: a.scatter(g, names.index(n), s=60 if e >= 300 else 18, color="#2C7BB6" if e >= 300 else "#999", zorder=3)
    a.axvline(base, color="#E66101", lw=1, label=f"cal2 gkc2 baseline {base}"); a.axvline(wuji, color="#1A9641", lw=1, label=f"Wuji {wuji}")
    a.set_title(f"{pol} (grey: 100-env screens, blue: 300-env confirms)", fontsize=9); a.set_xlabel("goals / episode"); a.legend(fontsize=7, loc="lower right")
ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=8); ax[0].invert_yaxis()
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=120); print("->", sys.argv[1])
