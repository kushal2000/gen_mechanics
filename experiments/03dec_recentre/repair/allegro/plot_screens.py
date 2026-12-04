"""Every Allegro repair eval in one figure: goals/ep per variant, 100-env screens (r*.json, small dots) and 300-env confirms
(c*.json, big markers with SEM), v16:18 left, v15:19 right. -> debug_outputs/recentre_03dec/repair/allegro/screens.png"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[4]; O = R / "debug_outputs/recentre_03dec/repair/allegro"
sys.path.insert(0, str(R / "one-phase-paper/figures_drafts"))
try:
    import paper_style  # noqa: F401
except Exception:
    pass
POL = ["v16/evo_shell_motor:18", "v15/evo_xsec:19"]
pts = defaultdict(list)                                   # (variant, policy) -> [(envs, goals, sem)]
for f in sorted(glob.glob(str(O / "r*.json"))) + sorted(glob.glob(str(O / "c*.json"))):
    for k, v in json.load(open(f)).items():
        name = Path(k).name.replace(".spec.json", "").replace("allegro_", "")
        for p, m in v["policies"].items():
            pts[(name, p)].append((m["envs"], m["goals_per_episode"], m.get("goals_sem", 0)))
names = sorted({n for n, _ in pts}, key=lambda n: (n != "ctl", n))
fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(names) + 1.4), sharey=True)
for ax, p in zip(axes, POL):
    for i, n in enumerate(names):
        for envs, g, sem in pts.get((n, p), []):
            if envs >= 300: ax.errorbar(g, i, xerr=sem, fmt="o", color="#2166AC", ms=6, capsize=2)
            else: ax.plot(g, i, ".", color="#F4A582", ms=7)
    ax.axvline({"v16/evo_shell_motor:18": 0.94, "v15/evo_xsec:19": 1.71}[p], color="grey", ls="--", lw=0.8)
    ax.set_title(p + "  (dashed = cal2 gkc2 baseline, 300 envs)", fontsize=9); ax.set_xlabel("goals / episode")
axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names, fontsize=8); axes[0].invert_yaxis()
axes[0].plot([], [], ".", color="#F4A582", label="100-env screen"); axes[0].plot([], [], "o", color="#2166AC", label="300-env confirm (± SEM)")
fig.legend(loc="lower center", ncol=2, fontsize=8, frameon=False); fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(O / "screens.png", dpi=140); print("->", O / "screens.png")
