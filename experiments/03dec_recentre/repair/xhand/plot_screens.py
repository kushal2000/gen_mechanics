"""XHand repair: every 100-env screen (r1-r4) and 300-env confirm (c*), v16 vs v15 goals/ep per variant, ctl and Wuji
marked.   python plot_screens.py  -> debug_outputs/recentre_03dec/repair/xhand/screens.png"""
import json, glob
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = Path(__file__).resolve().parents[4] / "debug_outputs/recentre_03dec/repair/xhand"
fig, ax = plt.subplots(figsize=(7.5, 5.5)); pts = {}
for f in sorted([g for g in glob.glob(str(O / "[rc]*.json")) if not g.endswith("c2.json")]):
    big = Path(f).name.startswith("c")
    for sp, r in json.load(open(f)).items():
        n = Path(sp).name.replace(".spec.json", "").replace("xhand_", "").replace("_dup", "")
        p = r["policies"]; x, y = p["v16/evo_shell_motor:18"]["goals_per_episode"], p["v15/evo_xsec:19"]["goals_per_episode"]
        c = "k" if n in ("ctl", "gkc2", "fbfc2") else ("#888" if "wuji" in n else ("#2C7BB6" if n.endswith("h") or "h_" in n else "#E08214"))
        ax.scatter(x, y, s=40 if big else 14, c=c, marker="o" if big else "x", alpha=.9)
        pts.setdefault(n, []).append((x, y))
for n, v in pts.items():
    x, y = sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v); ax.annotate(n, (x, y), fontsize=5, xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("v16/evo_shell_motor:18 goals/ep"); ax.set_ylabel("v15/evo_xsec:19 goals/ep")
ax.set_title("XHand variants (x = 100-env screen, o = 300-env confirm; blue = real limits, orange = gk, black = ctl)", fontsize=7)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(O / "screens.png", dpi=150); print("->", O / "screens.png")
