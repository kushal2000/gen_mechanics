"""What the policy is told about the hand at q = 0 (4 Dec 2026): collision geometry (grey) with the joint-token origins
(dots) and link vectors (arrows) on top, front view (w across, l along the fingers; looking down -n) and side view
(n vs l; + n = pen side). Rows: LEAP ctl (cal2 gkc2), LEAP ctr_t13 (origins slid onto the digit centrelines + thumb roll
re-zeroed +90), Wuji (cal2 gkc2). Same kinematics in rows 1 and 2.
    .venv_isaacsim/bin/python fig_tokens.py out.png"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
sys.path.insert(0, str(Path(__file__).parent)); from tok import tokens, R  # noqa: E402
sys.path.insert(0, str(R / "experiments/02dec_sharpa_kin")); import fig_human_vs_evolved as FH  # noqa: E402
O = R / "debug_outputs/recentre_03dec/repair/leap"
ROWS = [("LEAP ctl (cal2 gkc2)", O / "leap_ctl.spec.json"), ("LEAP ctr_t13 (same kinematics)", O / "leap_ctr_t13.spec.json"),
        ("Wuji (cal2 gkc2)", R / "debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json")]
fig, ax = plt.subplots(len(ROWS), 2, figsize=(10, 4.2 * len(ROWS)), gridspec_kw={"width_ratios": [1.2, 1]})
for r, (title, sp) in enumerate(ROWS):
    T = FH.hand_triangles(str(sp)); X, s = tokens(sp); o, lv = X[:, :3] * 1000, X[:, 6:] * 1000
    thumb = np.array(["thumb" in j or j in ("j12", "j13", "j14", "j15") for j in s["hand_joint_names"]])
    for c, (i, k, lab) in enumerate(((1, 2, "w (mm)"), (0, 2, "n (mm, + = pen)"))):
        a = ax[r, c]; order = np.argsort(T[:, :, 0 if c == 0 else 1].mean(1))
        a.add_collection(PolyCollection(T[order][:, :, [i, k]], facecolors="0.82", edgecolors="0.65", linewidths=0.1))
        for m, col in ((~thumb, "#2C7BB6"), (thumb, "#D7191C")):
            a.quiver(o[m, i], o[m, k], lv[m, i], lv[m, k], angles="xy", scale_units="xy", scale=1, color=col, width=0.006, zorder=3)
            a.scatter(o[m, i], o[m, k], s=14, color=col, zorder=4, edgecolors="k", linewidths=0.3)
        a.axhline(0, color="k", lw=0.3); a.axvline(0, color="k", lw=0.3)
        a.set_aspect("equal"); a.autoscale(); a.set_xlabel(lab, fontsize=8); a.set_ylabel("l (mm, wrist -> fingers)", fontsize=8)
        a.tick_params(labelsize=7); a.set_title(f"{title}: {'front (looking down -n)' if c == 0 else 'side'}", fontsize=9)
fig.suptitle("Joint tokens the policy sees at q = 0: origins (dots) + link vectors (arrows); blue fingers, red thumb", fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130); print("->", sys.argv[1])
