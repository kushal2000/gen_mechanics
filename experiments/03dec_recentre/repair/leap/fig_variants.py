"""LEAP variants at q = 0 (4 Dec 2026), end-on view (w across, n up = pen side; looking from the fingertips toward the
wrist) and front view (w, l), thumb links red. ctl, ctr_t13, ctr_t13_t12p30 (thumb tilted toward the pen, hurt) and
ctr_t13_t12m30 (tilted away, helped), plus Wuji.    .venv_isaacsim/bin/python fig_variants.py out.png"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
sys.path.insert(0, str(Path(__file__).parent)); from fig_thumb_flex import tris, O, R  # noqa: E402
V = [("ctl", O / "leap_ctl.spec.json"), ("ctr_t13", O / "leap_ctr_t13.spec.json"), ("ctr_t13_t12p30", O / "leap_ctr_t13_t12p30.spec.json"),
     ("ctr_t13_t12m30", O / "leap_ctr_t13_t12m30.spec.json"), ("Wuji", R / "debug_outputs/recentre_03dec/cal2/wuji2_gkc2.spec.json")]
fig, ax = plt.subplots(2, len(V), figsize=(4 * len(V), 7))
for c, (name, sp) in enumerate(V):
    T = tris(sp, {})
    for r, (i, j, lab) in enumerate(((1, 0, "n (+ = pen)"), (1, 2, "l"))):
        for t, th in T: ax[r, c].add_collection(PolyCollection(t[:, :, [i, j]], facecolors="#D7191C" if th else "0.6", edgecolors="none", alpha=0.3))
        ax[r, c].set_aspect("equal"); ax[r, c].autoscale(); ax[r, c].set_xlabel("w (mm)"); ax[r, c].set_ylabel(f"{lab} (mm)")
        ax[r, c].axhline(0, color="k", lw=0.4); ax[r, c].set_title(f"{name} ({'end-on' if r == 0 else 'front'})", fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110); print("->", sys.argv[1])
