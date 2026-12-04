"""How far the centreline-slide rule (joint origin slid along its own axis to the point nearest its child link's
collision-box centre) would move each hand's joint origins (cal2 gkc2 assets). Wuji is the positive example: the rule
should barely touch it.   .venv_isaacsim/bin/python ctr_rule_all.py"""
import json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from make_variants import R, _joint, _v, _bbox_centre  # noqa: E402
for h in ["wuji2", "leap", "allegro", "xhand", "tesollo", "dex3", "shadow", "sharpa"]:
    s = json.loads((R / f"debug_outputs/recentre_03dec/cal2/{h}_gkc2.spec.json").read_text()); u = R / s["urdf"]
    root = ET.parse(u).getroot(); d = []
    for j in s["hand_joint_names"]:
        J = _joint(root, j); a = _v(J.find("axis"), "xyz", "1 0 0"); a /= np.linalg.norm(a)
        try: d.append(abs(_bbox_centre(root, J.find("child").get("link"), u.parent) @ a) * 1000)
        except Exception as e: d.append(np.nan)
    d = np.array(d); print(f"{h:8s} slide |mm|: median {np.nanmedian(d):5.1f}  max {np.nanmax(d):5.1f}  n>5mm {int((d > 5).sum())}/{len(d)}")
