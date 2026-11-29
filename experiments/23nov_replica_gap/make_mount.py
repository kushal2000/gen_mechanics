"""Vendor hands whose palm BODY origin is the palm centre (24 Nov 2026), so the olympics wrist (wrist.py mounts the palm
body's origin, pen below it) puts the palm centre over the pen, as on every grammar hand. Same robot: the palm link's
visual / collision / inertial origins and the joints leaving it shift by -c, and the spec's palm centre becomes 0.
  <hand>_left_mount         vendor signs, vendor palm-box centre
  <hand>_left_canonmount    + grammar joint signs (make_canon.py)
  <hand>_left_canoncmount   + the grammar's palm centre (make_centred.py)          [no clipping, no other change]
"""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
D = REPO / "assets/urdf/unified_dynamics_commercial_hands"
for h in ("wuji2", "tesollo", "xhand", "leap", "dex3", "allegro", "shadow"):
    for src, tag in (("", "mount"), ("_canon", "canonmount"), ("_canon_centred", "canoncmount")):
        sp = D / h / f"{h}_left{src}.spec.json"
        if not sp.exists(): continue
        s = json.loads(sp.read_text()); c = np.asarray(s["palm_centre_in_palm_body"], float)
        t = ET.parse(REPO / s["urdf"]); r = t.getroot(); palm = s["palm_body"]
        assert not [j for j in r.iter("joint") if j.find("child") is not None and j.find("child").get("link") == palm], (h, "palm is not the root")
        def shift(el):
            o = el.find("origin")
            if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
            xyz = np.asarray((o.get("xyz") or "0 0 0").split(), float) - c
            o.set("xyz", " ".join(f"{v:.9g}" for v in xyz))
        link = r.find(f"link[@name='{palm}']")
        for k in ("visual", "collision", "inertial"):
            for el in link.findall(k): shift(el)
        for j in r.findall("joint"):
            if j.find("parent").get("link") == palm: shift(j)
        u = D / h / f"{h}_left_{tag}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
        s.update(urdf=str(u.relative_to(REPO)), palm_centre_in_palm_body=[0.0] * 3, palm_centre_ours=[0.0] * 3,
                 notes_mount=f"palm body origin moved to the palm centre, shift {np.round(c * 1000, 1).tolist()} mm")
        (D / h / f"{h}_left_{tag}.spec.json").write_text(json.dumps(s, indent=1))
        print(f"{h:8s} {tag:12s} offset {np.linalg.norm(c) * 1000:.0f} mm")
