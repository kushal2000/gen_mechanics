"""SHARPA's calibrated variants (30 Nov 2026), by the same rules as the other vendor hands:
  sharpa_left_canon       grammar joint signs: experiments/23nov_replica_gap/make_canon.py's joints_to_flip + its edit
  sharpa_left_mount       palm body origin moved to the measured palm centre (make_mount.py's shift)
  sharpa_left_canonmount  both -- the calibrated SHARPA (no exact replica, so no grammar-centred _canoncmount, as Shadow)
Spec JSONs staged in sharpa/.staging (no registry glob reaches it) and moved into sharpa/ with os.replace, because every
new training / eval process registers <hand>_left_<tag>.spec.json at import."""
import importlib.util, json, os, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "experiments/23nov_replica_gap")]
import numpy as np
D = R / "assets/urdf/unified_dynamics_commercial_hands"; H = D / "sharpa"; ST = H / ".staging"; ST.mkdir(exist_ok=True)
sp = importlib.util.spec_from_file_location("make_canon", R / "experiments/23nov_replica_gap/make_canon.py")
mc = importlib.util.module_from_spec(sp); sp.loader.exec_module(mc)


def install(name, spec):
    t = ST / name; t.write_text(json.dumps(spec, indent=1)); os.replace(t, H / name); print("  ->", name)


flip = mc.joints_to_flip("sharpa_left_uniform_handonly")
print("SHARPA joints whose +q mirrors the grammar's (flipped in _canon):", flip)
s = json.loads((H / "sharpa_left.spec.json").read_text())
txt = (R / s["urdf"]).read_text()
for jn in flip:                                           # make_canon.main's edit, verbatim
    blk = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S).group(0)
    new = re.sub(r'(<axis[^>]*xyz=")([^"]+)(")', lambda a: a.group(1) + " ".join(f"{-float(x):g}" for x in a.group(2).split()) + a.group(3), blk)
    lo = re.search(r'lower="([^"]+)"', blk); hi = re.search(r'upper="([^"]+)"', blk)
    if lo and hi:
        new = re.sub(r'lower="[^"]+"', f'lower="{-float(hi.group(1)):g}"', new)
        new = re.sub(r'upper="[^"]+"', f'upper="{-float(lo.group(1)):g}"', new)
    assert new != blk, jn
    txt = txt.replace(blk, new)
    l, h = s["joint_limits"][jn]; s["joint_limits"][jn] = [-h, -l]
    s["hand_default_joint_pos"][jn] = -s["hand_default_joint_pos"].get(jn, 0.0) + 0.0
cu = H / "sharpa_left_canon.urdf"; cu.write_text(txt)
canon = dict(s, urdf=str(cu.relative_to(R)), notes_canon=f"canonical joint signs (make_canon.py rule): flipped {flip}")
install("sharpa_left_canon.spec.json", canon)
for src, tag in ((json.loads((H / "sharpa_left.spec.json").read_text()), "mount"), (canon, "canonmount")):
    s = json.loads(json.dumps(src)); c = np.asarray(s["palm_centre_in_palm_body"], float)
    t = ET.parse(R / s["urdf"]); r = t.getroot(); palm = s["palm_body"]
    assert not [j for j in r.iter("joint") if j.find("child") is not None and j.find("child").get("link") == palm]
    def shift(el):
        o = el.find("origin")
        if o is None: o = ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
        o.set("xyz", " ".join(f"{v:.9g}" for v in np.asarray((o.get("xyz") or "0 0 0").split(), float) - c))
    link = r.find(f"link[@name='{palm}']")
    for k in ("visual", "collision", "inertial"):
        for el in link.findall(k): shift(el)
    for j in r.findall("joint"):
        if j.find("parent").get("link") == palm: shift(j)
    u = H / f"sharpa_left_{tag}.urdf"; t.write(u, xml_declaration=True, encoding="utf-8")
    s.update(urdf=str(u.relative_to(R)), palm_centre_in_palm_body=[0.0] * 3, palm_centre_ours=[0.0] * 3,
             notes_mount=f"palm body origin moved to the palm centre, shift {np.round(c * 1000, 1).tolist()} mm")
    install(f"sharpa_left_{tag}.spec.json", s)
    print(f"  {tag}: palm origin shift {np.linalg.norm(c) * 1000:.0f} mm")
ST.rmdir()
