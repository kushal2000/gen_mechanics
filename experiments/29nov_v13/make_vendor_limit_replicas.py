"""Two replicas per commercial hand (29 Nov 2026, the user's call): the campaign's grammar replica (commercial_snapped,
grammar joint limits: flexion -30..90 deg, abduction -30..30) and the same replica with the VENDOR's joint limits
(commercial_snapped_vlimits/<hand>_v7vl). Limits come from <hand>_left_canon.spec.json (vendor limits in the grammar's
joint signs), joints matched by order: every replica has its vendor's joint count and each pair moves the tip the same
way (experiments/28nov_v12/joint_conventions_snapped.log). Changed in the URDF and in spec.joint_limits; the rest pose
(hand_default_joint_pos) is clamped into the new limits. Nothing else changes.

    .venv_isaacsim/bin/python experiments/29nov_v13/make_vendor_limit_replicas.py --campaign v12
"""
import argparse, json, math, re, shutil
from pathlib import Path

R = Path(__file__).resolve().parents[2]
D = R / "assets/urdf/unified_dynamics_commercial_hands"

ap = argparse.ArgumentParser(); ap.add_argument("--campaign", required=True); a = ap.parse_args()
C = R / "debug_outputs/coevolve" / a.campaign
src_root, dst_root = C / "commercial_snapped", C / "commercial_snapped_vlimits"
for src in sorted(p for p in src_root.iterdir() if p.is_dir()):
    h = src.name.split("_v")[0]
    sp = next(src.glob("*.spec.json"))
    s = json.loads(sp.read_text())
    v = json.loads((D / h / f"{h}_left_canon.spec.json").read_text())
    assert len(s["hand_joint_names"]) == len(v["hand_joint_names"]), h
    name = src.name + "vl"
    dst = dst_root / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for f in list(dst.iterdir()):                                       # <id>.* -> <id>vl.*
        if f.name.startswith(src.name + "."):
            f.rename(dst / f.name.replace(src.name + ".", name + ".", 1))
    t = (src / Path(s["urdf"]).name).read_text()
    rows, clamped = [], 0
    for a_, b in zip(s["hand_joint_names"], v["hand_joint_names"]):
        lo, hi = v["joint_limits"][b]
        old = s["joint_limits"][a_]
        s["joint_limits"][a_] = [lo, hi]
        m = re.search(r'<joint[^>]*name="%s".*?</joint>' % re.escape(a_), t, re.S).group(0)
        t = t.replace(m, re.sub(r'upper="[^"]+"', f'upper="{hi:.9g}"', re.sub(r'lower="[^"]+"', f'lower="{lo:.9g}"', m)))
        d = s.get("hand_default_joint_pos", {})
        if isinstance(d, dict) and a_ in d and not lo <= d[a_] <= hi:
            d[a_] = min(max(d[a_], lo), hi); clamped += 1
        rows.append(f"{a_}<-{b} [{math.degrees(old[0]):.0f},{math.degrees(old[1]):.0f}] -> [{math.degrees(lo):.0f},{math.degrees(hi):.0f}]")
    s["urdf"] = str((dst / f"{name}.urdf").relative_to(R))
    (dst / f"{name}.urdf").write_text(t)
    for f in dst.glob("*.spec.json"):
        f.unlink()
    (dst / f"{name}.spec.json").write_text(json.dumps(s, indent=1))
    print(f"{name}: {len(rows)} joints, rest pose clamped on {clamped}\n  " + "\n  ".join(rows))
