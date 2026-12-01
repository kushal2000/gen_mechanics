"""Vendor hands with GRAMMAR joint limits (29 Nov 2026, the user's call): the unchanged vendor URDF (vendor geometry and
kinematics, raw vendor joint signs, as the transfer monitor's "vendor" set) with each joint's limits replaced by its
grammar replica's (commercial_snapped, joints matched by order as in make_vendor_limit_replicas.py). A joint whose sign
the grammar mirrors (the abduction joints flipped by 23nov_replica_gap/make_canon.py) gets the mirrored range
(lo, hi) -> (-hi, -lo). Writes assets/urdf/unified_dynamics_commercial_hands/<hand>/<hand>_left_glim.{urdf,spec.json},
registered as <hand>_left_uniform_handonly_glim (unified_dynamics_hands.MISSING_FINGER's glob). Nothing else changes.

    .venv_isaacsim/bin/python experiments/29nov_v13/make_vendor_grammar_limits.py [--replicas debug_outputs/coevolve/v12/commercial_snapped]
"""
import argparse, json, math, re
from pathlib import Path

R = Path(__file__).resolve().parents[2]
D = R / "assets/urdf/unified_dynamics_commercial_hands"
ap = argparse.ArgumentParser(); ap.add_argument("--replicas", default="debug_outputs/coevolve/v12/commercial_snapped")
a = ap.parse_args()
for src in sorted(p for p in (R / a.replicas).iterdir() if p.is_dir()):
    h = src.name.split("_v")[0]
    rep = json.loads(next(src.glob("*.spec.json")).read_text())
    raw = json.loads((D / h / f"{h}_left.spec.json").read_text())
    canon = json.loads((D / h / f"{h}_left_canon.spec.json").read_text())
    assert raw["hand_joint_names"] == canon["hand_joint_names"], h
    assert len(rep["hand_joint_names"]) == len(raw["hand_joint_names"]), h
    flipped = set()
    for n in (canon.get("notes_canon", "").split("flipped", 1)[-1:]):
        flipped = {j for j in raw["hand_joint_names"] if f"'{j}'" in n}
    t = (R / raw["urdf"]).read_text()
    s = json.loads(json.dumps(raw))
    rows = []
    for jr, jv in zip(rep["hand_joint_names"], raw["hand_joint_names"]):
        lo, hi = rep["joint_limits"][jr]
        if jv in flipped:
            lo, hi = -hi, -lo
        old = raw["joint_limits"][jv]
        s["joint_limits"][jv] = [lo, hi]
        m = re.search(r'<joint[^>]*name="%s".*?</joint>' % re.escape(jv), t, re.S).group(0)
        t = t.replace(m, re.sub(r'upper="[^"]+"', f'upper="{hi:.9g}"', re.sub(r'lower="[^"]+"', f'lower="{lo:.9g}"', m)))
        d = s.get("hand_default_joint_pos", {})
        if jv in d:
            d[jv] = min(max(d[jv], lo), hi)
        rows.append(f"{jv}<-{jr}{' (mirrored)' if jv in flipped else ''} [{math.degrees(old[0]):.0f},{math.degrees(old[1]):.0f}]"
                    f" -> [{math.degrees(lo):.0f},{math.degrees(hi):.0f}]")
    out = (R / raw["urdf"]).with_name(f"{h}_left_glim.urdf")
    out.write_text(t)
    s["urdf"] = str(out.relative_to(R))
    s["notes_glim"] = f"grammar joint limits from {src.relative_to(R)} by joint order (29nov_v13/make_vendor_grammar_limits.py)"
    (D / h / f"{h}_left_glim.spec.json").write_text(json.dumps(s, indent=1))
    print(f"{h}_left_glim: {len(rows)} joints, {len(flipped)} mirrored\n  " + "\n  ".join(rows))
