"""Exact replica (vendor positions, lengths, axes, grammar joint signs) with the vendor's own joint limits (24 Nov 2026):
commercial_exact_axes_canon -> commercial_exact_axes_limits_canon, joints matched by order. Nothing else changes."""
import json, re, shutil
from pathlib import Path
R = Path(__file__).resolve().parents[2]; V = R / "debug_outputs/coevolve/v9"
D = R / "assets/urdf/unified_dynamics_commercial_hands"
for h in ("tesollo", "leap", "dex3", "allegro"):
    src = V / f"commercial_exact_axes_canon/{h}_v7"; dst = V / f"commercial_exact_axes_limits_canon/{h}_v7"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    s = json.loads((src / f"{h}_v7.spec.json").read_text()); v = json.loads((D / h / f"{h}_left_canon.spec.json").read_text())
    assert len(s["hand_joint_names"]) == len(v["hand_joint_names"])
    t = (src / f"{h}_v7.urdf").read_text(); n = 0
    for a, b in zip(s["hand_joint_names"], v["hand_joint_names"]):
        lo, hi = v["joint_limits"][b]; n += [lo, hi] != list(s["joint_limits"][a])
        s["joint_limits"][a] = [lo, hi]
        m = re.search(r'<joint[^>]*name="%s".*?</joint>' % re.escape(a), t, re.S).group(0)
        t = t.replace(m, re.sub(r'upper="[^"]+"', f'upper="{hi:.9g}"', re.sub(r'lower="[^"]+"', f'lower="{lo:.9g}"', m)))
    s["urdf"] = str((dst / f"{h}_v7.urdf").relative_to(R))
    (dst / f"{h}_v7.urdf").write_text(t); (dst / f"{h}_v7.spec.json").write_text(json.dumps(s))
    print(h, "limits changed on", n, "joints")
