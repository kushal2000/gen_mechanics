"""Vendor joint limits split by what piping could do (24 Nov 2026). Grammar signs, exact-axes replica (grammar limits g) and
re-mounted vendor hand (vendor limits v), joints matched by order:
  replica narrow : g intersect v (only the vendor's narrower ends applied) = what remains after clamping wide joints in piping
  replica wide   : per end the looser of g, v (only the vendor's wider ends applied) = what clamping would remove
  vendor _Cclamp : v intersect g on the canonmount vendor hand = the piping fix itself
"""
import json, re, shutil, math
from pathlib import Path
R = Path(__file__).resolve().parents[2]; V = R / "debug_outputs/coevolve/v9"; D = R / "assets/urdf/unified_dynamics_commercial_hands"
def setlim(t, j, lo, hi):
    m = re.search(r'<joint[^>]*name="%s".*?</joint>' % re.escape(j), t, re.S).group(0)
    return t.replace(m, re.sub(r'upper="[^"]+"', f'upper="{hi:.9g}"', re.sub(r'lower="[^"]+"', f'lower="{lo:.9g}"', m)))
for h in ("allegro", "tesollo", "leap", "xhand"):
    src = V / f"commercial_exact_axes_canon/{h}_v7"; s0 = json.loads((src / f"{h}_v7.spec.json").read_text())
    ven = json.loads((D / h / f"{h}_left_canonmount.spec.json").read_text())
    pairs = list(zip(s0["hand_joint_names"], ven["hand_joint_names"]))
    for tag in ("narrow", "wide"):
        dst = V / f"commercial_exact_axes_{tag}/{h}_v7"; shutil.copytree(src, dst, dirs_exist_ok=True)
        s, t = json.loads(json.dumps(s0)), (src / f"{h}_v7.urdf").read_text(); n = 0; empty = []
        for a, b in pairs:
            (gl, gh), (vl, vh) = s0["joint_limits"][a], ven["joint_limits"][b]
            lo, hi = (max(gl, vl), min(gh, vh)) if tag == "narrow" else (min(gl, vl), max(gh, vh))
            if lo >= hi: empty.append(b); lo, hi = gl, gh
            n += abs(lo - gl) + abs(hi - gh) > 1e-6; s["joint_limits"][a] = [lo, hi]; t = setlim(t, a, lo, hi)
        s["urdf"] = str((dst / f"{h}_v7.urdf").relative_to(R)); (dst / f"{h}_v7.urdf").write_text(t); (dst / f"{h}_v7.spec.json").write_text(json.dumps(s))
        print(h, tag, "joints changed", n, "no overlap", empty)
    t = (R / ven["urdf"]).read_text(); s = json.loads(json.dumps(ven)); n = 0
    for a, b in pairs:
        (gl, gh), (vl, vh) = s0["joint_limits"][a], ven["joint_limits"][b]; lo, hi = max(gl, vl), min(gh, vh)
        if lo >= hi: continue
        n += abs(lo - vl) + abs(hi - vh) > 1e-6; s["joint_limits"][b] = [lo, hi]; t = setlim(t, b, lo, hi)
    u = D / h / f"{h}_left_Cclamp.urdf"; u.write_text(t); s["urdf"] = str(u.relative_to(R)); (D / h / f"{h}_left_Cclamp.spec.json").write_text(json.dumps(s, indent=1)); print(h, "vendor clamped joints", n)
