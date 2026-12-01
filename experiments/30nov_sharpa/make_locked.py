"""5-joint fingers locked to 4 (30 Nov 2026, the user's idea): SHARPA and Shadow are the only vendor hands with 5-joint
fingers (thumb and pinky), which the grammar (2-4 joints a finger) cannot express -- and the two weakest transfers. Each
variant fixes joints at their rest angle (0) in the CALIBRATED hand (_canonmount): revolute -> fixed in the URDF, the joint
dropped from the spec; the importer merges a fixed child link into its parent, so the collision filters are merged the
same way. Everything else unchanged. Registered as <hand>_left_uniform_handonly_canonmount_<tag>.

  lockcmcfe   pinky base + thumb CMC flexion        lockcmcaa   pinky base + thumb CMC abduction
  lockmcpaa   pinky base + thumb MCP abduction      lockpinky   pinky base only (thumb keeps 5)
  lockthumbcmcaa   the thumb's CMC abduction only (its range is -20..7.5 deg on SHARPA)
"""
import json, os, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R / "assets/urdf/unified_dynamics_commercial_hands"
LOCKS = {"sharpa": {"pinky": "left_5_pinky_CMC", "cmcfe": "left_1_thumb_CMC_FE", "cmcaa": "left_thumb_CMC_AA", "mcpaa": "left_thumb_MCP_AA"},
         "shadow": {"pinky": "LFJ5", "cmcfe": "THJ5", "cmcaa": "THJ4", "mcpaa": "THJ2"}}
VARIANTS = {"lockcmcfe": ("pinky", "cmcfe"), "lockcmcaa": ("pinky", "cmcaa"), "lockmcpaa": ("pinky", "mcpaa"), "lockpinky": ("pinky",),
            "lockthumbcmcaa": ("cmcaa",)}                     # 30 Nov: the thumb's CMC abduction only (the user's call)
for h, L in LOCKS.items():
    base = json.loads((D / h / f"{h}_left_canonmount.spec.json").read_text())
    for tag, keys in VARIANTS.items():
        s = json.loads(json.dumps(base)); txt = (R / s["urdf"]).read_text()
        for k in keys:
            jn = L[k]
            m = re.search(r'<joint[^>]*name="%s"[^>]*>.*?</joint>' % re.escape(jn), txt, re.S); assert m, (h, jn)
            blk = m.group(0)
            new = re.sub(r'type="revolute"', 'type="fixed"', blk, count=1)
            new = re.sub(r'\s*<axis[^>]*/>', "", new); new = re.sub(r'\s*<limit[^>]*/>', "", new); new = re.sub(r'\s*<dynamics[^>]*/>', "", new)
            assert 'type="fixed"' in new, (h, jn)
            txt = txt.replace(blk, new)
            child = re.search(r'<child\s+link="([^"]+)"', blk).group(1); parent = re.search(r'<parent\s+link="([^"]+)"', blk).group(1)
            s["hand_joint_names"].remove(jn); s["joint_limits"].pop(jn, None); s["hand_default_joint_pos"].pop(jn, None)
            adj = {}
            for a, nb in s["adjacent_links"].items():                      # merge child into parent
                a2 = parent if a == child else a
                adj.setdefault(a2, set()).update(parent if b == child else b for b in nb)
            s["adjacent_links"] = {a: sorted(b - {a}) for a, b in adj.items()}
        u = D / h / f"{h}_left_canonmount_{tag}.urdf"; u.write_text(txt)
        s["urdf"] = str(u.relative_to(R)); s["notes_lock"] = f"fixed at 0: {[L[k] for k in keys]} (30nov_sharpa/make_locked.py)"
        t = D / h / f".{h}_left_canonmount_{tag}.spec.json.tmp"; t.write_text(json.dumps(s, indent=1))
        os.replace(t, D / h / f"{h}_left_canonmount_{tag}.spec.json")
        print(h, tag, len(s["hand_joint_names"]), "joints")
