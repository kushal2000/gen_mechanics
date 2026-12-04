"""Rest-overlap collision filters on every grammar-limit vendor hand (3 Dec 2026, the user: "the new sharpa tests adopt
the same self collision filtering as simtoolreal right"). Rule: two hand bodies whose collision hulls already
interpenetrate at q = 0 (rest_overlaps.json, rest_overlap_audit.py) are added to the spec's adjacent_links, so they never
collide -- for SHARPA this is SimToolReal's palm <-> left_thumb_MC filter (adjacent_links.py LEFT_SHARPA_KUKA...); also
SHARPA palm <-> pinky_MC, Shadow thbase <-> thproximal, fingertip sensor / elastomer bodies <-> their distal links.
For SHARPA, SimToolReal's left_thumb_MC <-> left_thumb_PP filter is added too.
-> debug_outputs/recentre_03dec/glf/<hand>_glf.spec.json (URDF = the _gl one)
    python3 experiments/03dec_recentre/make_overlap_filters.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = R / "debug_outputs/recentre_03dec"; F = O / "glf"; F.mkdir(exist_ok=True)
ov = json.loads((R / "experiments/03dec_recentre/rest_overlaps.json").read_text())
EXTRA = {"sharpa": [("left_thumb_MC", "left_thumb_PP")]}
for h, pairs in ov.items():
    s = json.loads((O / f"gl/{h}_gl.spec.json").read_text()); adj = {k: set(v) for k, v in s.get("adjacent_links", {}).items()}
    add = [(a, b) for a, b, _ in pairs] + EXTRA.get(h, [])
    for a, b in add:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    s["adjacent_links"] = {k: sorted(v) for k, v in adj.items()}
    s["notes_glf"] = f"3 Dec: + rest-overlap collision filters {add}"
    (F / f"{h}_glf.spec.json").write_text(json.dumps(s, indent=1)); print(f"{h:8s} +{len(add)} filtered pairs")
