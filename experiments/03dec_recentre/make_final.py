"""The convention set after the 3 Dec ablations ("fbf"): finger-base palm centre (make_fb.py) + each vendor's REAL
(unrestricted) joint limits -- the fb assets' limits, except SHARPA's finger spread back to the vendor URDF's +-20 deg
(SimToolReal's _adjusted_restricted clamps it to +-2) -- + collision filters: SimToolReal's list for SHARPA (glf
sharpa), rest-overlap filters for the rest (make_overlap_filters.py). Grammar -30..90 limits on every joint were tried
(gl) and lowered the 8-hand mean 1.15 -> 0.95 (spread joints driven into neighbours; Wuji lost its real PIP / thumb range).
-> debug_outputs/recentre_03dec/fbf/<hand>_fbf.spec.json
    python3 experiments/03dec_recentre/make_final.py"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = R / "debug_outputs/recentre_03dec"; F = O / "fbf"; F.mkdir(exist_ok=True)
for h in ("wuji2", "allegro", "leap", "xhand", "tesollo", "dex3", "shadow", "sharpa"):
    base = O / ("swaps/sharpa_spread20.spec.json" if h == "sharpa" else f"fb/{h}_fb.spec.json")
    s = json.loads(base.read_text()); filt = json.loads((O / f"glf/{h}_glf.spec.json").read_text())
    s["adjacent_links"] = filt["adjacent_links"]                        # glf filters (same bodies; limits only differ)
    s["notes_fbf"] = f"3 Dec: finger-base centre + real vendor limits ({base.name}) + collision filters from {h}_glf"
    (F / f"{h}_fbf.spec.json").write_text(json.dumps(s, indent=1)); print(h, "<-", base.name)
