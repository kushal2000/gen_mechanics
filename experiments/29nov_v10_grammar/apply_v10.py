"""Add the v10 grammar variant (29 Nov 2026) to hand_sampler/grammar/v3.py, v3_ops.py, coevolution/evolution/
descriptors_v3.py and value_tokens_v3.py: every edit applied in memory, each file compiled, then all swapped in with
os.replace (running v12 / v13 jobs import these every generation: never a half-written file). Idempotent: exits if v10
is already in. Then run regress_v9.py --out after.json and compare with before.json (v9 must be byte-identical)."""
import os, py_compile, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[2]
F = {k: R / p for k, p in {"v3": "hand_sampler/grammar/v3.py", "ops": "hand_sampler/grammar/v3_ops.py",
                           "d3": "coevolution/evolution/descriptors_v3.py",
                           "vt": "coevolution/evolution/value_tokens_v3.py"}.items()}
S = {k: p.read_text() for k, p in F.items()}
if '"v10"' in S["v3"]:
    sys.exit("v10 already applied")


def rep(k, a, b, n=1):
    c = S[k].count(a)
    assert c == n, (k, c, a[:90])
    S[k] = S[k].replace(a, b)


V9 = '("v7", "v8", "v9")'
V9b = '("v5", "v6", "v7", "v8", "v9")'
V9c = '("v4", "v5", "v6", "v7", "v8", "v9")'
# ---------------------------------------------------------------- v3.py
rep("v3", '''    global VARIANT
    if variant not in ("v3", "v4", "v5", "v6", "v7", "v8", "v9"):
        raise ValueError(f"grammar variant must be v3 - v9, got {variant!r}")
    VARIANT = variant''', '''    global VARIANT, BASE_PITCH_MM, LINKS_MM, ROLLS, SEED_ROLLS
    if variant not in ("v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10"):
        raise ValueError(f"grammar variant must be v3 - v10, got {variant!r}")
    VARIANT = variant
    # v10 (29 Nov 2026): the finer grids the exact commercial replicas need (see V10_NOTES); v3 - v9 keep theirs
    BASE_PITCH_MM = 10 if variant == "v10" else 20
    LINKS_MM = tuple(range(15, 61, 5)) if variant == "v10" else (30, 40, 50)
    ROLLS = tuple(range(-165, 181, 15)) if variant == "v10" else tuple(range(-150, 181, 30))
    SEED_ROLLS = tuple(range(-90, 91, 15)) if variant == "v10" else (-90, -60, -30, 0, 30, 60, 90)''')
rep("v3", '''    if variant in ("v7", "v8", "v9"):
        KIND_RANGE_DEG["roll"] = (-30.0, 30.0)''', '''    if variant in ("v7", "v8", "v9", "v10"):
        KIND_RANGE_DEG["roll"] = (-30.0, 30.0)''')
# v9 rules that v10 keeps: every VARIANT tuple / equality that names v9 gains v10
for a in (V9c, V9b):
    S["v3"] = S["v3"].replace(f"VARIANT in {a}", f"VARIANT in {a[:-1]}, \"v10\")")
S["v3"] = S["v3"].replace('VARIANT == "v9"', 'VARIANT in ("v9", "v10")')
rep("v3", '''PALM_MIN_WIDTH_MM = 50.0''', '''PALM_MIN_WIDTH_MM = 50.0

V10_NOTES = """v10 (29 Nov 2026, the user's call: make the commercial hands expressible). The exact replicas (vendor positions,
lengths and axes in grammar parts, debug_outputs/coevolve/v9/commercial_exact_axes_canon) need what v9 cannot say:
Wuji's 15 mm knuckle links and fanned facings (352/1/8/14 deg), its thumb's skewed CMC axes ((24, 38) and (120, -3) deg
from the roll), LEAP's 19 / 22 / 62 mm thumb links, XHand's -75 deg roll, Tesollo's / Allegro's elevated and twist axes;
and v9's snapped Wuji replica packed four fingers shoulder to shoulder (20 mm links on a 20 mm pitch, abduction blocked
at 1 deg). v10 = v9 plus:
  * facing, tilt and roll on a 15 deg grid (ANGLE_GRID_DEG; 30 before);
  * bases on a 10 mm grid (BASE_PITCH_MM; 20 before);
  * links 15-60 mm in 5 mm steps (LINKS_MM; 30 / 40 / 50 before), the knuckle's 0 mm unchanged;
  * any joint but the last may be SKEWED: its axis anywhere on the 30 deg grid relative to the finger's roll,
    (roll + a, e) with e in -60..60 (kind "skew"; its range that of the nearest of flexion / abduction, kind_near), or a
    twist (roll joint, e = +-90) at any position but the last; the last joint stays a flexion;
  * solids of different fingers at least FINGER_GAP_MM = 2 mm apart at q = 0 (touching was allowed)."""
FINGER_GAP_MM = 2.0
SKEW_REL_DEG = (30, 60, 120, 150)          # v10 seeds / add_joint: a skew joint's azimuth past the roll (elevation 0)
SKEW_EL_DEG = (-60, -30, 30, 60)           # ... or a flexion / abduction tipped toward the link by this much
P_SKEW_SEED = 0.15                         # v10 seeds: each non-base, non-last joint skewed with this probability


def angle_grid() -> int:
    """The angle grid for facing / tilt / roll: 15 deg under v10, the grammar's 30 before."""
    return 15 if VARIANT == "v10" else gh.GRID_DEG''')
rep("v3", '''def kind_of(f, jt) -> str:
    """'flex' / 'abd' relative to the finger's roll, or 'bad' (off the two lines, or tipped toward the link)."""
    if jt.axis[1] == 90:
        return "roll"
    if jt.axis[1] != 0:
        return "bad"
    rel = (int(jt.axis[0]) - roll_of(f)) % 180
    return "flex" if rel == 0 else ("abd" if rel == 90 else "bad")''', '''def kind_of(f, jt) -> str:
    """'flex' / 'abd' relative to the finger's roll, or 'bad' (off the two lines, or tipped toward the link). v10: also
    'roll' at elevation -90, and 'skew' for any other axis on the 30 deg grid with |elevation| <= 60."""
    if jt.axis[1] == 90 or (VARIANT == "v10" and jt.axis[1] == -90):
        return "roll"
    if jt.axis[1] != 0:
        if VARIANT == "v10" and int(jt.axis[1]) % 30 == 0 and abs(int(jt.axis[1])) <= 60 and int(jt.axis[0]) % 30 == 0:
            return "skew"
        return "bad"
    rel = (int(jt.axis[0]) - roll_of(f)) % 180
    if VARIANT == "v10" and rel not in (0, 90):
        return "skew" if (int(jt.axis[0]) - roll_of(f)) % 30 == 0 else "bad"
    return "flex" if rel == 0 else ("abd" if rel == 90 else "bad")


def kind_near(f, jt) -> str:
    """v10: a joint's nearest kind -- 'roll' past 45 deg elevation, else 'flex' / 'abd' by the azimuth past the roll
    (ties to flexion). Equal to kind_of for every non-skew joint."""
    k = kind_of(f, jt)
    if k != "skew":
        return k
    if abs(int(jt.axis[1])) > 45:
        return "roll"
    rel = (int(jt.axis[0]) - roll_of(f)) % 180
    return "flex" if min(rel, 180 - rel) <= abs(rel - 90) else "abd"


def range_kind(f, jt) -> str:
    """The KIND_RANGE_DEG key a joint's limits come from: kind_of, or a skew joint's nearest kind (v10)."""
    k = kind_of(f, jt)
    return kind_near(f, jt) if k == "skew" else k''')
# base type: a v10 knuckle reads its pair by nearest kind
rep("v3", '''    if len(j) >= 2 and j[0].length == KNUCKLE_LINK_MM:
        k0, k1 = kind_of(f, j[0]), kind_of(f, j[1])''', '''    if len(j) >= 2 and j[0].length == KNUCKLE_LINK_MM:
        k0, k1 = (kind_near(f, j[0]), kind_near(f, j[1])) if VARIANT == "v10" else (kind_of(f, j[0]), kind_of(f, j[1]))''')
rep("v3", '''        if f.facing % gh.GRID_DEG or f.tilt % gh.GRID_DEG:
            out.append(f"finger {i}: facing / tilt off the {gh.GRID_DEG} deg grid")''', '''        if f.facing % angle_grid() or f.tilt % angle_grid():
            out.append(f"finger {i}: facing / tilt off the {angle_grid()} deg grid")''')
rep("v3", '''        if f.tilt != 0 and not (t == "kn1dof" and f.joints and kind_of(f, f.joints[0]) == "abd"):''',
    '''        first = (kind_near if VARIANT == "v10" else kind_of)(f, f.joints[0]) if f.joints else None
        if f.tilt != 0 and not (t == "kn1dof" and first == "abd"):''')
rep("v3", '''            if kind_of(f, jt) == "roll" and not (VARIANT in ("v7", "v8", "v9") and j == 0 and jt.length != 0):
                out.append(f"finger {i} joint {j}: a twist joint (v7: only a non-knuckle finger's first joint)")''',
    '''            if kind_of(f, jt) == "roll" and not (VARIANT in ("v7", "v8", "v9") and j == 0 and jt.length != 0) \\
                    and not (VARIANT == "v10" and j < len(f.joints) - 1):
                out.append(f"finger {i} joint {j}: a twist joint (v7: only a non-knuckle finger's first joint; "
                           f"v10: any but the last)")''')
# clearance: v10 keeps different fingers FINGER_GAP_MM apart
rep("v3", '''            if gjk_distance(pa, pb) - ra - rb < gap_mm:
                return False
    return True''', '''            g = FINGER_GAP_MM if (VARIANT == "v10" and ia != ib) else gap_mm
            if gjk_distance(pa, pb) - ra - rb < g:
                return False
    return True''')
# generator: angle grid, link totals on 5 mm, skew joints in seeds
rep("v3", '''    step = gh.GRID_DEG
    Gs = [G for G in range(0, 361, step) if g0 <= G < g1 and G * n >= 360]''', '''    step = angle_grid()
    Gs = [G for G in range(0, 361, step) if g0 <= G < g1 and G * n >= 360]''')
rep("v3", '''    while len(kinds) < nj:
        kinds.append("flex" if rng.random() < 0.5 else "abd")   # 50 / 50 after the base
    if VARIANT in ("v4", "v5", "v6", "v7", "v8", "v9", "v10"):
        kinds[-1] = "flex"                                        # v4: the last joint a flexion (a knFA finger: 3+ joints)
    while len(lens) < nj:
        lens.append(int(rng.choice(LINKS_MM)))
    return [gh.Joint("hinge", axis_for(k, roll), L) for k, L in zip(kinds, lens)]''', '''    while len(kinds) < nj:
        kinds.append("flex" if rng.random() < 0.5 else "abd")   # 50 / 50 after the base
    if VARIANT in ("v4", "v5", "v6", "v7", "v8", "v9", "v10"):
        kinds[-1] = "flex"                                        # v4: the last joint a flexion (a knFA finger: 3+ joints)
    while len(lens) < nj:
        lens.append(int(rng.choice(LINKS_MM)))
    axes = [axis_for(k, roll) for k in kinds]
    if VARIANT == "v10":                                          # v10: some middle joints skewed (never the base pair / last)
        start = 2 if base in ("knFA", "knAF") else 1
        for j in range(start, nj - 1):
            if rng.random() < P_SKEW_SEED:
                axes[j] = skew_axis(rng, kinds[j], roll)
    return [gh.Joint("hinge", ax, L) for ax, L in zip(axes, lens)]


def skew_axis(rng, kind: str, roll: int) -> Tuple[int, int]:
    """v10: a skew axis near `kind` -- the azimuth turned past the roll (SKEW_REL_DEG) or the axis tipped toward the link
    (SKEW_EL_DEG), half and half."""
    if rng.random() < 0.5:
        return (int(roll) + int(rng.choice(SKEW_REL_DEG)), 0)
    return (axis_for(kind, roll)[0], int(rng.choice(SKEW_EL_DEG)))''')
rep("v3", '''    return int(rng.choice(range(0, MAX_TILT_DEG + 1, gh.GRID_DEG)))''',
    '''    return int(rng.choice(range(0, MAX_TILT_DEG + 1, angle_grid())))''')
rep("v3", '''    return list(range(min(LINKS_MM) * n_links, max(LINKS_MM) * n_links + 1, 10)) if n_links else [0]''',
    '''    step = 5 if VARIANT == "v10" else 10
    return list(range(min(LINKS_MM) * n_links, max(LINKS_MM) * n_links + 1, step)) if n_links else [0]''')
rep("v3", '''    splits = [c for c in __import__("itertools").product(LINKS_MM, repeat=n_links) if sum(c) == total]''',
    '''    splits = _splits(total, n_links)''')
rep("v3", '''def random_hand_in_cell(''', '''_SPLITS: dict = {}


def _splits(total: int, n_links: int) -> list:
    """Every ordered n_links-tuple of LINKS_MM summing to total (cached per grid: v10 has 10 lengths)."""
    key = (LINKS_MM, total, n_links)
    if key not in _SPLITS:
        _SPLITS[key] = [c for c in __import__("itertools").product(LINKS_MM, repeat=n_links) if sum(c) == total]
    return _SPLITS[key]


def random_hand_in_cell(''')
# build: a skew joint's range and colour from its nearest kind
rep("v3", '''            kd = kind_of(f, jt)
            rgba = FLEX_RGBA if kd == "flex" else ABD_RGBA''', '''            kd = range_kind(f, jt)                         # kind_of, or a v10 skew joint's nearest kind
            rgba = FLEX_RGBA if kd == "flex" else ABD_RGBA''')
rep("v3", '''            if j == 0 or (j == 1 and (f.joints[0].length == 0 or VARIANT in ("v7", "v8", "v9"))):''',
    '''            if j == 0 or (j == 1 and (f.joints[0].length == 0 or VARIANT in ("v7", "v8", "v9", "v10"))):''')
rep("v3", '''__all__ = ["Finger",''', '''__all__ = ["FINGER_GAP_MM", "V10_NOTES", "angle_grid", "kind_near", "range_kind", "skew_axis", "Finger",''')
# ---------------------------------------------------------------- v3_ops.py
rep("ops", '''GRID = v3.BASE_PITCH_MM
LINKS = v3.LINKS_MM
''', '''# read at call time (v10 changes the grids in v3.configure, which may run after this import)
def _grid() -> int:
    return v3.BASE_PITCH_MM


def _links() -> tuple:
    return v3.LINKS_MM


def _ang() -> int:
    return v3.angle_grid()
''')
rep("ops", '''    return [(i, dy, dz) for i in range(len(h.fingers)) for dy, dz in ((GRID, 0), (-GRID, 0), (0, GRID), (0, -GRID))]''',
    '''    G = _grid()
    return [(i, dy, dz) for i in range(len(h.fingers)) for dy, dz in ((G, 0), (-G, 0), (0, G), (0, -G))]''')
rep("ops", '''    return [(i, s) for i in range(len(h.fingers)) for s in (30, -30)]


def _turn(h, mv):''', '''    return [(i, s) for i in range(len(h.fingers)) for s in (_ang(), -_ang())]


def _turn(h, mv):''')
rep("ops", '''        if v3.base_type(f) == "kn1dof" and v3.kind_of(f, f.joints[0]) == "abd":
            out += [(i, s) for s in (30, -30) if 0 <= f.tilt + s <= v3.MAX_TILT_DEG]''',
    '''        first = (v3.kind_near if v3.VARIANT == "v10" else v3.kind_of)(f, f.joints[0])
        if v3.base_type(f) == "kn1dof" and first == "abd":
            out += [(i, s) for s in (_ang(), -_ang()) if 0 <= f.tilt + s <= v3.MAX_TILT_DEG]''')
rep("ops", '''            k = LINKS.index(jt.length)
            out += [(i, j, LINKS[k + s]) for s in (1, -1) if 0 <= k + s < len(LINKS)]''',
    '''            LINKS = _links()
            if jt.length not in LINKS:
                continue
            k = LINKS.index(jt.length)
            out += [(i, j, LINKS[k + s]) for s in (1, -1) if 0 <= k + s < len(LINKS)]''')
rep("ops", '''    cur = v3.kind_of(f, js[j])
    if v3.VARIANT in ("v7", "v8", "v9") and j == 0 and js[0].length != 0:''', '''    cur = v3.kind_of(f, js[j]) if v3.VARIANT != "v10" else v3.kind_near(f, js[j])
    if v3.VARIANT in ("v7", "v8", "v9", "v10") and j == 0 and js[0].length != 0:''')
rep("ops", '''    tilt = f.tilt if v3.kind_of(g, js[0]) == "abd" else 0
    return _set_finger(h, i, replace(g, tilt=tilt))


def _add_finger_moves(h):''', '''    tilt = f.tilt if (v3.kind_near if v3.VARIANT == "v10" else v3.kind_of)(g, js[0]) == "abd" else 0
    return _set_finger(h, i, replace(g, tilt=tilt))


def _add_finger_moves(h):''')
rep("ops", '''    spots = [(y, z) for y in range(-100, 101, GRID) for z in range(-100, 101, GRID)''',
    '''    G = _grid()
    spots = [(y, z) for y in range(-100, 101, G) for z in range(-100, 101, G)''')
rep("ops", '''    fa = int(round((math.degrees(math.atan2(y, z)) + rel) / gh.GRID_DEG) * gh.GRID_DEG) % 360''',
    '''    fa = int(round((math.degrees(math.atan2(y, z)) + rel) / _ang()) * _ang()) % 360''')
rep("ops", '''            out += [(i, pos, k, L) for k in ("flex", "abd") for L in LINKS]''',
    '''            out += [(i, pos, k, L) for k in ("flex", "abd") for L in _links()]''')
rep("ops", '''    tilt = f.tilt if (js and v3.kind_of(g, js[0]) == "abd" and v3.base_type(g) == "kn1dof") else 0''',
    '''    kf = v3.kind_near if v3.VARIANT == "v10" else v3.kind_of
    tilt = f.tilt if (js and kf(g, js[0]) == "abd" and v3.base_type(g) == "kn1dof") else 0''')
rep("ops", '''        js.append(gh.Joint("hinge", v3.axis_for("flex", r), min(LINKS)))''',
    '''        js.append(gh.Joint("hinge", v3.axis_for("flex", r), 30 if v3.VARIANT == "v10" else min(_links())))''')
rep("ops", '''    return [(i, s) for i, f in enumerate(h.fingers) for s in (30, -30)]           # the full circle (wrapped)''',
    '''    return [(i, s) for i, f in enumerate(h.fingers) for s in (_ang(), -_ang())]   # the full circle (wrapped)''')
rep("ops", '''def _width_moves(h):''', '''def _skew_moves(h):
    """v10: one joint's axis a 30 deg step -- its azimuth past the roll, or its elevation toward the link (|e| <= 60, or
    to / from a twist at +-90) -- never a finger's last joint (a flexion) nor a knuckle's first. No moves before v10."""
    if v3.VARIANT != "v10":
        return []
    out = []
    for i, f in enumerate(h.fingers):
        lo = 1 if v3.base_type(f) in ("knFA", "knAF") else 0
        for j in range(lo, len(f.joints) - 1):
            az, el = (int(x) for x in f.joints[j].axis)
            if abs(el) == 90:
                out += [(i, j, az, 60 if el > 0 else -60)]
                continue
            out += [(i, j, az + 30, el), (i, j, az - 30, el)]
            out += [(i, j, az, e) for e in (el + 30, el - 30) if abs(e) <= 60]
    return out


def _skew(h, mv):
    i, j, az, el = mv
    f = h.fingers[i]
    js = list(f.joints)
    js[j] = replace(js[j], axis=(((az + 180) % 360) - 180, int(el)))
    return _set_finger(h, i, replace(f, joints=tuple(js)))


def _width_moves(h):''')
rep("ops", '''    Op("width", _width_moves, _width),
)''', '''    Op("width", _width_moves, _width), Op("skew", _skew_moves, _skew),
)''')
rep("ops", '''  base_type      every finger''', '''  skew           (v10) one joint's axis a 30 deg step off flexion / abduction (azimuth or elevation); no moves before v10
  base_type      every finger''')
# ---------------------------------------------------------------- descriptors_v3.py / value_tokens_v3.py
rep("d3", '''    return LAYOUT_SPREAD_NAMES if v3.VARIANT in ("v5", "v6", "v7", "v8", "v9") else LAYOUT_NAMES''',
    '''    return LAYOUT_SPREAD_NAMES if v3.VARIANT in ("v5", "v6", "v7", "v8", "v9", "v10") else LAYOUT_NAMES''')
rep("d3", '''    if d.get("rules") not in ("V3", "V4", "V5", "V6", "V7", "V8", "V9") or "design" not in d:''',
    '''    if d.get("rules") not in ("V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10") or "design" not in d:''')
rep("vt", '''v3.KIND_RANGE_DEG[v3.kind_of(f, jt)]''', '''v3.KIND_RANGE_DEG[v3.range_kind(f, jt)]''')

# ---------------------------------------------------------------- compile all, then swap in
tmp = {}
for k, p in F.items():
    fd, t = tempfile.mkstemp(suffix=".py", dir=p.parent)
    os.write(fd, S[k].encode()); os.close(fd)
    py_compile.compile(t, doraise=True)
    tmp[k] = t
for k, p in F.items():
    os.chmod(tmp[k], os.stat(p).st_mode)
    os.replace(tmp[k], p)
print("v10 applied:", ", ".join(str(p.relative_to(R)) for p in F.values()))
