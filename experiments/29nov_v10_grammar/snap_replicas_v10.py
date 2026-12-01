"""v10 replicas of the commercial hands (29 Nov 2026): each EXACT replica (vendor positions, lengths and axes in grammar
parts: debug_outputs/coevolve/v9/commercial_exact_axes_canon) snapped onto the v10 grid -- bases 5 mm, facing / tilt /
roll 15 deg, joint axes 30 deg relative to the finger's roll (elevation past 75 deg a twist joint), links the nearest of
v3.LINKS_MM (under 8 mm a 0 mm knuckle; a non-first link at least SHORT_LINK_MM). Then, while two fingers' solids sit
closer than FINGER_GAP_MM, the base of the pair's finger further from the palm centre steps 5 mm away from the other's.
Any v10 rule a replica still breaks is reported (what the grammar still cannot say) and the hand is built anyway.

    .venv_isaacsim/bin/python experiments/29nov_v10_grammar/snap_replicas_v10.py [--out debug_outputs/coevolve/v14/commercial_snapped]
"""
import argparse, json, math, sys
from dataclasses import replace
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
import numpy as np
from hand_sampler.grammar import hand as gh, v3
v3.configure("v10")
from hand_sampler.grammar.viability import gjk_distance
from coevolution.evolution import descriptors_v3 as d3

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="debug_outputs/coevolve/v9/commercial_exact_axes_canon")
ap.add_argument("--out", default="debug_outputs/coevolve/v14/commercial_snapped")
a = ap.parse_args()
VENDOR = {"wuji2": "wuji2_left_uniform_handonly", "tesollo": "tesollo_left_uniform_handonly", "xhand": "xhand_left_uniform_handonly",
          "leap": "leap_left_uniform_handonly", "dex3": "dex3_left_uniform_handonly", "allegro": "allegro_left_uniform_handonly"}


def rnd(v, step):
    return int(round(float(v) / step) * step)


def snap_finger(F):
    roll0 = float(F.get("roll", 0)); roll = v3.wrap_roll(rnd(roll0, 15))
    joints = []
    for j, jt in enumerate(F["joints"]):
        az, el = (float(x) for x in jt["axis"])
        if abs(el) >= 75:
            ax = (roll, 90 if el > 0 else -90)
        else:
            rel = rnd(az - roll0, 30); e = max(-60, min(60, rnd(el, 30)))
            ax = (((roll + rel + 180) % 360) - 180, e)
        L = float(jt["length"])
        if L < 8:
            L = 0
        else:
            L = min(v3.LINKS_MM, key=lambda x: abs(x - L))
            if j > 0 and L < v3.SHORT_LINK_MM:
                L = v3.SHORT_LINK_MM
        joints.append(gh.Joint("hinge", ax, int(L)))
    if joints and v3.kind_of(v3.Finger(y=0, z=0, joints=tuple(joints), roll=roll), joints[-1]) != "flex":
        # the last joint must be a flexion: straighten it, and every joint that was parallel to it in the exact
        # replica (Tesollo's thumb: MCP / IP both tipped 22 deg -- straightening only the last split the pair by 30)
        U = [gh.axis_unit(tuple(float(x) for x in jt["axis"])) for jt in F["joints"]]
        for j in range(len(joints)):
            if j == len(joints) - 1 or abs(float(U[j] @ U[-1])) > 0.95:
                joints[j] = replace(joints[j], axis=v3.axis_for("flex", roll))
    f = v3.Finger(y=rnd(F["y"], 5), z=rnd(F["z"], 5), facing=rnd(F["facing"], 15) % 360,
                  tilt=max(0, min(60, rnd(F.get("tilt", 0), 15))), joints=tuple(joints), roll=roll)
    first = v3.kind_near(f, f.joints[0]) if f.joints else None
    if f.tilt and not (v3.base_type(f) == "kn1dof" and first == "abd"):
        f = replace(f, tilt=0)
    return f


def finger_gap(hand, i, k):
    c = v3.palm_centre_mm(hand)
    A = [s for s in v3.finger_solids_mm(hand.fingers[i], c) if s is not None]
    B = [s for s in v3.finger_solids_mm(hand.fingers[k], c) if s is not None]
    return min(gjk_distance(pa, pb) - ra - rb for pa, ra in A for pb, rb in B)


def unpack(hand, max_steps=40):
    moves = 0
    for _ in range(max_steps):
        n = len(hand.fingers)
        bad = [(finger_gap(hand, i, k), i, k) for i in range(n) for k in range(i + 1, n)]
        bad = [b for b in bad if b[0] < v3.FINGER_GAP_MM]
        if not bad:
            return hand, moves
        g, i, k = min(bad)
        c = v3.palm_centre_mm(hand)
        fi, fk = hand.fingers[i], hand.fingers[k]
        mv, other = (i, fk) if math.hypot(fi.y - c[0], fi.z - c[1]) >= math.hypot(fk.y - c[0], fk.z - c[1]) else (k, fi)
        f = hand.fingers[mv]
        d = np.array([f.y - other.y, f.z - other.z], float)
        d = d / (np.linalg.norm(d) + 1e-9)
        step = (5 * np.sign(d[0]) if abs(d[0]) >= abs(d[1]) else 0, 5 * np.sign(d[1]) if abs(d[1]) > abs(d[0]) else 0)
        fs = list(hand.fingers); fs[mv] = replace(f, y=int(f.y + step[0]), z=int(f.z + step[1]))
        hand = gh.Hand(fingers=tuple(fs)); moves += 1
    return hand, moves


out = R / a.out; out.mkdir(parents=True, exist_ok=True)
rows = []
for src in sorted(p for p in (R / a.src).iterdir() if p.is_dir()):
    h = src.name.split("_v")[0]
    spec = json.loads(next(src.glob("*.spec.json")).read_text())
    d = spec["design"] if isinstance(spec["design"], dict) else json.loads(spec["design"])
    hand = v3.centred(gh.Hand(fingers=tuple(snap_finger(F) for F in d["fingers"])))
    hand, moves = unpack(hand)
    hand = v3.centred(hand)
    viol = v3.violations(hand)
    ok = v3.clear(hand)
    name = f"{h}_v10"
    row = v3.build(hand, name, out / name)
    feats = v3.design_features(hand)
    cellname = d3.cell(feats)
    print(f"{name}: {'VALID' if (not viol and ok) else 'not valid'}; {moves} unpack steps; cell {cellname}; "
          f"kinds {[[v3.kind_of(f, j)[0] for j in f.joints] for f in hand.fingers]}")
    for v in viol:
        print("    rule:", v)
    if not ok:
        print("    clearance: some solids still overlap / under the finger gap")
    rows.append({"id": name, "spec": row["spec"], "niche": cellname, "valid": not viol and ok, "vendor": VENDOR[h],
                 "violations": viol})
(out / "manifest.json").write_text(json.dumps({"generation": 0, "grid": {"n_rigid": 6, "n_moving": 0, "n_slots": 5},
                                               "hands": rows}, indent=1))
print("->", out)
